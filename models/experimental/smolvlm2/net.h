/*=============================================================================
  Written by   (contributor)
  Model        SmolVLM2 (256M / 500M)
=============================================================================*/

#ifndef EXPERIMENTAL_SMOLVLM2_NET_H
#define EXPERIMENTAL_SMOLVLM2_NET_H

#include "models/common.h"
#include "vai/groups/patch-embedding.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/token-embedding.h"
#include "vai/nodes/topk-sampling.h"
#include "vai/nodes/unflatten.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>


namespace model::experimental::smolvlm2 {


using VisionTransformer = vai::group::Transformer<vai::TransformerType::Classic>;
using LanguageTransformer = vai::group::Transformer<vai::TransformerType::Default>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - SmolVLM2 (256M / 500M): SigLIP base/16 at 512 and a Llama decoder
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;              // checkpoint folder under data/ckpts/smolvlm2/huggingface/
    uint32_t imageSize = 512;         // a view's side, the vision tower's input
    uint32_t patchSize = 16;          // pixels per patch side
    uint32_t downsample = 4;          // scale_factor: one image token per f x f patches
    uint32_t vocabSize = 49280;       // token ids
    uint32_t maxTrainedContext = 8192;   // tokens the decoder was trained on
    uint32_t imageTokenId = 49190;    // <image>, one per image token of the prompt
    vai::TransformerConfig vision = siglipBase();   // SigLIP base/16
    vai::TransformerConfig language;                // the Llama decoder

    constexpr uint32_t patchesPerSide() const { return imageSize / patchSize; }
    constexpr uint32_t tokensPerView() const
    {
        return patchesPerSide() * patchesPerSide() / (downsample * downsample);
    }

    static constexpr ModelConfig _256M() { return { .variant = "256M", .language = llamaDecoder(30, 576, 3, 1536) }; }
    static constexpr ModelConfig _500M() { return { .variant = "500M", .language = llamaDecoder(32, 960, 5, 2560) }; }

    // A preset by its checkpoint folder's name (the demo's --size).
    static constexpr ModelConfig get(std::string_view variant)
    {
        if (variant == "256M")
            return _256M();
        if (variant == "500M")
            return _500M();
        throw std::invalid_argument("unknown SmolVLM2 variant");
    }

private:
    static constexpr vai::TransformerConfig siglipBase()
    {
        return {
            .nBlocks = 12,
            .embedDim = 768,
            .headDim = 64,
            .ffnHiddenDim = 3072,
            .ffnActType = vai::ActType::GeluTanh,
            .normEps = 1e-6f,
        };
    }

    static constexpr vai::TransformerConfig llamaDecoder(
        uint32_t nBlocks, uint32_t embedDim, uint32_t numKVHeads, uint32_t ffnHiddenDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = 64,
            .numQHeads = embedDim / 64,
            .numKVHeads = numKVHeads,
            .ffnHiddenDim = ffnHiddenDim,
            .ffnActType = vai::ActType::Silu,
            .ropeCfg = vai::RopeConfig{ .base = 100000.0f },
        };
    }
};


struct RuntimeConfig
{
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;
    uint32_t maxRuntimeContext = uint32_t(-1);
};


/////////////////////////////////////////////////////////////////////////////////////////
// Connector - f x f neighbouring patches to one token of the decoder's width
// Input : in0 [side * side, Dv], a view's patches in raster order
// Output: out0 [(side / f)^2, outDim]
//
// HF's pixel_shuffle, then a projection without a bias. A token's f*f patches lie
// row by row in it, so the split, permute and merge below are the whole shuffle.
/////////////////////////////////////////////////////////////////////////////////////////
struct Connector : public vai::NodeGroup
{
    struct Config
    {
        uint32_t side;         // patches per side of a view
        uint32_t downsample;   // f
        uint32_t inDim;        // Dv
        uint32_t outDim;
    };

    vai::node::Unflatten splitGrid;    // [side^2, Dv] -> [side/f, f, side/f, f, Dv]
    vai::node::Permute perToken;       //              -> [side/f, side/f, f, f, Dv]
    vai::node::Reshape mergePatches;   //              -> [(side/f)^2, f*f*Dv]
    vai::node::Linear project;         //              -> [(side/f)^2, outDim]

    Connector(const Config& config)
    : splitGrid({
          .axis = -2,
          .sizes = { config.side / config.downsample,
                     config.downsample,
                     config.side / config.downsample,
                     config.downsample },
      })
    , perToken({ 0, 2, 1, 3, 4 }, {})
    , mergePatches({ -1, int64_t(config.downsample) * config.downsample * config.inDim }, 5)
    , project({ .inDim = config.downsample * config.downsample * config.inDim, .outDim = config.outDim })
    {
        VAI_ASSERT(config.side % config.downsample == 0);

        // clang-format off
        splitGrid - perToken - mergePatches - project;
        // clang-format on

        defineSlot("in0", splitGrid.slot("in0"));
        defineSlot("out0", project.slot("out0"));
    }
};


struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;

    vai::group::PatchEmbedding patchEmbed;
    VisionTransformer encoder;
    Connector connector;

    vai::node::TokenEmbedding embedding;
    vai::node::Concat catTokens;   // [image tokens ; text tokens], the image optional
    LanguageTransformer decoder;
    vai::node::Linear lmHead;   // the checkpoint's own, not tied to embedding
    vai::node::TopKSampling topkSampling;

    vai::OwnedBuffer causalMask;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , maxRuntimeContext(std::min(runtimeCfg.maxRuntimeContext, modelCfg.maxTrainedContext))
    , patchEmbed({ .patchSize = modelCfg.patchSize, .embedDim = modelCfg.vision.embedDim })
    , encoder({ .base = modelCfg.vision })
    , connector({
          .side = modelCfg.patchesPerSide(),
          .downsample = modelCfg.downsample,
          .inDim = modelCfg.vision.embedDim,
          .outDim = modelCfg.language.embedDim,
      })
    , embedding({ .vocabSize = modelCfg.vocabSize, .embedDim = modelCfg.language.embedDim })
    , catTokens({ .allowPartialInputs = true })
    , decoder({
          .base = modelCfg.language,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
          .sliceLastRow = true,
          .gatingLastOut = true,
      })
    , lmHead({ .inDim = modelCfg.language.embedDim, .outDim = modelCfg.vocabSize })
    {
        this->runtimeCfg.maxRuntimeContext = maxRuntimeContext;

        // clang-format off
        input("inImage")  - patchEmbed - encoder - connector - "in0"/catTokens;
        input("inTokenIds")                      - embedding - "in1"/catTokens;
        catTokens - decoder - lmHead - topkSampling - output("nextTokenId");

        // For comparing with a reference; a forward that asks for neither is as before.
        connector - output("imageFeatures");
        lmHead    - output("logits");
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);
    }

    // Input: views, one [C, S, S] per view of processImage, or none;
    //        promptTokenIds [T], a run of tokensPerView() imageTokenId where each
    //        view goes (imagePrompt), the runs in the order of views.
    // Output: nextTokenId [1], the first generated token.
    //         logits [1, vocabSize] it was picked from, if asked for.
    //
    // The decoder is causal throughout, so the prompt goes in as pieces: the text
    // ahead of the first view, then each view with the text up to the next one.
    void prefill(
        const std::vector<vai::Tensor>& views, const vai::Tensor& promptTokenIds, vai::Tensor* nextTokenId,
        vai::Tensor* logits = nullptr)
    {
        VAI_ASSERT(nextTokenId);

        const uint32_t total = promptTokenIds.shape()[0];
        if (total == 0)
            throw std::invalid_argument("smolvlm2::Net::prefill: an empty prompt");
        checkContext(total);

        if (views.empty())
        {
            step({}, promptTokenIds, nextTokenId, logits);
            return;
        }

        VAI_ASSERT(promptTokenIds.hasHostData());
        const uint32_t* ids = (const uint32_t*)promptTokenIds.hostData();

        // Each run of image tokens, [first, second), in prompt order.
        std::vector<std::pair<uint32_t, uint32_t>> runs;
        for (uint32_t i = 0; i < total; ++i)
        {
            if (ids[i] != modelCfg.imageTokenId)
                continue;
            if (runs.empty() || runs.back().second != i)
                runs.emplace_back(i, i);
            runs.back().second = i + 1;
        }
        if (runs.size() != views.size())
            throw std::invalid_argument(
                "smolvlm2::Net::prefill: " + std::to_string(views.size()) + " views, but the prompt has " +
                std::to_string(runs.size()) + " runs of image tokens");
        for (const auto& [first, second] : runs)
            if (second - first != modelCfg.tokensPerView())
                throw std::invalid_argument(
                    "smolvlm2::Net::prefill: a run of " + std::to_string(second - first) +
                    " image tokens, a view makes " + std::to_string(modelCfg.tokensPerView()));

        if (runs.back().second == total)
            throw std::invalid_argument("smolvlm2::Net::prefill: the prompt ends in an image, text has to follow it");

        if (runs[0].first > 0)
            step({}, vai::Tensor({ runs[0].first }).setData(ids), nullptr);

        for (size_t i = 0; i < views.size(); ++i)
        {
            const bool last = i + 1 == views.size();
            const uint32_t from = runs[i].second;
            const uint32_t to = last ? total : runs[i + 1].first;

            step(views[i],
                 vai::Tensor({ to - from }).setData(ids + from),
                 last ? nextTokenId : nullptr,
                 last ? logits : nullptr);
        }
    }

    // Input/output: inoutTokenId [1], previous token replaced by the next token.
    // Output: logits [1, vocabSize] it was picked from, if asked for. Read them
    //         before the next call, which may write to the same buffer.
    void decode(vai::Tensor* inoutTokenId, vai::Tensor* logits = nullptr)
    {
        VAI_ASSERT(inoutTokenId);
        checkContext(1);
        step({}, *inoutTokenId, inoutTokenId, logits);
    }

    // Input: view [C, S, S]. Output: features [tokensPerView(), D], its image tokens.
    // The decoder's cache moves along with it, so this runs on an empty cache only
    // and empties it again.
    void encodeImage(const vai::Tensor& view, vai::Tensor* features)
    {
        VAI_ASSERT(features);
        if (tokensSoFar_ != 0)
            throw std::logic_error("smolvlm2::Net::encodeImage: the cache holds a conversation, call resetCache()");
        checkContext(modelCfg.tokensPerView());

        decoder.setGateOpen(false);
        (*this)({ { "inImage", view } }, { { "imageFeatures", features } });
        resetCache();
    }

    void resetCache()
    {
        sync();   // The GPU may still be reading the caches' counts.
        decoder.resetCache();
        tokensSoFar_ = 0;
    }

private:
    uint32_t tokensSoFar_ = 0;   // in the KV cache

    // The cache does not check its bound on the GPU: a row past it lands in another head's.
    void checkContext(uint32_t newTokens) const
    {
        if (newTokens > maxRuntimeContext - tokensSoFar_)
            throw std::length_error(
                "smolvlm2::Net: " + std::to_string(newTokens) + " more tokens after " + std::to_string(tokensSoFar_) +
                ", the context holds " + std::to_string(maxRuntimeContext));
    }

    // One forward: an optional view, then its text. A step that yields no token
    // closes the decoder's gate. The caches advance their counts on the GPU.
    void step(
        const vai::Tensor& view, const vai::Tensor& inTokenIds, vai::Tensor* nextTokenId, vai::Tensor* logits = nullptr)
    {
        decoder.setGateOpen(nextTokenId != nullptr);
        tokensSoFar_ += inTokenIds.shape()[0] + (view.validShape() ? modelCfg.tokensPerView() : 0);

        vai::TensorRefDict outputs;
        if (nextTokenId)
            outputs.emplace("nextTokenId", nextTokenId);
        if (logits)
            outputs.emplace("logits", logits);

        vai::TensorDict inputs = { { "inTokenIds", inTokenIds } };
        if (view.validShape())
            inputs.emplace("inImage", view);

        (*this)(std::move(inputs), std::move(outputs), false);
    }
};


}   // namespace model::experimental::smolvlm2

#endif   // EXPERIMENTAL_SMOLVLM2_NET_H
