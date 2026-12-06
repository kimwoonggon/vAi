/*=============================================================================
  Written by   (contributor)
  Model        VLA-JEPA (Qwen3-VL-2B backbone read at its <|embodied_action|> tokens,
               and a GR00T-style flow-matching DiT-B action head)
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_JEPA_NET_H
#define EXPERIMENTAL_VLA_JEPA_NET_H

#include "groups/decoder.h"
#include "models/experimental/gr00t17/groups/action-dit.h"
#include "models/experimental/gr00t17/groups/action-encoder.h"
#include "models/experimental/gr00t17/groups/vision-encoder.h"
#include "vai/groups/feed-forward.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/cyclic-table-reader.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::vla_jepa {

namespace gr00t = model::experimental::gr00t17::group;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - VLA-JEPA - Qwen3-VL-2B (all 28 decoder blocks) and a DiT-B action head
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;                                 // checkpoint folder under data/ckpts/vla_jepa/lerobot/
    uint32_t cameras = 2;                                // observation.images.image, .image2
    uint32_t imageSize = 224;                            // resize_images_to, square
    uint32_t visionSize = 256;                           // what Qwen3-VL's processor makes of it (smartResize)
    uint32_t patchSize = 16;                             // pixels per patch side
    uint32_t mergeSize = 2;                              // patches per image token side
    uint32_t vocabSize = 151936;                         // embedding rows (the added tokens fit in the spare ones)
    uint32_t imageTokenId = 151655;                      // <|image_pad|>, one placeholder per image token
    uint32_t embodiedTokenId = 151697;                   // <|embodied_action|>, added after <|action_0..27|>
    uint32_t condTokens = 32;                            // num_embodied_action_tokens_per_instruction
    uint32_t promptTail = 6;                             // tokens after the last <|embodied_action|>: '.' and the reply opener
    std::array<uint32_t, 3> deepstack = { 5, 11, 17 };   // the vision blocks feeding decoder blocks 0, 1 and 2
    uint32_t stateDim = 8;                               // the robot's state
    uint32_t actionDim = 7;                              // one action
    uint32_t actionChunk = 7;                            // actions one chunk carries
    uint32_t hiddenDim = 1024;                           // action_hidden_size: DiT output, state / decoder hidden
    uint32_t timestepBuckets = 1000;                     // action_num_timestep_buckets

    vai::TransformerConfig vision = vm(24, 1024, 4096);         // Qwen3-VL-2B's ViT
    vai::TransformerConfig language = lm(28, 2048, 16, 6144);   // Qwen3-VL-2B's decoder
    vai::TransformerConfig action = dit(16, 12, 64);            // DiT-B, 16 blocks

    // Rows of the DiT's condition: 1 + scale and shift of every block's first norm, then
    // 1 + scale and shift of its final norm.
    constexpr uint32_t condRows() const { return 2 * action.nBlocks + 2; }
    constexpr uint32_t crossBlocks() const { return (action.nBlocks + 1) / 2; }
    constexpr uint32_t tokensPerImage() const
    {
        const uint32_t side = visionSize / (patchSize * mergeSize);
        return side * side;
    }
    // The DiT's sequence: the state token, the condTokens learned queries, the actions.
    constexpr uint32_t prefixTokens() const { return 1 + condTokens; }

    static constexpr ModelConfig libero() { return { .variant = "LIBERO" }; }

private:
    // Qwen3-VL's ViT: 16 heads and the axial 2D RoPE over mergeSize x mergeSize tiles.
    static constexpr vai::TransformerConfig vm(uint32_t nBlocks, uint32_t embedDim, uint32_t ffnHiddenDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = embedDim / 16,
            .ffnHiddenDim = ffnHiddenDim,
            .ffnActType = vai::ActType::GeluTanh,
            .normEps = 1e-6f,
            .ropeCfg =
                vai::RopeConfig{
                    .posType = vai::RopePosType::Grid2D,
                    .base = 10000.0f,
                    .tileSize = 2,
                },
        };
    }

    // Qwen3's decoder: 128-wide heads over 8 KV heads, QK-normed, SwiGLU, interleaved MRoPE.
    static constexpr vai::TransformerConfig lm(
        uint32_t nBlocks, uint32_t embedDim, uint32_t numQHeads, uint32_t ffnHiddenDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = embedDim,
            .headDim = 128,
            .numQHeads = numQHeads,
            .numKVHeads = 8,
            .ffnHiddenDim = ffnHiddenDim,
            .ffnActType = vai::ActType::Silu,
            .normEps = 1e-6f,
            .withQkNorm = true,
            .ropeCfg =
                vai::RopeConfig{
                    .posType = vai::RopePosType::MRoPE,
                    .base = 5000000.0f,
                    .mropeSection = { 24, 20, 20 },
                },
        };
    }

    // The action DiT: diffusers BasicTransformerBlock, gelu(tanh) FFN 4x wide, eps 1e-5.
    static constexpr vai::TransformerConfig dit(uint32_t nBlocks, uint32_t numHeads, uint32_t headDim)
    {
        return {
            .nBlocks = nBlocks,
            .embedDim = numHeads * headDim,
            .headDim = headDim,
            .numQHeads = numHeads,
            .ffnHiddenDim = 4 * numHeads * headDim,
            .ffnActType = vai::ActType::GeluTanh,
            .normEps = 1e-5f,
            .ropeCfg = std::nullopt,   // no RoPE: the action rows carry learned positions
        };
    }
};


struct RuntimeConfig
{
    uint32_t maxTokens = 512;   // backbone tokens, images and text, the prompt buffers hold
    uint32_t denoiseSteps = 4;  // num_inference_timesteps
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - prefill() runs the views and the prompt through Qwen3-VL and leaves the DiT its
// context; decode() runs the Euler steps.
//
// prefill: images -> ViT (+DeepStack) -> placed at the <|image_pad|> rows of the token
//          embeddings -> 28 decoder blocks -> the 32 <|embodied_action|> rows -> each
//          cross block's K and V. The state goes through the state encoder and joins
//          the DiT's 32 learned queries: the first 33 rows of the DiT's sequence.
// decode:  x <- x + v(x, t) / steps, t = 0, 1/4, 2/4, 3/4 (noise at t = 0), v from
//          [prefix; actionEncoder(x, t) + pos] -> DiT -> last 7 rows -> action decoder.
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;

    gr00t::VisionEncoder visionEncoder;
    vai::node::TokenEmbedding embedding;
    vai::node::IndexCopy imageCopy;
    group::Decoder decoder;
    vai::node::Slice condRows;                 // the <|embodied_action|> rows
    std::vector<gr00t::KvProjection> crossKv;   // one per cross-attention block of the DiT
    vai::group::FeedForward stateEncoder;
    vai::node::TokenEmbedding futureTokens;    // the DiT's learned queries, rows 0..condTokens-1
    vai::node::Concat catPrefix;

    vai::node::CyclicTableReader stepTable;
    vai::node::Slice ditCond;
    vai::node::Slice timeBias;
    vai::node::Slice positions;
    gr00t::ActionEncoder actionEncoder;
    vai::node::Concat catSequence;
    gr00t::ActionDiT actionDiT;
    vai::node::Slice actionRows;
    vai::node::Linear actionDecoder;
    vai::node::Linear velocityHead;

    eva::Buffer causalMask;
    eva::Buffer imageIndex;       // the image tokens' rows
    eva::Buffer tokenPositions;   // [T, 3], each token's MRoPE (t, h, w)

    // What the prefill leaves for the denoise steps.
    vai::Tensor prefix;   // [prefixTokens, action.embedDim]
    std::vector<vai::Tensor> crossK, crossV;

    // Tapped for verification.
    static constexpr uint32_t midBlock = 13;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , visionEncoder({
          .base = modelCfg.vision,
          .patchSize = modelCfg.patchSize,
          .mergeSize = modelCfg.mergeSize,
          .deepstack = modelCfg.deepstack,
          .outDim = modelCfg.language.embedDim,
      })
    , embedding({
          .vocabSize = modelCfg.vocabSize,
          .embedDim = modelCfg.language.embedDim,
      })
    , decoder({
          .base = modelCfg.language,
          .deepstackCount = uint32_t(modelCfg.deepstack.size()),
      })
    , condRows({ .start = -int64_t(modelCfg.condTokens + modelCfg.promptTail), .count = modelCfg.condTokens })
    , stateEncoder({
          .inDim = modelCfg.stateDim,
          .hiddenDim = modelCfg.hiddenDim,
          .outDim = modelCfg.action.embedDim,
          .actType = vai::ActType::Relu,
      })
    , futureTokens({
          .vocabSize = modelCfg.condTokens,
          .embedDim = modelCfg.action.embedDim,
      })
    , stepTable({ .numRows = runtimeCfg.denoiseSteps })
    , ditCond({ .start = 0, .count = modelCfg.condRows() })
    , timeBias({ .start = modelCfg.condRows() })
    , positions({ .start = modelCfg.condRows() + 1, .count = modelCfg.actionChunk })
    , actionEncoder({ .actionDim = modelCfg.actionDim, .embedDim = modelCfg.action.embedDim })
    , actionDiT({ .base = modelCfg.action, .outDim = modelCfg.hiddenDim })
    , actionRows({ .start = modelCfg.prefixTokens(), .count = modelCfg.actionChunk })
    , actionDecoder({
          .inDim = modelCfg.hiddenDim,
          .outDim = modelCfg.hiddenDim,
          .actType = vai::ActType::Relu,
      })
    , velocityHead({
          .inDim = modelCfg.hiddenDim,
          .outDim = modelCfg.actionDim,
          .acceptResidual = true,
          .scalarScale = 1.0f / runtimeCfg.denoiseSteps,   // Euler: x + dt * v
      })
    {
        const uint32_t crossBlocks = modelCfg.crossBlocks();
        crossKv.reserve(crossBlocks);
        for (uint32_t j = 0; j < crossBlocks; ++j)
            crossKv.emplace_back(gr00t::KvProjection::Config{
                .base = modelCfg.action,
                .contextDim = modelCfg.language.embedDim,
            });
        crossK.resize(crossBlocks);
        crossV.resize(crossBlocks);

        // clang-format off
        input("inTokenIds") - embedding -   "in0"/imageCopy;
        input("inImages") - visionEncoder - "in1"/imageCopy;
        imageCopy - decoder - condRows;

        for (size_t j = 0; j < modelCfg.deepstack.size(); ++j)
        {
            const std::string tap = "deep" + std::to_string(j);
            visionEncoder/tap - tap/decoder;
        }

        // Every cross block attends to the same 32 conditioning tokens.
        for (uint32_t j = 0; j < crossBlocks; ++j)
        {
            const std::string n = std::to_string(j);
            condRows - crossKv[j];
            crossKv[j]/"K" - output("outCrossK" + n);
            crossKv[j]/"V" - output("outCrossV" + n);
            input("inCrossK" + n) - ("K" + n)/actionDiT;
            input("inCrossV" + n) - ("V" + n)/actionDiT;
        }

        input("inState")     - stateEncoder - "in0"/catPrefix;
        input("inFutureIds") - futureTokens - "in1"/catPrefix;
        catPrefix - output("outPrefix");

        input("inPrefix") -                  "in0"/catSequence;
        input("inActions") - actionEncoder - "in1"/catSequence;
        input("inActions") -                            "residual"/velocityHead;
        catSequence - actionDiT - actionRows - actionDecoder - velocityHead - output("outActions");

        input("inActions") - stepTable;
        stepTable - ditCond -   "cond"/actionDiT;
        stepTable - timeBias -  "timeBias"/actionEncoder;
        stepTable - positions - "positions"/actionEncoder;

        // For comparing with a reference
        visionEncoder - output("outImageTokens");
        for (size_t j = 0; j < modelCfg.deepstack.size(); ++j)
            visionEncoder/("deep" + std::to_string(j)) - output("outDeep" + std::to_string(j));
        decoder.blocks[0] - output("outHidden0");
        decoder.blocks[midBlock] - output("outHiddenMid");
        condRows - output("outCond");
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);

        imageIndex = hostBuffer(runtimeCfg.maxTokens);
        imageCopy.setIndex(imageIndex);
        decoder.setImageIndex(imageIndex);

        tokenPositions = hostBuffer(runtimeCfg.maxTokens * 3);
        decoder.setPositions(tokenPositions);

        velocityHead.setODtype(vai::Dtype::Fp32, dtypeKey());
    }

    // Input: images [cameras, 3, imageSize, imageSize] in [-1, 1]. promptTokenIds [T],
    //        on the host, the chat prompt with each image's placeholders expanded and
    //        the condTokens <|embodied_action|> tokens promptTail from its end.
    //        state [1, stateDim], normalized.
    // debug: extra prefill outputs by name (outImageTokens, outDeep0..2, outHidden0,
    //        outHiddenMid, outCond), for verification.
    void prefill(
        const vai::Tensor& images, const vai::Tensor& promptTokenIds, const vai::Tensor& state,
        vai::TensorRefDict debug = {})
    {
        VAI_ASSERT(promptTokenIds.hasHostData());

        const auto& shape = images.shape();
        const uint32_t pixelsPerToken = modelCfg.patchSize * modelCfg.mergeSize;
        VAI_ASSERT(shape.size() == 4 && shape[1] == 3);
        VAI_ASSERT(shape[2] % pixelsPerToken == 0 && shape[3] % pixelsPerToken == 0);

        const uint32_t total = promptTokenIds.shape()[0];
        if (total > runtimeCfg.maxTokens)
            throw std::invalid_argument("vla_jepa::Net::prefill: prompt longer than RuntimeConfig::maxTokens");

        // The conditioning rows sit at a fixed distance from the end (condRows' start).
        const uint32_t* ids = static_cast<const uint32_t*>(promptTokenIds.hostData());
        const uint32_t tail = modelCfg.condTokens + modelCfg.promptTail;
        if (total < tail || !std::all_of(ids + total - tail, ids + total - modelCfg.promptTail, [&](uint32_t id) {
                return id == modelCfg.embodiedTokenId;
            }) || std::count(ids, ids + total, modelCfg.embodiedTokenId) != modelCfg.condTokens)
            throw std::invalid_argument("vla_jepa::Net::prefill: the <|embodied_action|> tokens are not where the "
                                        "prompt template puts them");

        sync();   // The GPU may still be reading the positions and imageIndex.

        // A text token takes the next position on all three axes. An image's tokens
        // share t, spread over h and w by their row and column of its th x tw token
        // grid, and move the text after them on by the longer side.
        uint32_t* pos = (uint32_t*)tokenPositions.map();
        uint32_t* index = (uint32_t*)imageIndex.map();
        const uint32_t imageCount = shape[0];
        const uint32_t th = shape[2] / pixelsPerToken;
        const uint32_t tw = shape[3] / pixelsPerToken;
        const uint32_t tokensPerImage = th * tw;

        uint32_t p = 0;
        uint32_t image = 0;
        for (uint32_t n = 0; n < total;)
        {
            if (ids[n] != modelCfg.imageTokenId)
            {
                uint32_t* at = pos + 3 * size_t(n);
                at[0] = at[1] = at[2] = p++;
                ++n;
                continue;
            }

            if (imageCount == image || total - n < tokensPerImage ||
                !std::all_of(
                    ids + n, ids + n + tokensPerImage, [&](uint32_t id) { return id == modelCfg.imageTokenId; }))
                throw std::runtime_error("VLA-JEPA image placeholders do not match the image batch");

            for (uint32_t r = 0; r < th; ++r)
                for (uint32_t c = 0; c < tw; ++c)
                {
                    const uint32_t k = n + r * tw + c;
                    uint32_t* at = pos + 3 * size_t(k);
                    at[0] = p;
                    at[1] = p + r;
                    at[2] = p + c;
                    *index++ = k;
                }

            p += std::max(th, tw);
            n += tokensPerImage;
            ++image;
        }
        if (image != imageCount)
            throw std::runtime_error("VLA-JEPA image placeholders do not match the image batch");

        visionEncoder.setGridWidth(tw * modelCfg.mergeSize);

        std::vector<uint32_t> futureIds(modelCfg.condTokens);
        std::iota(futureIds.begin(), futureIds.end(), 0u);

        vai::TensorRefDict outputs = std::move(debug);
        outputs.emplace("outPrefix", &prefix);
        for (size_t j = 0; j < crossK.size(); ++j)
        {
            outputs.emplace("outCrossK" + std::to_string(j), &crossK[j]);
            outputs.emplace("outCrossV" + std::to_string(j), &crossV[j]);
        }

        // clang-format off
        (*this)({
            { "inImages", images },
            { "inTokenIds", promptTokenIds },
            { "inState", state },
            { "inFutureIds", vai::Tensor({ modelCfg.condTokens }).setData(futureIds.data()) },
        }, std::move(outputs), false);
        // clang-format on
    }

    // Rows one denoise step reads: the condition, the action encoder's time bias and
    // its position rows.
    uint32_t stepRows() const { return modelCfg.condRows() + 1 + modelCfg.actionChunk; }

    // Input: action [actionChunk, actionDim], initialized with noise.
    // Output: denoised (normalized) actions in the same GPU tensor.
    void decode(vai::Tensor* action)
    {
        rewind();
        for (uint32_t step = 0; step < runtimeCfg.denoiseSteps; ++step)
            denoise(action);
    }

    // decode() one step at a time: rewind(), then denoiseSteps calls to denoise().
    void rewind()
    {
        sync();   // The GPU may still be reading stepTable's counter.
        stepTable.rewind();
    }

    void denoise(vai::Tensor* action)
    {
        VAI_ASSERT(action);
        vai::TensorDict inputs = { { "inActions", *action }, { "inPrefix", prefix } };
        for (size_t j = 0; j < crossK.size(); ++j)
        {
            inputs.emplace("inCrossK" + std::to_string(j), crossK[j]);
            inputs.emplace("inCrossV" + std::to_string(j), crossV[j]);
        }
        (*this)(std::move(inputs), { { "outActions", action } }, false);
    }

private:
    eva::Buffer hostBuffer(uint32_t words)
    {
        return device().createBuffer({
            .size = words * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
    }
};


}   // namespace model::experimental::vla_jepa

#endif   // EXPERIMENTAL_VLA_JEPA_NET_H
