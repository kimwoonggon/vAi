/*=============================================================================
  Written by   (contributor)
  Model        Evo-1 (MINT-SJTU, CVPR 2026): InternVL3-1B (InternViT-300M, Qwen2.5-0.5B
               cut to 14 blocks) read whole as the context of a cross-attention
               flow-matching action head
=============================================================================*/

#ifndef EXPERIMENTAL_EVO1_NET_H
#define EXPERIMENTAL_EVO1_NET_H

#include "groups/action-head.h"
#include "groups/decoder.h"
#include "groups/vision-encoder.h"
#include "vai/groups/feed-forward.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/cyclic-table-reader.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/token-embedding.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::evo1 {

namespace gr00t = model::experimental::gr00t17::group;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - Evo-1 (official checkpoints MINT-SJTU/Evo1_<variant>)
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;        // checkpoint folder under data/ckpts/evo1/mint/
    const char* armKey;         // the robot's entry in norm_stats.json
    uint32_t views = 3;         // image placeholders in the prompt (max views)
    uint32_t cameras = 2;       // views the robot gives; the rest are black and masked
    uint32_t imageSize = 448;   // one tile per view (max_num 1)
    uint32_t patchSize = 14;
    uint32_t vocabSize = 151674;
    uint32_t imgContextId = 151667;   // <IMG_CONTEXT>
    uint32_t padId = 151643;          // <|endoftext|>, the tokenizer's pad
    uint32_t promptTokens = 1024;     // max_text_length: the prompt is padded to it
    uint32_t horizon = 50;            // actions per chunk
    uint32_t actionDim = 24;          // per action, padded (per_action_dim)
    uint32_t stateDim = 24;           // padded
    uint32_t robotActionDim = 7;      // the action mask's ones / the dims the robot takes
    uint32_t robotStateDim = 8;
    uint32_t stateHidden = 1024;
    uint32_t headHidden = 1024;
    uint32_t timeRows = 1000;   // time_pos_enc's rows

    vai::TransformerConfig vision = {
        .nBlocks = 24,
        .embedDim = 1024,
        .headDim = 64,
        .ffnHiddenDim = 4096,
        .ffnActType = vai::ActType::Gelu,
        .normEps = 1e-6f,
    };
    vai::TransformerConfig language = {
        .nBlocks = 14,
        .embedDim = 896,
        .headDim = 64,
        .numQHeads = 14,
        .numKVHeads = 2,
        .ffnHiddenDim = 4864,
        .ffnActType = vai::ActType::Silu,
        .normEps = 1e-6f,
        // Qwen2's 1D RoPE: MRoPE with the three positions equal.
        .ropeCfg =
            vai::RopeConfig{ .posType = vai::RopePosType::MRoPE, .base = 1000000.0f, .mropeSection = { 16, 8, 8 } },
    };
    vai::TransformerConfig action = {
        .nBlocks = 8,
        .embedDim = 896,
        .headDim = 112,
        .numQHeads = 8,
        .ffnHiddenDim = 4 * 896,
        .ffnActType = vai::ActType::Gelu,
        .normEps = 1e-5f,
    };

    constexpr uint32_t tokensPerImage() const
    {
        const uint32_t side = imageSize / patchSize / 2;
        return side * side;
    }

    static constexpr ModelConfig libero() { return { .variant = "LIBERO", .armKey = "libero_robot" }; }
};


struct RuntimeConfig
{
    uint32_t denoiseSteps = 50;   // num_inference_timesteps; the official server's 50 (LeRobot: 32)
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - prefill() runs the views and the prompt through InternVL3 and leaves the head
// its context's keys and values; decode() runs the Euler steps.
//
// prefill: views -> InternViT -> pixel shuffle -> mlp1 -> placed at the <IMG_CONTEXT>
//          rows of the token embeddings -> 14 Qwen2 blocks + final norm -> every row,
//          and the state encoder's token after them -> each head block's K and V.
// decode:  x <- x + v(x, t) / steps, t = i / steps (noise at t = 0), the step's time
//          row int(t * 999) of time_pos_enc added after every block's second norm.
//
// The decoder's rows stand in another order than the prompt's: the rows attention reads
// first (valid), then the padding and the masked view's image tokens. Their keys reach
// the head unordered, so nothing downstream sees the order.
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;

    group::VisionEncoder visionEncoder;
    vai::node::TokenEmbedding embedding;
    vai::node::IndexCopy imageCopy;
    group::Decoder decoder;
    vai::group::FeedForward stateEncoder;
    vai::node::Concat catContext;
    std::vector<gr00t::KvProjection> crossKv;

    vai::node::CyclicTableReader stepTable;       // per step: every block's norm2 scale and shift (FP32)
    vai::node::CyclicTableReader positionTable;   // the action encoder's sinusoids, one row
    group::ActionHead actionHead;

    eva::Buffer causalMask;
    eva::Buffer imageIndex;       // the image tokens' rows (decoder order)
    eva::Buffer tokenPositions;   // [valid, 3]

    std::vector<vai::Tensor> crossK, crossV;

    // The last prefill's layout: row r of the decoder holds prompt token order[r].
    std::vector<uint32_t> order;
    uint32_t validRows = 0;

    static constexpr uint32_t midBlock = 6;

    std::vector<uint32_t> timeRows;   // the time_pos_enc row of every step, as the loader filled the table

    bool faultRopeByRow = false;   // deliberate fault (demo --perturb rope): RoPE by decoder row

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , visionEncoder({
          .base = modelCfg.vision,
          .patchSize = modelCfg.patchSize,
          .imageSize = modelCfg.imageSize,
          .outDim = modelCfg.language.embedDim,
      })
    , embedding({ .vocabSize = modelCfg.vocabSize, .embedDim = modelCfg.language.embedDim })
    , decoder({ .base = modelCfg.language, .tokens = modelCfg.promptTokens })
    , stateEncoder({
          .inDim = modelCfg.stateDim,
          .hiddenDim = modelCfg.stateHidden,
          .outDim = modelCfg.action.embedDim,
          .actType = vai::ActType::Relu,
      })
    , catContext({ .axis = -2 })
    , stepTable({ .numRows = runtimeCfg.denoiseSteps })
    , positionTable({ .numRows = 1 })
    , actionHead({
          .base = modelCfg.action,
          .horizon = modelCfg.horizon,
          .actionDim = modelCfg.actionDim,
          .headHidden = modelCfg.headHidden,
          .dt = 1.0f / float(runtimeCfg.denoiseSteps),
      })
    {
        const uint32_t L = modelCfg.action.nBlocks;
        crossKv.reserve(L);
        for (uint32_t j = 0; j < L; ++j)
            crossKv.emplace_back(gr00t::KvProjection::Config{
                .base = modelCfg.action,
                .contextDim = modelCfg.language.embedDim,
            });
        crossK.resize(L);
        crossV.resize(L);

        // clang-format off
        input("inTokenIds") - embedding -                           "in0"/imageCopy;
        input("inImages")   - visionEncoder -                       "in1"/imageCopy;
        input("inClassIds") - "classId"/visionEncoder;
        imageCopy - decoder -                                       "in0"/catContext;
        input("inState") - stateEncoder -                           "in1"/catContext;

        for (uint32_t j = 0; j < L; ++j)
        {
            const std::string n = std::to_string(j);
            catContext - crossKv[j];
            crossKv[j]/"K" - output("outCrossK" + n);
            crossKv[j]/"V" - output("outCrossV" + n);
            input("inCrossK" + n) - ("K" + n)/actionHead;
            input("inCrossV" + n) - ("V" + n)/actionHead;
        }

        input("inActions") - actionHead - output("outActions");
        input("inActions") - stepTable -     "cond"/actionHead;
        input("inActions") - positionTable - "positions"/actionHead;

        // For comparing with a reference
        visionEncoder/"vit" - output("outVit");
        visionEncoder - output("outVisionTokens");
        decoder.blocks[0] - output("outHidden0");
        decoder.blocks[midBlock] - output("outHiddenMid");
        decoder - output("outFused");
        stateEncoder - output("outStateToken");
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);

        imageIndex = hostBuffer(modelCfg.views * modelCfg.tokensPerImage());
        imageCopy.setIndex(imageIndex);

        tokenPositions = hostBuffer(modelCfg.promptTokens * 3);
        decoder.setPositions(tokenPositions);

        // The norm coefficients stay FP32 under FP16; so does the chunk across the steps.
        stepTable.setODtype(vai::Dtype::Fp32, dtypeKey());
        for (auto& s : actionHead.condSubTables)
            s.setODtype(vai::Dtype::Fp32, dtypeKey());
        for (auto& b : actionHead.blocks)
            for (auto& s : b.condRows)
                s.setODtype(vai::Dtype::Fp32, dtypeKey());
        actionHead.velocity.setODtype(vai::Dtype::Fp32, dtypeKey());
    }

    // Input: images [views, 3, S, S], ImageNet-normalized, the absent views black.
    //        promptTokenIds [promptTokens] on the host, the prompt as the tokenizer pads
    //        it (processing.h's promptTokens).
    //        state [1, stateDim], normalized and padded.
    // debug: extra prefill outputs by name (outVit, outVisionTokens, outHidden0,
    //        outHiddenMid, outFused, outStateToken), rows in decoder order (order).
    void prefill(
        const vai::Tensor& images, const vai::Tensor& promptTokenIds, const vai::Tensor& state,
        vai::TensorRefDict debug = {})
    {
        VAI_ASSERT(promptTokenIds.hasHostData());
        [[maybe_unused]] const auto& shape = images.shape();   // read by the asserts only
        VAI_ASSERT(shape.size() == 4 && shape[0] == modelCfg.views && shape[1] == 3);
        VAI_ASSERT(shape[2] == modelCfg.imageSize && shape[3] == modelCfg.imageSize);

        const uint32_t T = modelCfg.promptTokens;
        if (promptTokenIds.shape()[0] != T)
            throw std::invalid_argument("evo1::Net::prefill: the prompt must be padded to ModelConfig::promptTokens");
        const uint32_t* ids = static_cast<const uint32_t*>(promptTokenIds.hostData());

        // The attention mask: padding, and the image tokens of the views past cameras.
        const uint32_t perImage = modelCfg.tokensPerImage();
        std::vector<uint32_t> imageRows;   // prompt index of every image token, view-major
        std::vector<char> valid(T);
        for (uint32_t n = 0; n < T; ++n)
        {
            bool keep = ids[n] != modelCfg.padId;
            if (ids[n] == modelCfg.imgContextId)
            {
                keep = imageRows.size() / perImage < modelCfg.cameras;
                imageRows.push_back(n);
            }
            valid[n] = keep;
        }
        if (imageRows.size() != modelCfg.views * perImage)
            throw std::runtime_error("evo1::Net::prefill: the prompt's image placeholders do not match the views");

        order.clear();
        for (uint32_t n = 0; n < T; ++n)
            if (valid[n])
                order.push_back(n);
        const uint32_t nValid = uint32_t(order.size());
        for (uint32_t n = 0; n < T; ++n)
            if (!valid[n])
                order.push_back(n);
        std::vector<uint32_t> rowOf(T);
        for (uint32_t r = 0; r < T; ++r)
            rowOf[order[r]] = r;

        sync();   // The GPU may still read the index and the positions.

        std::vector<uint32_t> rowIds(T);
        for (uint32_t r = 0; r < T; ++r)
            rowIds[r] = ids[order[r]];
        uint32_t* index = (uint32_t*)imageIndex.map();
        for (size_t k = 0; k < imageRows.size(); ++k)
            index[k] = rowOf[imageRows[k]];
        uint32_t* pos = (uint32_t*)tokenPositions.map();
        for (uint32_t r = 0; r < nValid; ++r)
            pos[3 * r] = pos[3 * r + 1] = pos[3 * r + 2] = faultRopeByRow ? r : order[r];

        if (nValid != validRows)
        {
            decoder.setValidRows(nValid, T);
            validRows = nValid;
            invalidateCommandBuffer();
        }

        std::vector<uint32_t> classIds(modelCfg.views, 0u);
        vai::TensorRefDict outputs = std::move(debug);
        for (size_t j = 0; j < crossK.size(); ++j)
        {
            outputs.emplace("outCrossK" + std::to_string(j), &crossK[j]);
            outputs.emplace("outCrossV" + std::to_string(j), &crossV[j]);
        }

        // clang-format off
        (*this)({
            { "inImages", images },
            { "inClassIds", vai::Tensor({ modelCfg.views, 1 }).setData(classIds.data()) },
            { "inTokenIds", vai::Tensor({ T }).setData(rowIds.data()) },
            { "inState", state },
        }, std::move(outputs), false);
        // clang-format on
    }

    // Input: action [horizon, actionDim], the masked noise (FP32).
    // Output: the denoised (normalized) chunk in the same tensor.
    void decode(vai::Tensor* action)
    {
        rewind();
        for (uint32_t step = 0; step < runtimeCfg.denoiseSteps; ++step)
            denoise(action);
    }

    void rewind()
    {
        sync();   // The GPU may still read the table readers' counters.
        stepTable.rewind();
        positionTable.rewind();
    }

    void denoise(vai::Tensor* action)
    {
        VAI_ASSERT(action);
        vai::TensorDict inputs = { { "inActions", *action } };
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


}   // namespace model::experimental::evo1

#endif   // EXPERIMENTAL_EVO1_NET_H
