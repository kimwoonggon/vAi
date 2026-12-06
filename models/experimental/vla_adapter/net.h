/*=============================================================================
  Written by   (contributor)
  Model        VLA-Adapter (OpenHelix, AAAI 2026): Prismatic's DINOv2 + SigLIP
               fused vision and Qwen2.5-0.5B, every LLM layer read by a 24-block
               bridge-attention L1 regression head (the Pro head)
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_ADAPTER_NET_H
#define EXPERIMENTAL_VLA_ADAPTER_NET_H

#include "groups/action-head.h"
#include "groups/vision-tower.h"
#include "vai/groups/feed-forward.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/index-copy.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::vla_adapter {

using LanguageModel = vai::group::Transformer<vai::TransformerType::Default>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - VLA-Adapter (official checkpoints VLA-Adapter/LIBERO-<suite>-Pro)
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;    // checkpoint folder under data/ckpts/vla_adapter/openhelix/
    const char* suiteKey;   // dataset_statistics.json's entry
    uint32_t views = 2;     // third-person + wrist (num_images_in_input)
    uint32_t imageSize = 224;
    uint32_t patchSize = 14;
    uint32_t vocabSize = 151936;   // Qwen2.5's embedding rows; the 64 action queries follow them
    uint32_t actionQueries = 64;   // NUM_TOKENS
    uint32_t placeholderId = 1;    // the id predict_action writes at the queries' rows
    uint32_t stopId = 2;           // STOP_INDEX
    uint32_t taskRows = 512;       // the head's num_task_tokens: hidden-state rows [0, 512)
    uint32_t chunk = 8;            // NUM_ACTIONS_CHUNK
    uint32_t actionDim = 7;
    uint32_t proprioDim = 8;
    uint32_t dinoPrefix = 5;   // class token + 4 registers

    // The towers run up to the block Prismatic reads (the second to last).
    vai::TransformerConfig dino = {
        .nBlocks = 23,
        .embedDim = 1024,
        .headDim = 64,
        .ffnHiddenDim = 4096,
        .ffnActType = vai::ActType::Gelu,
        .normEps = 1e-6f,
        .ropeCfg = std::nullopt,   // learned positions, in the patch projection's bias
    };
    vai::TransformerConfig siglip = {
        .nBlocks = 26,
        .embedDim = 1152,
        .headDim = 72,
        .ffnHiddenDim = 4304,
        // Exact GELU, not SigLIP's tanh one: timm 0.9.10's vit_so400m_patch14_siglip_224
        // sets no act_layer and Prismatic passes act_layer = None, so nn.GELU runs.
        .ffnActType = vai::ActType::Gelu,
        .normEps = 1e-6f,
        .ropeCfg = std::nullopt,
    };
    vai::TransformerConfig language = {
        .nBlocks = 24,
        .embedDim = 896,
        .headDim = 64,
        .numQHeads = 14,
        .numKVHeads = 2,
        .ffnHiddenDim = 4864,
        .ffnActType = vai::ActType::Silu,
        .normEps = 1e-6f,
        .ropeCfg = vai::RopeConfig{ .base = 1000000.0f },
    };
    uint32_t headBlocks = 24;
    uint32_t headHeads = 8;

    constexpr uint32_t patchesPerView() const { return (imageSize / patchSize) * (imageSize / patchSize); }
    constexpr uint32_t numPatches() const { return views * patchesPerView(); }   // NUM_PATCHES
    constexpr uint32_t visionDim() const { return dino.embedDim + siglip.embedDim; }

    static constexpr ModelConfig liberoSpatial()
    {
        return { .variant = "LIBERO-Spatial-Pro", .suiteKey = "libero_spatial_no_noops" };
    }
};


// Wiring faults, for showing the verification catches them (demo --perturb).
struct NetFaults
{
    bool layerOffset = false;        // head block i reads hidden_states[i], not [i + 1]
    bool lastEncoderLayer = false;   // both towers read their last block, not the second to last
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - one policy step: two views, the prompt and the proprio in, the normalized
// 8 x 7 chunk out, in one forward.
//
//   views -> DINOv2 (block 22) | SigLIP (block 25) -> concat channels [512, 2176]
//         -> projector fc1 GELU fc2 GELU fc3 -> [512, 896]
//   sequence rows: [prompt token 0, 512 patches, prompt tokens 1 .. P-1, 64 action
//         queries, stop] (N = P + 577): token embeddings (the queries are extra rows of
//         the table) with the patches copied in at rows 1 .. 512
//   Qwen2.5 (24 causal blocks, RoPE at 0 .. N-1) -> hidden_states[1 .. 24], the last
//         after the final RMSNorm
//   head block i reads hidden_states[i + 1]: task rows [0, 512) and the 64 rows from
//         NUM_PATCHES + NUM_PROMPT_TOKENS = 512 + P - 1 (the official slice: the last
//         prompt token and the first 63 queries), with the proprio token after them.
//
// The action rows move with the prompt's length: setPromptLength() before a forward
// whose prompt is new; it re-records.
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    NetFaults faults;

    group::VisionTower dino, siglip;
    vai::node::Concat catFeatures;           // [V, 256, 2176]
    vai::node::Reshape flatPatches;          // [512, 2176]
    vai::node::Linear proj1, proj2, proj3;   // -> [512, 896]
    vai::node::TokenEmbedding embedding;     // [N] -> [N, 896]
    vai::node::IndexCopy patchCopy;          // patches at rows 1 .. 512
    LanguageModel decoder;
    vai::group::FeedForward proprioProjector;   // [1, 8] -> [1, 896]
    std::vector<vai::node::Slice> taskRows, actionRows;
    std::vector<vai::node::Concat> catAdapter;   // [h_a; p]
    group::ActionHead head;

    eva::Buffer causalMask;
    eva::Buffer patchIndex;

    uint32_t promptLength = 0;   // P of the recording

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg, const NetFaults& faults = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , faults(faults)
    , dino({ .base = towerConfig(modelCfg.dino, faults),
             .patchSize = modelCfg.patchSize,
             .imageSize = modelCfg.imageSize,
             .prefixTokens = modelCfg.dinoPrefix })
    , siglip({ .base = towerConfig(modelCfg.siglip, faults),
               .patchSize = modelCfg.patchSize,
               .imageSize = modelCfg.imageSize })
    , catFeatures({ .axis = -1 })
    , flatPatches({ -1, int64_t(modelCfg.visionDim()) }, 3)
    , proj1({ .inDim = modelCfg.visionDim(), .outDim = 4 * modelCfg.visionDim(), .actType = vai::ActType::Gelu })
    , proj2({ .inDim = 4 * modelCfg.visionDim(), .outDim = modelCfg.language.embedDim, .actType = vai::ActType::Gelu })
    , proj3({ .inDim = modelCfg.language.embedDim, .outDim = modelCfg.language.embedDim })
    , embedding({ .vocabSize = modelCfg.vocabSize + modelCfg.actionQueries, .embedDim = modelCfg.language.embedDim })
    , decoder({ .base = modelCfg.language })
    , proprioProjector({
          .inDim = modelCfg.proprioDim,
          .hiddenDim = modelCfg.language.embedDim,
          .outDim = modelCfg.language.embedDim,
          .actType = vai::ActType::Gelu,
      })
    , head({
          .nBlocks = modelCfg.headBlocks,
          .dim = modelCfg.language.embedDim,
          .chunkIn = modelCfg.actionDim * modelCfg.language.embedDim,
          .actionDim = modelCfg.actionDim,
          .numHeads = modelCfg.headHeads,
      })
    {
        const uint32_t L = modelCfg.headBlocks;
        VAI_ASSERT(L == modelCfg.language.nBlocks);
        taskRows.reserve(L);
        actionRows.reserve(L);
        catAdapter.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
        {
            taskRows.emplace_back(vai::node::Slice::Config{ .axis = -2, .start = 0, .count = modelCfg.taskRows });
            actionRows.emplace_back(
                vai::node::Slice::Config{ .axis = -2, .start = 0, .count = modelCfg.actionQueries });
            catAdapter.emplace_back(vai::node::Concat::Config{ .axis = -2 });
        }

        // clang-format off
        input("inDino") -   "in0"/dino;
        input("inPrefix") - "prefixIds"/dino;
        input("inSiglip") - siglip;
        dino -   "in0"/catFeatures;
        siglip - "in1"/catFeatures;
        catFeatures - flatPatches - proj1 - proj2 - proj3 - "in1"/patchCopy;
        input("inTokenIds") - embedding -                    "in0"/patchCopy;
        patchCopy - decoder;
        input("inProprio") - proprioProjector;
        input("inChunk") - head - output("outActions");

        for (uint32_t i = 0; i < L; ++i)
        {
            // hidden_states[k]: k = 0 the embeddings, 1 .. 23 block k - 1, 24 the final norm
            const uint32_t k = faults.layerOffset ? i : i + 1;
            if (k == 0)
            {
                patchCopy - taskRows[i];
                patchCopy - actionRows[i];
            }
            else if (k == L)
            {
                decoder - taskRows[i];
                decoder - actionRows[i];
            }
            else
            {
                decoder.blocks[k - 1] - taskRows[i];
                decoder.blocks[k - 1] - actionRows[i];
            }
            const std::string n = std::to_string(i);
            taskRows[i] -         ("task" + n)/head;
            actionRows[i] -       "in0"/catAdapter[i];
            proprioProjector -    "in1"/catAdapter[i];
            catAdapter[i] -       ("adapter" + n)/head;
        }

        // For comparing with a reference
        dino - output("outDino");
        siglip - output("outSiglip");
        proj3 - output("outProjector");
        patchCopy - output("outEmbeds");
        decoder.blocks[0] - output("outHidden1");
        decoder.blocks[11] - output("outHidden12");
        decoder.blocks[22] - output("outHidden23");
        decoder - output("outHidden24");
        proprioProjector - output("outProprio");
        head/"x0" - output("outX0");
        head.blocks[0] - output("outBlock0");
        head.blocks[1] - output("outBlock1");
        head.blocks[11] - output("outBlock11");
        head.blocks[22] - output("outBlock22");
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);

        patchIndex = device().createBuffer({
            .size = modelCfg.numPatches() * sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        uint32_t* index = (uint32_t*)patchIndex.map();
        for (uint32_t r = 0; r < modelCfg.numPatches(); ++r)
            index[r] = 1 + r;   // after the first prompt token
        patchCopy.setIndex(patchIndex);

        // The chunk leaves FP32 under FP16, as do the norms' coefficients (the loader's).
        head.norm2.setODtype(vai::Dtype::Fp32, dtypeKey());
        head.fc2.setODtype(vai::Dtype::Fp32, dtypeKey());
    }

    static vai::TransformerConfig towerConfig(vai::TransformerConfig base, const NetFaults& faults)
    {
        if (faults.lastEncoderLayer)
            base.nBlocks += 1;
        return base;
    }

    // The sequence's token ids for a prompt of P tokens: [ids[0], patch rows (0),
    // ids[1 ..], the queries (vocabSize + q), stop]; the head's action rows start at
    // 512 + P - 1.
    std::vector<uint32_t> sequenceIds(const std::vector<int>& prompt) const
    {
        if (prompt.size() < 2)
            throw std::invalid_argument("vla_adapter: the prompt needs at least two tokens");
        std::vector<uint32_t> ids;
        ids.reserve(prompt.size() + modelCfg.numPatches() + modelCfg.actionQueries + 1);
        ids.push_back(uint32_t(prompt[0]));
        ids.insert(ids.end(), modelCfg.numPatches(), 0u);
        for (size_t t = 1; t < prompt.size(); ++t)
            ids.push_back(uint32_t(prompt[t]));
        for (uint32_t q = 0; q < modelCfg.actionQueries; ++q)
            ids.push_back(modelCfg.vocabSize + q);
        ids.push_back(modelCfg.stopId);
        return ids;
    }

    uint32_t firstActionRow() const { return modelCfg.numPatches() + promptLength - 1; }

    void setPromptLength(uint32_t P)
    {
        if (P == promptLength)
            return;
        sync();
        promptLength = P;
        for (auto& slice : actionRows)
            slice.config_.start = firstActionRow();
        invalidateCommandBuffer();
    }

    // Input: views [V, 6, S, S] (processing.h's viewPixels per view), prompt token ids
    // (processing.h's promptTokens), proprio [proprioDim] normalized.
    // Output: actions [chunk, actionDim] normalized, FP32.
    // debug: extra outputs by name (outDino, outSiglip, outProjector, outEmbeds,
    //        outHidden{1,12,23,24}, outProprio, outX0, outBlock{0,1,11,22}).
    void operator()(
        const std::vector<float>& views, const std::vector<int>& prompt, const std::vector<float>& proprio,
        vai::Tensor* actions, vai::TensorRefDict debug = {})
    {
        const uint32_t V = modelCfg.views, S = modelCfg.imageSize;
        const size_t plane = size_t(S) * S;
        if (views.size() != V * 6 * plane)
            throw std::invalid_argument("vla_adapter: views must be [views, 6, 224, 224]");
        if (proprio.size() != modelCfg.proprioDim)
            throw std::invalid_argument("vla_adapter: proprio must have proprioDim values");
        setPromptLength(uint32_t(prompt.size()));

        // Prismatic's channel split: the first three for DINOv2, the last three for SigLIP.
        std::vector<float> dinoPixels(V * 3 * plane), siglipPixels(V * 3 * plane);
        for (uint32_t v = 0; v < V; ++v)
        {
            std::copy_n(views.data() + (v * 6) * plane, 3 * plane, dinoPixels.data() + v * 3 * plane);
            std::copy_n(views.data() + (v * 6 + 3) * plane, 3 * plane, siglipPixels.data() + v * 3 * plane);
        }
        std::vector<uint32_t> prefix(V * modelCfg.dinoPrefix);
        for (size_t j = 0; j < prefix.size(); ++j)
            prefix[j] = uint32_t(j % modelCfg.dinoPrefix);
        const std::vector<uint32_t> ids = sequenceIds(prompt);
        const std::vector<float> zeros(size_t(modelCfg.chunk) * modelCfg.actionDim * modelCfg.language.embedDim, 0.0f);

        vai::TensorRefDict outputs = std::move(debug);
        outputs.emplace("outActions", actions);
        // clang-format off
        NeuralNet::operator()({
            { "inDino", vai::Tensor({ V, 3, S, S }).setFloats(dinoPixels) },
            { "inPrefix", vai::Tensor({ V, modelCfg.dinoPrefix }).setData(prefix.data()) },
            { "inSiglip", vai::Tensor({ V, 3, S, S }).setFloats(siglipPixels) },
            { "inTokenIds", vai::Tensor({ uint32_t(ids.size()) }).setData(ids.data()) },
            { "inProprio", vai::Tensor({ 1, modelCfg.proprioDim }).setFloats(proprio) },
            { "inChunk", vai::Tensor({ modelCfg.chunk, modelCfg.actionDim * modelCfg.language.embedDim }).setFloats(zeros) },
        }, std::move(outputs), false);
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// HeadBlockNet - one HeadBlock alone, for the random-weight comparison with the
// official MLPResNetBlock_Pro (openhelix-reference.py --block-test)
// Inputs: inX [T, dim], inHa [64, dim], inP [1, dim], inHt [512, dim]; output outX.
/////////////////////////////////////////////////////////////////////////////////////////
struct HeadBlockNet : public vai::NeuralNet
{
    vai::node::Concat catAdapter;
    group::HeadBlock block;

    HeadBlockNet(const vai::NeuralNetConfig& netCfg)
    : NeuralNet(netCfg)
    , catAdapter({ .axis = -2 })
    , block({})
    {
        // clang-format off
        input("inHa") - "in0"/catAdapter;
        input("inP") -  "in1"/catAdapter;
        catAdapter - "adapter"/block;
        input("inHt") - "task"/block;
        input("inX") - block - output("outX");
        // clang-format on
    }
};


}   // namespace model::experimental::vla_adapter

#endif   // EXPERIMENTAL_VLA_ADAPTER_NET_H
