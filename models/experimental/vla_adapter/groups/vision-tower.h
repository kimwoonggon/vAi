#ifndef EXPERIMENTAL_VLA_ADAPTER_GROUPS_VISION_TOWER_H
#define EXPERIMENTAL_VLA_ADAPTER_GROUPS_VISION_TOWER_H

#include "vai/groups/patch-embedding.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <optional>
#include <vector>

namespace model::experimental::vla_adapter::group {

using VisionBlock = vai::group::TransformerBlock<vai::TransformerType::Classic, vai::QkvLayout::Fused>;


/////////////////////////////////////////////////////////////////////////////////////////
// VisionTower - one of Prismatic's TIMM featurizers, cut where the policy reads it
// Input: in0       [V, 3, S, S]   the views, normalized for this tower
//        prefixIds [V, prefixTokens]  0 .. prefixTokens - 1 (only with prefix tokens)
// Output: out0 [V, N, D], N = (S / patchSize)^2 patch rows (prefix rows dropped)
//
// Prismatic replaces the featurizer's forward by get_intermediate_layers(n = {L - 2}):
// the output of the second to last block, no closing norm, the prefix rows dropped.
// Only the blocks up to that one run here (Config::base.nBlocks of them).
//
//   DINOv2 ViT-L/14 reg4: a conv patch embedding, positions added to the patch rows
//     only (no_embed_class), then [class, 4 registers, patches]; 24 pre-LayerNorm
//     blocks, LayerScale on both branches (folded into attn.proj and mlp.fc2 by the
//     loader), exact GELU. Block 22 is read.
//   SigLIP So400m/14: patch embedding plus positions, no prefix; 27 blocks with exact
//     GELU (timm 0.9.10 builds it without SigLIP's tanh GELU). Block 25 is read.
//
// The conv's bias and the positions are one [N, D] bias of the patch projection; the
// prefix rows are a table (TokenEmbedding).
/////////////////////////////////////////////////////////////////////////////////////////
struct VisionTower : public vai::NodeGroup
{
    vai::group::PatchEmbedding patchEmbed;             // [V, 3, S, S] -> [V, N, D]
    std::optional<vai::node::TokenEmbedding> prefix;   // [V, P]       -> [V, P, D]
    std::optional<vai::node::Concat> catTokens;        //              -> [V, P + N, D]
    std::vector<VisionBlock> blocks;
    std::optional<vai::node::Slice> patchRows;   //              -> [V, N, D]

    struct Config
    {
        vai::TransformerConfig base;   // nBlocks: the blocks that run, the read one the last
        uint32_t patchSize;
        uint32_t imageSize;
        uint32_t prefixTokens = 0;
    };

    VisionTower(Config config)
    : patchEmbed({ .patchSize = config.patchSize, .embedDim = config.base.embedDim })
    {
        const uint32_t side = config.imageSize / config.patchSize;
        if (config.prefixTokens > 0)
        {
            prefix.emplace(vai::node::TokenEmbedding::Config{
                .vocabSize = config.prefixTokens, .embedDim = config.base.embedDim });
            catTokens.emplace(vai::node::Concat::Config{ .axis = -2 });
            patchRows.emplace(
                vai::node::Slice::Config{ .axis = -2, .start = config.prefixTokens, .count = side * side });
        }
        blocks.reserve(config.base.nBlocks);
        for (uint32_t i = 0; i < config.base.nBlocks; ++i)
            blocks.emplace_back(VisionBlock::Config{ .base = config.base });

        // clang-format off
        if (prefix)
        {
            *prefix -    "in0"/(*catTokens);
            patchEmbed - "in1"/(*catTokens);
            *catTokens - blocks[0];
        }
        else
            patchEmbed - blocks[0];
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        if (patchRows)
            blocks.back() - *patchRows;
        // clang-format on

        defineSlot("in0", patchEmbed.slot("in0"));
        if (prefix)
        {
            defineSlot("prefixIds", prefix->slot("in0"));
            defineSlot("out0", patchRows->slot("out0"));
        }
        else
            defineSlot("out0", blocks.back().slot("out0"));
    }
};


}   // namespace model::experimental::vla_adapter::group

#endif   // EXPERIMENTAL_VLA_ADAPTER_GROUPS_VISION_TOWER_H
