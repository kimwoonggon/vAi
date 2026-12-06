/*=============================================================================
  Written by   (contributor)
  Groups       Evo-1's image path: InternViT-300M (InternVL3-1B), the pixel shuffle
               and mlp1, one view per row block
=============================================================================*/

#ifndef EXPERIMENTAL_EVO1_GROUPS_VISION_ENCODER_H
#define EXPERIMENTAL_EVO1_GROUPS_VISION_ENCODER_H

#include "vai/groups/feed-forward.h"
#include "vai/groups/patch-embedding.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <vector>

namespace model::experimental::evo1::group {

using VisionBlock = vai::group::TransformerBlock<vai::TransformerType::Classic, vai::QkvLayout::Fused>;


/////////////////////////////////////////////////////////////////////////////////////////
// VisionEncoder - InternVL3's image path: InternViT-300M, the 0.5 pixel shuffle and
// the mlp1 projector
// Input: in0     [V, 3, S, S]   the views, ImageNet-normalized (S = 448)
//        classId [V, 1]         zeros: the class token's row
// Output: out0 [V * N, outDim]  N = (S / patchSize / 2)^2 image tokens per view (256)
//         vit  [V, 1 + 4N, D]   InternViT's last hidden state, class token first
//
// InternViT: a conv patch embedding (14 x 14, stride 14), a class token, learned
// positions, 24 pre-LayerNorm blocks whose two branches a LayerScale multiplies (ls1,
// ls2; the loader folds them into attn.proj and mlp.fc2), and no closing norm.
//
// The pixel shuffle regroups each 2 x 2 tile of patches into one token, the tile's four
// rows side by side in raster order. The patches enter the ViT in that order already
// (PatchEmbedding's tileSize 2, the position rows permuted to match by the loader):
// attention does not care in what order its rows sit, every other op is per row, so
// the ViT's patch rows leave as [N, 4, D] - the shuffle is a reshape.
// mlp1: LayerNorm(4D) -> Linear(4D, outDim) -> GELU -> Linear(outDim, outDim).
//
// The conv's bias and the patch positions are one [4N, D] bias of the projection; the
// class token plus its position row is a one-row table.
/////////////////////////////////////////////////////////////////////////////////////////
struct VisionEncoder : public vai::NodeGroup
{
    vai::group::PatchEmbedding patchEmbed;   // [V, 3, S, S] -> [V, 4N, D], tile order
    vai::node::TokenEmbedding classToken;    // [V, 1]       -> [V, 1, D]
    vai::node::Concat catTokens;             //              -> [V, 1 + 4N, D]
    std::vector<VisionBlock> blocks;
    vai::node::Slice patchRows;   //              -> [V, 4N, D]
    vai::node::Reshape shuffle;   //              -> [V * N, 4D]
    vai::node::LayerNorm projNorm;
    vai::group::FeedForward projector;   //              -> [V * N, outDim]

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t patchSize;
        uint32_t imageSize;
        uint32_t outDim;
    };

    static constexpr uint32_t patchesPerSide(const Config& c) { return c.imageSize / c.patchSize; }

    VisionEncoder(Config config)
    : patchEmbed({ .patchSize = config.patchSize, .embedDim = config.base.embedDim, .tileSize = 2 })
    , classToken({ .vocabSize = 1, .embedDim = config.base.embedDim })
    , catTokens({ .axis = -2 })
    , patchRows({ .axis = -2, .start = 1, .count = patchesPerSide(config) * patchesPerSide(config) })
    , shuffle({ -1, 4 * int64_t(config.base.embedDim) }, 3)
    , projNorm({ .eps = 1e-5f })
    , projector({
          .inDim = 4 * config.base.embedDim,
          .hiddenDim = config.outDim,
          .outDim = config.outDim,
          .actType = vai::ActType::Gelu,
      })
    {
        blocks.reserve(config.base.nBlocks);
        for (uint32_t i = 0; i < config.base.nBlocks; ++i)
            blocks.emplace_back(VisionBlock::Config{ .base = config.base });

        // clang-format off
        classToken - "in0"/catTokens;
        patchEmbed - "in1"/catTokens;
        catTokens - blocks[0];
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - patchRows - shuffle - projNorm - projector;
        // clang-format on

        defineSlot("in0", patchEmbed.slot("in0"));
        defineSlot("classId", classToken.slot("in0"));
        defineSlot("vit", blocks.back().slot("out0"));
        defineSlot("out0", projector.slot("out0"));
    }
};


}   // namespace model::experimental::evo1::group

#endif   // EXPERIMENTAL_EVO1_GROUPS_VISION_ENCODER_H
