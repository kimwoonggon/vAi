#ifndef EXPERIMENTAL_SAM3_GROUPS_VISION_H
#define EXPERIMENTAL_SAM3_GROUPS_VISION_H

#include "vai/groups/patch-embedding.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include <cstdint>
#include <vector>


namespace model::experimental::sam3::group {

using VitBlock = vai::group::TransformerBlock<vai::TransformerType::Classic>;


/////////////////////////////////////////////////////////////////////////////////////////
// VisionBackbone - SAM 3's Perception Encoder ViT (Sam3ViTModel)
// Input : in0 [3, S, S] pixels
// Output: out0 [G * G, D] tokens in raster order, G = S / patch
//
// The tokens run in window order from the patch embedding on: tiles of W x W patches
// (W = the attention window, 24), raster within a tile and tiles in raster order. A
// window block then sees its G / W x G / W windows as the leading axis of [n, W*W, D]
// (window_partition without a copy, G is a multiple of W so there is no padding), and a
// global block sees one sequence [G*G, D] whose RoPE reads its rows and columns through
// RopeConfig::tileSize. Only the output goes back to raster order.
//
// The patch projection (a 14 x 14 / 14 conv, no bias) carries the absolute position table
// tiled 3 x 3 as its [G*G, D] bias, in window order. Then ln_pre and the 32 pre-norm
// blocks (no final norm). RoPE is the axial 2D one; the loader permutes the q / k rows
// so vAi's half-split Grid2D rotation reproduces HF's interleaved pairs (see the loader).
/////////////////////////////////////////////////////////////////////////////////////////
struct VisionBackbone : public vai::NodeGroup
{
    struct Config
    {
        uint32_t imageSize;
        uint32_t patchSize;
        uint32_t window;                       // attention window in patches (24)
        std::vector<uint32_t> globalBlocks;    // global-attention block indexes
        vai::TransformerConfig trf;            // the blocks (ropeCfg: the window blocks')
    };

    uint32_t G, W, nWin;
    vai::group::PatchEmbedding patchEmbed;   // [G*G, D], window order
    vai::node::LayerNorm lnPre;
    std::vector<vai::node::Reshape> shapes;   // ahead of each block: [n, W*W, D] or [G*G, D]
    std::vector<VitBlock> blocks;
    std::vector<bool> isGlobal;
    vai::node::Reshape splitTiles;   // [G/W, G/W, W, W, D]
    vai::node::Permute rasterize;    // [G/W, W, G/W, W, D]
    vai::node::Reshape merge;        // [G*G, D]

    static vai::TransformerConfig blockConfig(const Config& c, bool global)
    {
        vai::TransformerConfig t = c.trf;
        t.nBlocks = 1;
        t.ropeCfg->posType = vai::RopePosType::Grid2D;
        t.ropeCfg->tileSize = global ? c.window : 1;
        return t;
    }

    VisionBackbone(const Config& c)
    : G(c.imageSize / c.patchSize)
    , W(c.window)
    , nWin((G / c.window) * (G / c.window))
    , patchEmbed({ .patchSize = c.patchSize, .embedDim = c.trf.embedDim, .tileSize = c.window })
    , lnPre({ .eps = c.trf.normEps })
    , splitTiles({ G / W, G / W, W, W, c.trf.embedDim }, 0)
    , rasterize({ 0, 2, 1, 3, 4 })
    , merge({ G * G, c.trf.embedDim }, 0)
    {
        VAI_ASSERT(G % W == 0);
        const uint32_t L = c.trf.nBlocks, D = c.trf.embedDim;
        shapes.reserve(L);
        blocks.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
        {
            const bool global = std::find(c.globalBlocks.begin(), c.globalBlocks.end(), i) != c.globalBlocks.end();
            isGlobal.push_back(global);
            if (global)
                shapes.emplace_back(std::vector<int64_t>{ int64_t(G * G), int64_t(D) }, 0);
            else
                shapes.emplace_back(std::vector<int64_t>{ int64_t(nWin), int64_t(W * W), int64_t(D) }, 0);
            blocks.emplace_back(VitBlock::Config{ .base = blockConfig(c, global) });
            blocks.back().mhAttn.setGridWidth(global ? G : W);
        }

        // clang-format off
        patchEmbed - lnPre - shapes[0] - blocks[0];
        for (uint32_t i = 1; i < L; ++i)
            blocks[i - 1] - shapes[i] - blocks[i];
        blocks.back() - splitTiles - rasterize - merge;
        // clang-format on

        defineSlot("in0", patchEmbed.slot("in0"));
        defineSlot("out0", merge.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// UpConv - ConvTranspose2d(k 2, s 2) on channels-last pixels, exactly
// Input : in0 [H * W, Cin]
// Output: out0 [2H * 2W, Cout]
//
// The kernel never overlaps, so each input pixel writes its own 2 x 2 block: one Linear
// to [H*W, (kh, kw, Cout)] (the loader lays W[ci, co, kh, kw] out so, the bias repeated
// four times), then depth-to-space as a permute.
/////////////////////////////////////////////////////////////////////////////////////////
struct UpConv : public vai::NodeGroup
{
    vai::node::Linear proj;
    vai::node::Reshape split;   // [H, W, 2, 2, Cout]
    vai::node::Permute d2s;     // [H, 2, W, 2, Cout]
    vai::node::Reshape merge;   // [4HW, Cout]

    UpConv(uint32_t H, uint32_t W, uint32_t cin, uint32_t cout, vai::ActType act = vai::ActType::None)
    : proj({ .inDim = cin, .outDim = 4 * cout, .actType = act })
    , split({ H, W, 2, 2, cout }, 0)
    , d2s({ 0, 2, 1, 3, 4 })
    , merge({ 4 * H * W, cout }, 0)
    {
        // clang-format off
        proj - split - d2s - merge;
        // clang-format on
        defineSlot("in0", proj.slot("in0"));
        defineSlot("out0", merge.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// FpnLevel - one Sam3FPNLayer (scale 4, 2 or 1) on the raster ViT tokens
// Input : in0 [G * G, D]
// Output: out0 [F, g, g] (CHW, g = G * scale), hwc [g * g, F] the same map channels last
//
// scale 4: ConvT D -> D/2, GELU, ConvT -> D/4; scale 2: ConvT D -> D/2; scale 1: none.
// Then proj1 (1 x 1, a Linear on channels last) and proj2 (3 x 3, pad 1) on CHW.
/////////////////////////////////////////////////////////////////////////////////////////
struct FpnLevel : public vai::NodeGroup
{
    std::vector<UpConv> ups;
    vai::node::Linear proj1;
    vai::node::Reshape toMap;   // [g, g, F]
    vai::node::Permute toChw;   // [F, g, g]
    vai::node::Convolution proj2;
    std::optional<vai::node::Permute> toHwc;   // [g, g, F]
    std::optional<vai::node::Reshape> flat;    // [g * g, F]

    static uint32_t inner(uint32_t D, uint32_t scale) { return scale == 4 ? D / 4 : scale == 2 ? D / 2 : D; }

    FpnLevel(uint32_t G, uint32_t D, uint32_t F, uint32_t scale, bool withHwc)
    : proj1({ .inDim = inner(D, scale), .outDim = F })
    , toMap({ G * scale, G * scale, F }, 0)
    , toChw({ 2, 0, 1 })
    , proj2({ .inChannels = F, .outChannels = F, .kernelSize = 3, .stride = 1 })
    {
        ups.reserve(2);
        if (scale >= 2)
            ups.emplace_back(G, G, D, D / 2, scale == 4 ? vai::ActType::Gelu : vai::ActType::None);
        if (scale == 4)
            ups.emplace_back(2 * G, 2 * G, D / 2, D / 4);
        if (withHwc)
        {
            toHwc.emplace(std::vector<uint32_t>{ 1, 2, 0 }, vai::node::Permute::Config{});
            flat.emplace(std::vector<int64_t>{ int64_t(G * scale * G * scale), int64_t(F) }, 0);
        }

        // clang-format off
        if (ups.empty())
            defineSlot("in0", proj1.slot("in0"));
        else
        {
            defineSlot("in0", ups[0].slot("in0"));
            for (size_t i = 1; i < ups.size(); ++i)
                ups[i - 1] - ups[i];
            ups.back() - proj1;
        }
        proj1 - toMap - toChw - proj2 - toHwc - flat;
        // clang-format on
        defineSlot("out0", proj2.slot("out0"));
        if (flat)
            defineSlot("hwc", flat->slot("out0"));
    }
};

}   // namespace model::experimental::sam3::group

#endif   // EXPERIMENTAL_SAM3_GROUPS_VISION_H
