#ifndef EXPERIMENTAL_SAM3_GROUPS_DETR_H
#define EXPERIMENTAL_SAM3_GROUPS_DETR_H

#include "vai/groups/feed-forward.h"
#include "vai/groups/multi-head-attention.h"
#include "vai/nodes/add.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include <cstdint>
#include <string>
#include <vector>


namespace model::experimental::sam3::group {

using Mha = vai::group::MultiHeadAttention<vai::QkvLayout::Separate>;

inline Mha::Config crossMha(uint32_t D, uint32_t heads)
{
    return { .embedDim = D, .headDim = D / heads, .crossAttention = true, .acceptResidual = true };
}


/////////////////////////////////////////////////////////////////////////////////////////
// Mlp - Sam3DecoderMLP / Sam3MaskEmbedder: Linear layers with ReLU between them
// Input: in0 [..., dims[0]]  Output: out0 [..., dims.back()]
/////////////////////////////////////////////////////////////////////////////////////////
struct Mlp : public vai::NodeGroup
{
    std::vector<vai::node::Linear> layers;

    Mlp(const std::vector<uint32_t>& dims)
    {
        const size_t n = dims.size() - 1;
        layers.reserve(n);
        for (size_t i = 0; i < n; ++i)
            layers.emplace_back(vai::node::Linear::Config{
                .inDim = dims[i],
                .outDim = dims[i + 1],
                .actType = i + 1 < n ? vai::ActType::Relu : vai::ActType::None,
            });
        for (size_t i = 1; i < n; ++i)
            layers[i - 1] - layers[i];
        defineSlot("in0", layers.front().slot("in0"));
        defineSlot("out0", layers.back().slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// EncoderLayer - Sam3DetrEncoderLayer (pre-norm)
// Inputs: in0 x [T, D], pos [T, D], text [n, D]
// Output: out0 [T, D]
//
//   h = ln1(x); x += self_attn(q = k = h + pos, v = h)
//   x += cross_attn(ln2(x), text, text)
//   x += mlp(ln3(x))                              (every add folded into a projection)
/////////////////////////////////////////////////////////////////////////////////////////
struct EncoderLayer : public vai::NodeGroup
{
    vai::node::Identity x, pos, text;
    vai::node::LayerNorm ln1, ln2, ln3;
    vai::node::Add addPos;
    Mha selfAttn, crossAttn;
    vai::group::FeedForward ffn;

    EncoderLayer(uint32_t D, uint32_t heads, uint32_t hidden)
    : ln1({}), ln2({}), ln3({})
    , selfAttn(crossMha(D, heads))
    , crossAttn(crossMha(D, heads))
    , ffn({ .inDim = D, .hiddenDim = hidden, .outDim = D, .actType = vai::ActType::Relu, .acceptResidual = true })
    {
        // clang-format off
        x - ln1 - "in0"/addPos;
        pos -     "in1"/addPos;
        addPos - "Q"/selfAttn;
        addPos - "K"/selfAttn;
        ln1 -    "V"/selfAttn;
        x -      "residual"/selfAttn;
        selfAttn - ln2 - "Q"/crossAttn;
        text -           "K"/crossAttn;
        text -           "V"/crossAttn;
        selfAttn -       "residual"/crossAttn;
        crossAttn - ln3 - ffn;
        crossAttn - "residual"/ffn;
        // clang-format on
        defineSlot("in0", x.slot("in0"));
        defineSlot("pos", pos.slot("in0"));
        defineSlot("text", text.slot("in0"));
        defineSlot("out0", ffn.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// RpbCrossAttention - the decoder's vision cross-attention with its BoxRPB bias, on
// vAi's Attention without an additive-bias input
// Inputs: query [Tq, D] (h + query_pos), memPos [T, D] (memory + pos), memory [T, D],
//         bias [H, Tq, 2S] (per head: the row MLP's S values, then the column MLP's,
//         already x sqrt(Dh + 2S)), onehot [H, T, 2S] (key k: 1 at its row r and at
//         S + its column c), residual [Tq, D]
// Output: out0 [Tq, D] = o_proj(attn) + residual
//
// softmax(q.k / sqrt(Dh) + rpb_y[q, r(k)] + rpb_x[q, c(k)]) is exactly an attention of
// head width Dh' = Dh + 2S over q' = [q sqrt(Dh'/Dh), bias] and k' = [k, onehot]:
// q'.k' / sqrt(Dh') = q.k / sqrt(Dh) + bias.onehot / sqrt(Dh'). V rides the same width
// (its extra lanes, the one-hot again, come out as columns the slice drops). The loader
// scales q_proj by sqrt(Dh'/Dh) and the RPB MLPs' last layers by sqrt(Dh').
/////////////////////////////////////////////////////////////////////////////////////////
struct RpbCrossAttention : public vai::NodeGroup
{
    vai::node::Identity onehot;
    vai::node::Linear projQ, projK, projV;
    vai::node::Reshape splitQ, splitK, splitV;
    vai::node::Permute perQ, perK, perV;
    vai::node::Concat catQ, catK, catV;   // [H, *, Dh + 2S]
    vai::node::Attention attn;            // [Tq, H, Dh + 2S]
    vai::node::Slice keep;                // [Tq, H, Dh]
    vai::node::Reshape mergeOut;          // [Tq, D]
    vai::node::Linear projOut;

    RpbCrossAttention(uint32_t D, uint32_t heads, uint32_t S)
    : projQ({ .inDim = D, .outDim = D })
    , projK({ .inDim = D, .outDim = D })
    , projV({ .inDim = D, .outDim = D })
    , splitQ({ heads, D / heads }, 1)
    , splitK({ heads, D / heads }, 1)
    , splitV({ heads, D / heads }, 1)
    , perQ({ 1, 0, 2 })
    , perK({ 1, 0, 2 })
    , perV({ 1, 0, 2 })
    , catQ({ .axis = -1 })
    , catK({ .axis = -1 })
    , catV({ .axis = -1 })
    , attn({ .headDim = D / heads + 2 * S, .numQHeads = heads })
    , keep({ .axis = -1, .start = 0, .count = D / heads })
    , mergeOut({ D }, 2)
    , projOut({ .inDim = D, .outDim = D, .acceptResidual = true })
    {
        // clang-format off
        projQ - splitQ - perQ - "in0"/catQ - "Q"/attn;
        projK - splitK - perK - "in0"/catK - "K"/attn;
        projV - splitV - perV - "in0"/catV - "V"/attn - keep - mergeOut - projOut;
        onehot - "in1"/catK;
        onehot - "in1"/catV;
        // clang-format on
        defineSlot("query", projQ.slot("in0"));
        defineSlot("memPos", projK.slot("in0"));
        defineSlot("memory", projV.slot("in0"));
        defineSlot("bias", catQ.slot("in1"));
        defineSlot("onehot", onehot.slot("in0"));
        defineSlot("residual", projOut.slot("residual"));
        defineSlot("out0", projOut.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// RpbBias - one layer's BoxRPB bias for RpbCrossAttention
// Inputs: dy, dx [Q * S, 2] the log-scaled deltas of the boxes' edges (host), zeros
//         [H, 1, 2S] (the presence token's row: no bias)
// Output: out0 [H, Q + 1, 2S]
//
// box_rpb_embed_y / _x (2 -> D ReLU -> H) per (query, grid line), then per head the S
// row values and the S column values side by side.
/////////////////////////////////////////////////////////////////////////////////////////
struct RpbBias : public vai::NodeGroup
{
    Mlp mlpY, mlpX;
    vai::node::Reshape splitY, splitX;   // [Q, S, H]
    vai::node::Permute perY, perX;       // [H, Q, S]
    vai::node::Concat catYX;             // [H, Q, 2S]
    vai::node::Concat catPresence;       // [H, Q + 1, 2S]

    RpbBias(uint32_t D, uint32_t heads, uint32_t Q, uint32_t S)
    : mlpY({ 2, D, heads })
    , mlpX({ 2, D, heads })
    , splitY({ Q, S, heads }, 0)
    , splitX({ Q, S, heads }, 0)
    , perY({ 2, 0, 1 })
    , perX({ 2, 0, 1 })
    , catYX({ .axis = -1 })
    , catPresence({ .axis = -2 })
    {
        // clang-format off
        mlpY - splitY - perY - "in0"/catYX;
        mlpX - splitX - perX - "in1"/catYX - "in1"/catPresence;
        // clang-format on
        defineSlot("dy", mlpY.slot("in0"));
        defineSlot("dx", mlpX.slot("in0"));
        defineSlot("zeros", catPresence.slot("in0"));
        defineSlot("out0", catPresence.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// DecoderLayer - Sam3DetrDecoderLayer (post-norm), presence token at row 0
// Inputs: in0 h [Q + 1, D], qpos [Q + 1, D] (row 0 zeros), text [n, D], memory [T, D],
//         memPos [T, D], bias [H, Q + 1, 2S], onehot [H, T, 2S]
// Output: out0 [Q + 1, D]
//
//   h = ln(h + self_attn(q = k = h + qpos, v = h))
//   h = ln(h + text_cross_attn(h + qpos, text, text))
//   h = ln(h + vision_cross_attn(h + qpos, memory + pos, memory) with the RPB bias)
//   h = ln(h + mlp(h))
/////////////////////////////////////////////////////////////////////////////////////////
struct DecoderLayer : public vai::NodeGroup
{
    vai::node::Identity h, qpos, text;
    vai::node::Add q1, q2, q3;
    Mha selfAttn, textAttn;
    RpbCrossAttention visionAttn;
    vai::node::LayerNorm ln1, ln2, ln3, ln4;
    vai::group::FeedForward ffn;

    DecoderLayer(uint32_t D, uint32_t heads, uint32_t hidden, uint32_t S)
    : selfAttn(crossMha(D, heads))
    , textAttn(crossMha(D, heads))
    , visionAttn(D, heads, S)
    , ln1({}), ln2({}), ln3({}), ln4({})
    , ffn({ .inDim = D, .hiddenDim = hidden, .outDim = D, .actType = vai::ActType::Relu, .acceptResidual = true })
    {
        // clang-format off
        h - "in0"/q1;  qpos - "in1"/q1;
        q1 - "Q"/selfAttn;
        q1 - "K"/selfAttn;
        h -  "V"/selfAttn;
        h -  "residual"/selfAttn;
        selfAttn - ln1;

        ln1 - "in0"/q2;  qpos - "in1"/q2;
        q2 -   "Q"/textAttn;
        text - "K"/textAttn;
        text - "V"/textAttn;
        ln1 -  "residual"/textAttn;
        textAttn - ln2;

        ln2 - "in0"/q3;  qpos - "in1"/q3;
        q3 -  "query"/visionAttn;
        ln2 - "residual"/visionAttn;
        visionAttn - ln3;

        ln3 - ffn - ln4;
        ln3 - "residual"/ffn;
        // clang-format on
        defineSlot("in0", h.slot("in0"));
        defineSlot("qpos", qpos.slot("in0"));
        defineSlot("text", text.slot("in0"));
        defineSlot("memory", visionAttn.slot("memory"));
        defineSlot("memPos", visionAttn.slot("memPos"));
        defineSlot("bias", visionAttn.slot("bias"));
        defineSlot("onehot", visionAttn.slot("onehot"));
        defineSlot("out0", ln4.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// GeometryLayer - Sam3GeometryEncoderLayer (pre-norm): the exemplar prompt against the image
// Inputs: in0 x [N, D] (the boxes' tokens, then CLS), image [T, D] (the 72 level, channels
//         last, not normed), imagePos [T, D] (image + its sine encoding)
// Output: out0 [N, D]
//
//   h = ln1(x); x += self_attn(h, h, h)              (no positional term)
//   x += cross_attn(ln2(x), image + pos, image)
//   x += mlp(ln3(x))                                 (ReLU; every add folded in)
/////////////////////////////////////////////////////////////////////////////////////////
struct GeometryLayer : public vai::NodeGroup
{
    vai::node::Identity x, image, imagePos;
    vai::node::LayerNorm ln1, ln2, ln3;
    Mha selfAttn, crossAttn;
    vai::group::FeedForward ffn;

    GeometryLayer(uint32_t D, uint32_t heads, uint32_t hidden)
    : ln1({}), ln2({}), ln3({})
    , selfAttn(crossMha(D, heads))
    , crossAttn(crossMha(D, heads))
    , ffn({ .inDim = D, .hiddenDim = hidden, .outDim = D, .actType = vai::ActType::Relu, .acceptResidual = true })
    {
        // clang-format off
        x - ln1 - "Q"/selfAttn;
        ln1 -     "K"/selfAttn;
        ln1 -     "V"/selfAttn;
        x -       "residual"/selfAttn;
        selfAttn - ln2 - "Q"/crossAttn;
        imagePos -       "K"/crossAttn;
        image -          "V"/crossAttn;
        selfAttn -       "residual"/crossAttn;
        crossAttn - ln3 - ffn;
        crossAttn - "residual"/ffn;
        // clang-format on
        defineSlot("in0", x.slot("in0"));
        defineSlot("image", image.slot("in0"));
        defineSlot("imagePos", imagePos.slot("in0"));
        defineSlot("out0", ffn.slot("out0"));
    }
};

}   // namespace model::experimental::sam3::group

#endif   // EXPERIMENTAL_SAM3_GROUPS_DETR_H
