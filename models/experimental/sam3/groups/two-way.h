#ifndef EXPERIMENTAL_SAM3_GROUPS_TWO_WAY_H
#define EXPERIMENTAL_SAM3_GROUPS_TWO_WAY_H

#include "detr.h"
#include "vision.h"
#include "vai/groups/feed-forward.h"
#include "vai/nodes/activation.h"
#include "vai/nodes/add.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include <cstdint>
#include <optional>


namespace model::experimental::sam3::group {

// Sam3TrackerAttention: q / k / v projected to D / downsample, heads over that width.
inline Mha::Config trackerMha(uint32_t D, uint32_t heads, uint32_t downsample, bool residual)
{
    return {
        .embedDim = D,
        .headDim = D / downsample / heads,
        .numQHeads = heads,
        .crossAttention = true,
        .acceptResidual = residual,
    };
}


/////////////////////////////////////////////////////////////////////////////////////////
// TwoWayBlock - Sam3TrackerTwoWayAttentionBlock (post-norm)
// Inputs: in0 queries [N, D], keys [T, D], qpe [N, D] (the prompt tokens themselves),
//         kpe [T, D] (the image-wide positional encoding)
// Outputs: out0 queries [N, D], keysOut [T, D]
//
//   q = ln1(self_attn(q, q, q))                     first block (skip_first_layer_pe)
//   q = ln1(q + self_attn(q + qpe, q + qpe, q))     otherwise
//   q = ln2(q + attn_t2i(q + qpe, k + kpe, k))
//   q = ln3(q + mlp(q))                             (ReLU)
//   k = ln4(k + attn_i2t(k + kpe, q + qpe, q))
// The cross-attentions run at D / 2 (attention_downsample_rate 2).
/////////////////////////////////////////////////////////////////////////////////////////
struct TwoWayBlock : public vai::NodeGroup
{
    vai::node::Identity q, k, qpe, kpe;
    std::optional<vai::node::Add> qPe0;   // q + qpe ahead of the self-attention (not in the first block)
    vai::node::Add qPe1, kPe, qPe2;
    Mha selfAttn, t2i, i2t;
    vai::node::LayerNorm ln1, ln2, ln3, ln4;
    vai::group::FeedForward mlp;

    TwoWayBlock(uint32_t D, uint32_t heads, uint32_t hidden, bool first)
    : selfAttn(trackerMha(D, heads, 1, !first))
    , t2i(trackerMha(D, heads, 2, true))
    , i2t(trackerMha(D, heads, 2, true))
    , ln1({}), ln2({}), ln3({}), ln4({})
    , mlp({ .inDim = D, .hiddenDim = hidden, .outDim = D, .actType = vai::ActType::Relu, .acceptResidual = true })
    {
        // clang-format off
        if (first)
        {
            q - "Q"/selfAttn;
            q - "K"/selfAttn;
            q - "V"/selfAttn;
        }
        else
        {
            qPe0.emplace();
            q - "in0"/(*qPe0);  qpe - "in1"/(*qPe0);
            *qPe0 - "Q"/selfAttn;
            *qPe0 - "K"/selfAttn;
            q -     "V"/selfAttn;
            q -     "residual"/selfAttn;
        }
        selfAttn - ln1;

        ln1 - "in0"/qPe1;  qpe - "in1"/qPe1;
        k -   "in0"/kPe;   kpe - "in1"/kPe;
        qPe1 - "Q"/t2i;
        kPe -  "K"/t2i;
        k -    "V"/t2i;
        ln1 -  "residual"/t2i;
        t2i - ln2 - mlp - ln3;
        ln2 - "residual"/mlp;

        ln3 - "in0"/qPe2;  qpe - "in1"/qPe2;
        kPe -  "Q"/i2t;
        qPe2 - "K"/i2t;
        ln3 -  "V"/i2t;
        k -    "residual"/i2t;
        i2t - ln4;
        // clang-format on
        defineSlot("in0", q.slot("in0"));
        defineSlot("keys", k.slot("in0"));
        defineSlot("qpe", qpe.slot("in0"));
        defineSlot("kpe", kpe.slot("in0"));
        defineSlot("out0", ln3.slot("out0"));
        defineSlot("keysOut", ln4.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Upscale - the mask decoder's output upscaling, channels last
// Inputs: in0 keys [G * G, D], s1 [(2G)^2, D/4], s0 [(4G)^2, D/8] (conv_s1 / conv_s0 of
//         the tracker neck's 144 and 288 levels)
// Output: out0 [(4G)^2, D/8]
//
//   gelu(convT2(gelu(ln(convT1(keys) + s1))) + s0)     (ln: channels_first, eps 1e-6)
/////////////////////////////////////////////////////////////////////////////////////////
struct Upscale : public vai::NodeGroup
{
    UpConv up1, up2;
    vai::node::Add add1, add2;
    vai::node::LayerNorm norm;
    vai::node::Activation act1, act2;

    Upscale(uint32_t G, uint32_t D)
    : up1(G, G, D, D / 4)
    , up2(2 * G, 2 * G, D / 4, D / 8)
    , norm({ .eps = 1e-6f })
    , act1({ .actType = vai::ActType::Gelu })
    , act2({ .actType = vai::ActType::Gelu })
    {
        // clang-format off
        up1 - "in0"/add1 - norm - act1 - up2 - "in0"/add2 - act2;
        // clang-format on
        defineSlot("in0", up1.slot("in0"));
        defineSlot("s1", add1.slot("in1"));
        defineSlot("s0", add2.slot("in1"));
        defineSlot("out0", act2.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// MaskEmbed - Sam3TrackerMaskEmbedding of a previous mask's logits, channels last
// Input : in0 [4G, 4G] (288 x 288 logits)
// Output: out0 [G * G, D] (the dense prompt)
//
// conv 2x2/2 (1 -> C/4), ln, gelu, conv 2x2/2 (C/4 -> C), ln, gelu, conv 1x1 (C -> D),
// C = 16. A 2 x 2 stride-2 conv never overlaps: space-to-depth (reshape, permute) and a
// Linear over (kh, kw, ci); the loader lays the weights out so.
/////////////////////////////////////////////////////////////////////////////////////////
struct MaskEmbed : public vai::NodeGroup
{
    vai::node::Reshape split1, merge1, split2, merge2;
    vai::node::Permute s2d1, s2d2;
    vai::node::Linear conv1, conv2, conv3;
    vai::node::LayerNorm norm1, norm2;
    vai::node::Activation act1, act2;

    MaskEmbed(uint32_t G, uint32_t C, uint32_t D)
    : split1({ 2 * G, 2, 2 * G, 2 }, 0)
    , merge1({ 4 * G * G, 4 }, 0)
    , split2({ G, 2, G, 2, C / 4 }, 0)
    , merge2({ G * G, C }, 0)
    , s2d1({ 0, 2, 1, 3 })
    , s2d2({ 0, 2, 1, 3, 4 })
    , conv1({ .inDim = 4, .outDim = C / 4 })
    , conv2({ .inDim = C, .outDim = C })
    , conv3({ .inDim = C, .outDim = D })
    , norm1({ .eps = 1e-6f })
    , norm2({ .eps = 1e-6f })
    , act1({ .actType = vai::ActType::Gelu })
    , act2({ .actType = vai::ActType::Gelu })
    {
        // clang-format off
        split1 - s2d1 - merge1 - conv1 - norm1 - act1 - split2 - s2d2 - merge2 - conv2 - norm2 - act2 - conv3;
        // clang-format on
        defineSlot("in0", split1.slot("in0"));
        defineSlot("out0", conv3.slot("out0"));
    }
};

}   // namespace model::experimental::sam3::group

#endif   // EXPERIMENTAL_SAM3_GROUPS_TWO_WAY_H
