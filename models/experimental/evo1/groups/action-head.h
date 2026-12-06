/*=============================================================================
  Written by   (contributor)
  Groups       Evo-1's flow-matching action head: action encoder, cross-attention
               blocks over the VLM context, one Euler step per forward
=============================================================================*/

#ifndef EXPERIMENTAL_EVO1_GROUPS_ACTION_HEAD_H
#define EXPERIMENTAL_EVO1_GROUPS_ACTION_HEAD_H

#include "models/experimental/gr00t17/groups/action-dit.h"
#include "vai/groups/feed-forward.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include <array>
#include <string>
#include <vector>

namespace model::experimental::evo1::group {

namespace gr00t = model::experimental::gr00t17::group;


/////////////////////////////////////////////////////////////////////////////////////////
// ActionEncoder - Evo-1's MultiEmbodimentActionEncoder (one embodiment: plain Linears)
// Input: in0       [H, perActionDim]   the noisy chunk
//        positions [H, embedDim]       the sinusoid table (action_encoder.pos_encoding.pe)
// Output: out0 [H, embedDim] = W3 relu(W2 (relu(W1 in0) + positions))
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionEncoder : public vai::NodeGroup
{
    vai::node::Linear w1, w2, w3;

    struct Config
    {
        uint32_t actionDim;
        uint32_t embedDim;
    };

    ActionEncoder(Config config)
    : w1({
          .inDim = config.actionDim,
          .outDim = config.embedDim,
          .acceptResidual = true,
          .actType = vai::ActType::Relu,
      })
    , w2({ .inDim = config.embedDim, .outDim = config.embedDim, .actType = vai::ActType::Relu })
    , w3({ .inDim = config.embedDim, .outDim = config.embedDim })
    {
        // clang-format off
        w1 - w2 - w3;
        // clang-format on
        defineSlot("in0", w1.slot("in0"));
        defineSlot("positions", w1.slot("residual"));
        defineSlot("out0", w3.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// HeadBlock - Evo-1's BasicTransformerBlock: cross-attention only, the step's time
// embedding added after the second norm
// Input: in0  [H, embedDim]
//        cond [2, embedDim]   norm2's scale, and its shift plus the time embedding
//        K, V [numQHeads, N, headDim], the context's keys and values (KvProjection)
// Output: out0 the shape of in0
//
//   h   = x + out_proj(MHA(q = norm1(x), k = v = context))
//   out = h + ff(norm2(h) + time_emb),  ff = Linear -> GELU -> Linear
//
// norm2(h) + time_emb is a LayerNorm whose shift is norm2.bias + time_emb: a row of
// the host's step table, like the scale next to it.
/////////////////////////////////////////////////////////////////////////////////////////
struct HeadBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::Identity cond;
    std::array<vai::node::Slice, 2> condRows;   // [scale], [shift]
    vai::node::LayerNorm norm1;
    gr00t::CrossAttention crossAttn;
    vai::node::LayerNorm norm2;
    vai::group::FeedForward ffn;

    HeadBlock(vai::TransformerConfig base)
    : condRows{ { { { .start = 0 } }, { { .start = 1 } } } }
    , norm1({ .eps = base.normEps })
    , crossAttn({ .base = base })
    , norm2({ .eps = base.normEps, .coeffsAsInputs = true })
    , ffn({
          .inDim = base.embedDim,
          .hiddenDim = base.ffnHiddenDim,
          .outDim = base.embedDim,
          .actType = base.ffnActType,
          .acceptResidual = true,
      })
    {
        // clang-format off
        cond - condRows[0] - "scale"/norm2;
        cond - condRows[1] - "shift"/norm2;

        input - norm1 - crossAttn - norm2 - ffn;
        input - "residual"/crossAttn;
        crossAttn - "residual"/ffn;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("cond", cond.slot("in0"));
        defineSlot("K", crossAttn.slot("K"));
        defineSlot("V", crossAttn.slot("V"));
        defineSlot("out0", ffn.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ActionHead - the flow-matching head's velocity, as one Euler step
// Input: in0       [H, perActionDim]   the chunk x
//        positions [H, embedDim]
//        cond      [2 * nBlocks, embedDim]   every block's norm2 scale and shift
//        K<j>, V<j> block j's context keys and values
// Output: out0 [H, perActionDim] = x + dt * v(x)
//
//   v = mlp_head(seq_pool_proj(flatten(norm_out(blocks(actionEncoder(x))))))
//   mlp_head = Linear -> ReLU -> Linear
//
// The velocity head's rows of the padded action dims are zero (the loader masks them),
// so a chunk that starts masked stays masked, as the action_mask products keep it.
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionHead : public vai::NodeGroup
{
    vai::node::Identity input;
    ActionEncoder actionEncoder;
    std::vector<HeadBlock> blocks;
    vai::node::LayerNorm normOut;
    vai::node::Reshape flatten;       // [H, D] -> [1, H * D]
    vai::node::Linear seqPool;        //        -> [1, D]
    vai::node::Linear headFc1;        //        -> [1, headHidden]
    vai::node::Reshape flatActions;   // x as [1, H * perActionDim], the Euler residual
    vai::node::Linear velocity;       //        -> [1, H * perActionDim] = x + dt * v
    vai::node::Reshape unflatten;     //        -> [H, perActionDim]

    vai::node::Identity cond;
    std::vector<vai::node::Slice> condSubTables;

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t horizon;
        uint32_t actionDim;   // per action, padded
        uint32_t headHidden;
        float dt;
    };

    ActionHead(Config config)
    : actionEncoder({ .actionDim = config.actionDim, .embedDim = config.base.embedDim })
    , normOut({ .eps = config.base.normEps })
    , flatten({ 1, int64_t(config.horizon) * config.base.embedDim }, 2)
    , seqPool({ .inDim = config.horizon * config.base.embedDim, .outDim = config.base.embedDim })
    , headFc1({ .inDim = config.base.embedDim, .outDim = config.headHidden, .actType = vai::ActType::Relu })
    , flatActions({ 1, int64_t(config.horizon) * config.actionDim }, 2)
    , velocity({
          .inDim = config.headHidden,
          .outDim = config.horizon * config.actionDim,
          .acceptResidual = true,
          .scalarScale = config.dt,
      })
    , unflatten({ int64_t(config.horizon), int64_t(config.actionDim) }, 2)
    {
        const uint32_t L = config.base.nBlocks;
        blocks.reserve(L);
        condSubTables.reserve(L);
        for (uint32_t i = 0; i < L; ++i)
        {
            blocks.emplace_back(config.base);
            condSubTables.emplace_back(vai::node::Slice::Config{ .start = 2 * int64_t(i), .count = 2 });
        }

        // clang-format off
        input - actionEncoder - blocks[0];
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - normOut - flatten - seqPool - headFc1 - velocity - unflatten;
        input - flatActions - "residual"/velocity;
        for (uint32_t i = 0; i < L; ++i)
            cond - condSubTables[i] - "cond"/blocks[i];
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("positions", actionEncoder.slot("positions"));
        defineSlot("cond", cond.slot("in0"));
        for (uint32_t i = 0; i < L; ++i)
        {
            defineSlot("K" + std::to_string(i), blocks[i].slot("K"));
            defineSlot("V" + std::to_string(i), blocks[i].slot("V"));
        }
        defineSlot("out0", unflatten.slot("out0"));
    }
};


}   // namespace model::experimental::evo1::group

#endif   // EXPERIMENTAL_EVO1_GROUPS_ACTION_HEAD_H
