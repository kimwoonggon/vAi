#ifndef EXPERIMENTAL_VLA_ADAPTER_GROUPS_ACTION_HEAD_H
#define EXPERIMENTAL_VLA_ADAPTER_GROUPS_ACTION_HEAD_H

#include "vai/nodes/attention.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include <optional>
#include <string>
#include <vector>

namespace model::experimental::vla_adapter::group {


/////////////////////////////////////////////////////////////////////////////////////////
// RopedLinear - a Linear whose rows the action head's RoPE turns
// Input: in0 [L, dim]
// Output: out0 [L, dim] = C[l] * y + S[l] * swap(y),  y = W x + b
//
// MLPResNetBlock_Pro's apply_rope is not the usual rotation. Its tables are
// cos / sin of cat(freqs, freqs) (the half-split layout: channel d of a head turns
// by frequency d mod Dh/2), but its rotate_half swaps neighbours, interleaved:
//   swap(y)[2j] = -y[2j + 1],  swap(y)[2j + 1] = y[2j]
// so the pair (2j, 2j + 1) mixes under two different angles, which no permutation of
// the channels makes into the Rope node's half-split rotation. Written out it is
// linear in y with per-row tables, and swap is a signed permutation, so it folds
// into a second projection: swap(W x + b) = (P W) x + P b. The loader fills
// lin = (W, b), swap = (P W, P b) and the tables C, S [L, dim] (each head the same);
// two EleAffines finish it: cosTerm = C * lin, out = S * swap + cosTerm.
/////////////////////////////////////////////////////////////////////////////////////////
struct RopedLinear : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::Linear lin, swap;
    vai::node::EleAffine cosTerm, sinTerm;

    explicit RopedLinear(uint32_t dim)
    : lin({ .inDim = dim, .outDim = dim })
    , swap({ .inDim = dim, .outDim = dim })
    , cosTerm({})
    , sinTerm({ .shiftAsInput = true })
    {
        // clang-format off
        input - lin -  cosTerm - "shift"/sinTerm;
        input - swap -           sinTerm;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", sinTerm.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// HeadBlock - MLPResNetBlock_Pro
// Input: in0     x [T, dim]           the chunk's T rows (8)
//        adapter   [Ka, dim]          h_a (the action queries' rows of one LLM layer) and
//                                     the proprio token after them (Ka = 65)
//        task      [Kt, dim]          h_t (the first 512 rows of the same layer)
// Output: out0 [T, dim]
//
//   q, k_self, v_self from x; k / v_adapter from [h_a; p]; k / v_task from h_t
//   RoPE (RopedLinear) on q and k_self at 0 .. T-1, on k_adapter at 0 .. Ka-1, on
//   k_task at 0 .. Kt-1, each from 0
//   softmax over [q k_self | q k_adapter | tanh(g) q k_task] / sqrt(Dh), one softmax
//   across the three, weights onto [v_self | v_adapter | v_task]
//   out = relu(W2 LN(o_proj(attention) + x) + b2)
//
// tanh(g) scales the task scores; RoPE is linear, so the loader folds it into k_task's
// weights and bias. One Attention over the 8 + 65 + 512 keys, unmasked and with no
// RoPE of its own, is then exactly the three-part softmax. film_gen is unused.
/////////////////////////////////////////////////////////////////////////////////////////
struct HeadBlock : public vai::NodeGroup
{
    vai::node::Identity input, adapter, task;
    RopedLinear projQ, projKSelf, projKAdapter, projKTask;
    vai::node::Linear projVSelf, projVAdapter, projVTask;
    vai::node::Concat catK, catV;                // [T + Ka + Kt, dim]
    vai::node::Reshape splitQ, splitK, splitV;   // [rows, H, Dh]
    vai::node::Permute perQ, perK, perV;         // [H, rows, Dh]
    vai::node::Attention attn;                   // [T, H, Dh]
    vai::node::Reshape mergeOut;                 // [T, dim]
    vai::node::Linear projOut;                   // + x
    vai::node::LayerNorm norm;
    vai::node::Linear ffn;   // relu

    struct Config
    {
        uint32_t dim = 896;
        uint32_t numHeads = 8;
    };

    explicit HeadBlock(Config config)
    : projQ(config.dim)
    , projKSelf(config.dim)
    , projKAdapter(config.dim)
    , projKTask(config.dim)
    , projVSelf({ .inDim = config.dim, .outDim = config.dim })
    , projVAdapter({ .inDim = config.dim, .outDim = config.dim })
    , projVTask({ .inDim = config.dim, .outDim = config.dim })
    , catK({ .axis = -2, .inputCount = 3 })
    , catV({ .axis = -2, .inputCount = 3 })
    , splitQ({ config.numHeads, config.dim / config.numHeads }, 1)
    , splitK({ config.numHeads, config.dim / config.numHeads }, 1)
    , splitV({ config.numHeads, config.dim / config.numHeads }, 1)
    , perQ({ 1, 0, 2 })
    , perK({ 1, 0, 2 })
    , perV({ 1, 0, 2 })
    , attn({ .headDim = config.dim / config.numHeads, .numQHeads = config.numHeads, .ropeCfg = std::nullopt })
    , mergeOut({ int64_t(config.dim) }, 2)
    , projOut({ .inDim = config.dim, .outDim = config.dim, .acceptResidual = true })
    , norm({ .eps = 1e-5f })
    , ffn({ .inDim = config.dim, .outDim = config.dim, .actType = vai::ActType::Relu })
    {
        // clang-format off
        input -   projQ -        splitQ - perQ - "Q"/attn;
        input -   projKSelf -    "in0"/catK;
        adapter - projKAdapter - "in1"/catK;
        task -    projKTask -    "in2"/catK;
        input -   projVSelf -    "in0"/catV;
        adapter - projVAdapter - "in1"/catV;
        task -    projVTask -    "in2"/catV;
        catK - splitK - perK - "K"/attn;
        catV - splitV - perV - "V"/attn;
        attn - mergeOut - projOut - norm - ffn;
        input - "residual"/projOut;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("adapter", adapter.slot("in0"));
        defineSlot("task", task.slot("in0"));
        defineSlot("out0", ffn.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ActionHead - L1RegressionActionHead's MLPResNet (Pro)
// Input: in0 [T, chunkIn]   zeros (T = 8, chunkIn = 7 * 896): the head's input is the
//                           all-zero "cond_actions_hidden_states"
//        adapter<i>, task<i> block i's conditions (see HeadBlock)
// Output: out0 [T, actionDim]   the normalized chunk
//         x0   [T, dim]         relu(fc1(layer_norm1(in0)))
//
// layer_norm1 -> fc1 -> ReLU -> 24 HeadBlocks -> layer_norm2 -> fc2. Block i reads
// the LLM's hidden_states[i + 1] (the owner wires it).
/////////////////////////////////////////////////////////////////////////////////////////
struct ActionHead : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::LayerNorm norm1;
    vai::node::Linear fc1;
    std::vector<HeadBlock> blocks;
    vai::node::LayerNorm norm2;
    vai::node::Linear fc2;

    struct Config
    {
        uint32_t nBlocks = 24;
        uint32_t dim = 896;
        uint32_t chunkIn = 7 * 896;
        uint32_t actionDim = 7;
        uint32_t numHeads = 8;
    };

    explicit ActionHead(Config config)
    : norm1({ .eps = 1e-5f })
    , fc1({ .inDim = config.chunkIn, .outDim = config.dim, .actType = vai::ActType::Relu })
    , norm2({ .eps = 1e-5f })
    , fc2({ .inDim = config.dim, .outDim = config.actionDim })
    {
        blocks.reserve(config.nBlocks);
        for (uint32_t i = 0; i < config.nBlocks; ++i)
            blocks.emplace_back(HeadBlock::Config{ .dim = config.dim, .numHeads = config.numHeads });

        // clang-format off
        input - norm1 - fc1 - blocks[0];
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - norm2 - fc2;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        for (size_t i = 0; i < blocks.size(); ++i)
        {
            defineSlot("adapter" + std::to_string(i), blocks[i].slot("adapter"));
            defineSlot("task" + std::to_string(i), blocks[i].slot("task"));
        }
        defineSlot("x0", fc1.slot("out0"));
        defineSlot("out0", fc2.slot("out0"));
    }
};


}   // namespace model::experimental::vla_adapter::group

#endif   // EXPERIMENTAL_VLA_ADAPTER_GROUPS_ACTION_HEAD_H
