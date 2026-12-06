/*=============================================================================
  Written by   (contributor)
  Groups       Evo-1's language model: Qwen2.5-0.5B cut to 14 blocks, the masked
               rows skipping attention as under flash-attn's varlen path
=============================================================================*/

#ifndef EXPERIMENTAL_EVO1_GROUPS_DECODER_H
#define EXPERIMENTAL_EVO1_GROUPS_DECODER_H

#include "vai/groups/gated-feed-forward.h"
#include "vai/groups/multi-head-attention.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/rms-norm.h"
#include "vai/nodes/slice.h"
#include <vector>

namespace model::experimental::evo1::group {


/////////////////////////////////////////////////////////////////////////////////////////
// DecoderBlock - a Qwen2 block over a prompt whose masked rows skip attention
// Input: in0 [T, embedDim], the attended rows first (validRows of them), then the rest
// Output: out0 the shape of in0
//
//   valid rows:  h = x + attn(norm1(x)),  causal over the valid rows alone
//   other rows:  h = x                    (flash-attn's unpadded result: attention 0)
//   every row:   out = h + ffn(norm2(h))
//
// Evo-1 pads its prompt to 1024 tokens and masks the absent view's image tokens, and
// flash-attn (which the official code requires) drops every masked row before the
// attention and puts a zero output back for it. o_proj has no bias, so such a row's
// attention branch adds nothing. The rows the attention reads stand first, so both
// parts are row runs of one tensor (Slice on axis -2 views them, Concat joins them);
// RoPE turns each valid row by its position in the prompt, which the owner writes
// (MRoPE with t = h = w, i.e. Qwen2's 1D RoPE).
//
// The split moves with the prompt's length: setValidRows() before the forward, which
// then has to re-record (NeuralNet::invalidateCommandBuffer()).
/////////////////////////////////////////////////////////////////////////////////////////
struct DecoderBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::Slice validRows, maskedRows;
    vai::node::RmsNorm norm1;
    vai::group::MultiHeadAttention<vai::QkvLayout::Separate> mhAttn;
    vai::node::Concat catRows;
    vai::node::RmsNorm norm2;
    vai::group::GatedFeedForward ffn;

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t tokens;   // T, the padded prompt
    };

    DecoderBlock(Config config)
    : validRows({ .axis = -2, .start = 0, .count = config.tokens - 1 })
    , maskedRows({ .axis = -2, .start = int64_t(config.tokens) - 1, .count = 1 })
    , norm1({ .eps = config.base.normEps })
    , mhAttn({
          .embedDim = config.base.embedDim,
          .headDim = config.base.headDim,
          .numQHeads = config.base.numQHeads,
          .numKVHeads = config.base.numKVHeads,
          .ropeCfg = config.base.ropeCfg,
          .acceptResidual = true,
      })
    , catRows({ .axis = -2 })
    , norm2({ .eps = config.base.normEps })
    , ffn({
          .inDim = config.base.embedDim,
          .hiddenDim = config.base.ffnHiddenDim,
          .outDim = config.base.embedDim,
          .actType = config.base.ffnActType,
          .acceptResidual = true,
          .fuseGlu = config.base.ffnFuseGlu,
      })
    {
        // clang-format off
        input - validRows - norm1 - mhAttn - "in0"/catRows;
                validRows -     "residual"/mhAttn;
        input - maskedRows -                 "in1"/catRows;
        catRows - norm2 - ffn;
        catRows - "residual"/ffn;
        // clang-format on

        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", ffn.slot("out0"));
    }

    void setValidRows(uint32_t valid, uint32_t tokens)
    {
        VAI_ASSERT(valid >= 1 && valid < tokens);
        validRows.config_.count = valid;
        maskedRows.config_.start = valid;
        maskedRows.config_.count = tokens - valid;
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Decoder - Qwen2.5-0.5B's first nBlocks blocks and its final RMSNorm
// Input: in0 [T, embedDim]   (valid rows first, see DecoderBlock)
// Output: out0 [T, embedDim]
//
// Evo-1 keeps 14 of the 24 blocks and replaces lm_head by Identity: its context is
// the "logits", i.e. the last kept block's output through the final norm.
/////////////////////////////////////////////////////////////////////////////////////////
struct Decoder : public vai::NodeGroup
{
    std::vector<DecoderBlock> blocks;
    vai::node::RmsNorm finalNorm;

    Decoder(DecoderBlock::Config config)
    : finalNorm({ .eps = config.base.normEps })
    {
        blocks.reserve(config.base.nBlocks);
        for (uint32_t i = 0; i < config.base.nBlocks; ++i)
            blocks.emplace_back(config);

        // clang-format off
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - finalNorm;
        // clang-format on

        defineSlot("in0", blocks[0].slot("in0"));
        defineSlot("out0", finalNorm.slot("out0"));
    }

    void setCausalMask(eva::Buffer buffer)
    {
        for (auto& block : blocks)
            block.mhAttn.attn.setCausalMask(buffer);
    }

    // positions [validRows, 3]: each valid row's (p, p, p).
    void setPositions(eva::Buffer buffer)
    {
        for (auto& block : blocks)
            block.mhAttn.setPositions(buffer);
    }

    void setValidRows(uint32_t valid, uint32_t tokens)
    {
        for (auto& block : blocks)
            block.setValidRows(valid, tokens);
    }
};


}   // namespace model::experimental::evo1::group

#endif   // EXPERIMENTAL_EVO1_GROUPS_DECODER_H
