/*=============================================================================
  Written by   (contributor)
  Group        Qwen3-VL's language decoder with DeepStack, as VLA-JEPA reads it
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_JEPA_GROUPS_DECODER_H
#define EXPERIMENTAL_VLA_JEPA_GROUPS_DECODER_H

#include "vai/groups/transformer.h"
#include "vai/nodes/index-copy.h"
#include <string>
#include <vector>

namespace model::experimental::vla_jepa::group {

using DecoderBlock = vai::group::TransformerBlock<vai::TransformerType::Default, vai::QkvLayout::Separate>;


/////////////////////////////////////////////////////////////////////////////////////////
// Decoder - Qwen3-VL's language decoder with DeepStack, and no closing norm
// Input: in0 [T, embedDim]
//        deep0.. [B * tokensPerImage, embedDim], one DeepStack tap each
// Output: out0 [T, embedDim], the last block's output, every row
//
// VLA-JEPA reads the last block's output as it leaves the block (a hook on
// language_model.layers[-1]), so the decoder's final RMSNorm never runs: the
// checkpoint keeps its weight, which nothing reads.
//
// Block j's output takes tap j at the image tokens' rows before block j + 1 reads
// it. The policy reads every token's state once, so no block keeps a KV cache.
// RoPE rotates by the positions the owner writes per token (MRoPE).
/////////////////////////////////////////////////////////////////////////////////////////
struct Decoder : public vai::NodeGroup
{
    std::vector<DecoderBlock> blocks;
    std::vector<vai::node::IndexCopy> deepAdds;

    struct Config
    {
        vai::TransformerConfig base;
        uint32_t deepstackCount;
    };

    Decoder(Config config)
    {
        const vai::TransformerConfig& base = config.base;
        VAI_ASSERT(config.deepstackCount < base.nBlocks);

        blocks.reserve(base.nBlocks);
        for (uint32_t i = 0; i < base.nBlocks; ++i)
            blocks.emplace_back(DecoderBlock::Config{ .base = base });

        deepAdds.reserve(config.deepstackCount);
        for (uint32_t j = 0; j < config.deepstackCount; ++j)
            deepAdds.emplace_back(vai::node::IndexCopy::Config{ .accumulate = true });

        // clang-format off
        for (size_t i = 1; i < blocks.size(); ++i)
        {
            if (i - 1 < deepAdds.size())
                blocks[i - 1] - deepAdds[i - 1] - blocks[i];
            else
                blocks[i - 1] - blocks[i];
        }
        // clang-format on

        defineSlot("in0", blocks[0].slot("in0"));
        defineSlot("out0", blocks.back().slot("out0"));
        for (size_t j = 0; j < deepAdds.size(); ++j)
            defineSlot("deep" + std::to_string(j), deepAdds[j].slot("in1"));
    }

    void setCausalMask(eva::Buffer buffer)
    {
        for (auto& block : blocks)
            block.mhAttn.attn.setCausalMask(buffer);
    }

    // positions [T, 3]: each token's (t, h, w).
    void setPositions(eva::Buffer buffer)
    {
        for (auto& block : blocks)
            block.mhAttn.setPositions(buffer);
    }

    // index [B * tokensPerImage]: the image tokens' rows, in the order the taps hold them.
    void setImageIndex(eva::Buffer buffer)
    {
        for (auto& add : deepAdds)
            add.setIndex(buffer);
    }
};

}   // namespace model::experimental::vla_jepa::group

#endif   // EXPERIMENTAL_VLA_JEPA_GROUPS_DECODER_H
