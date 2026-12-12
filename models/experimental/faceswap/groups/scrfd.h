#ifndef EXPERIMENTAL_FACESWAP_GROUPS_SCRFD_H
#define EXPERIMENTAL_FACESWAP_GROUPS_SCRFD_H

#include "vai/nodes/convolution.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/nearest-upsample.h"
#include "vai/nodes/pool2d.h"
#include <optional>
#include <vector>


namespace model::experimental::faceswap::group {

inline vai::node::Convolution::Config conv3(
    uint32_t cin, uint32_t cout, uint32_t stride = 1u, vai::ActType act = vai::ActType::Relu, bool residual = false)
{
    return {
        .inChannels = cin,
        .outChannels = cout,
        .kernelSize = 3u,
        .stride = stride,
        .acceptResidual = residual,
        .residualOrder = vai::ResidualOrder::BeforeActivation,
        .actType = act
    };
}


/////////////////////////////////////////////////////////////////////////////////////////
// ScrfdBlock - SCRFD's basic block: relu(conv2(relu(conv1(x))) + shortcut)
// Input : in0  [B, Ci, H, W]
// Output: out0 [B, Co, H / stride, W / stride]
// The shortcut is x, or with stride 2 a 2 x 2 ceil-mode average pool and a 1 x 1 conv
// (the ONNX graph's AveragePool + Conv); conv2 takes it as its residual, added before the
// ReLU.
/////////////////////////////////////////////////////////////////////////////////////////
struct ScrfdBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::Convolution conv1;
    vai::node::Convolution conv2;
    std::optional<vai::node::AvgPool2d> pool;
    std::optional<vai::node::Convolution> shortcut;

    ScrfdBlock(uint32_t cin, uint32_t cout, uint32_t stride)
    : conv1(conv3(cin, cout, stride))
    , conv2(conv3(cout, cout, 1u, vai::ActType::Relu, true))
    {
        // clang-format off
        input - conv1 - conv2;
        // clang-format on
        if (stride != 1u || cin != cout)
        {
            pool.emplace(vai::node::AvgPool2d::Config{ .kernelSize = stride, .stride = stride, .ceilMode = true });
            shortcut.emplace(vai::node::Convolution::Config{
                .inChannels = cin, .outChannels = cout, .kernelSize = 1u, .stride = 1u });
            // clang-format off
            input - *pool - *shortcut - "residual"/conv2;
            // clang-format on
        }
        else
        {
            // clang-format off
            input - "residual"/conv2;
            // clang-format on
        }
        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", conv2.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ScrfdBackbone - stem (3 convs, maxpool 2) and four stages of ScrfdBlocks
// Input : in0  [B, 3, H, W]
// Outputs: c8 [B, 88, H/8, W/8], c16 [B, 88, H/16, W/16], c32 [B, 224, H/32, W/32]
/////////////////////////////////////////////////////////////////////////////////////////
struct ScrfdBackbone : public vai::NodeGroup
{
    vai::node::Convolution stem0, stem1, stem2;
    vai::node::MaxPool2d pool;
    std::vector<ScrfdBlock> blocks;
    size_t end8 = 0, end16 = 0;

    ScrfdBackbone()
    : stem0(conv3(3u, 28u, 2u))
    , stem1(conv3(28u, 28u))
    , stem2(conv3(28u, 56u))
    , pool({ .kernelSize = 2u, .stride = 2u })
    {
        struct Stage
        {
            uint32_t channels, blocks, stride;
        };
        constexpr Stage stages[] = { { 56, 3, 1 }, { 88, 4, 2 }, { 88, 2, 2 }, { 224, 3, 2 } };
        blocks.reserve(12);
        uint32_t cin = 56;
        for (size_t s = 0; s < 4; ++s)
        {
            for (uint32_t i = 0; i < stages[s].blocks; ++i)
                blocks.emplace_back(
                    i == 0 ? cin : stages[s].channels, stages[s].channels, i == 0 ? stages[s].stride : 1u);
            cin = stages[s].channels;
            if (s == 1)
                end8 = blocks.size();
            if (s == 2)
                end16 = blocks.size();
        }
        // clang-format off
        stem0 - stem1 - stem2 - pool - blocks[0];
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        // clang-format on
        defineSlot("in0", stem0.slot("in0"));
        defineSlot("c8", blocks[end8 - 1].slot("out0"));
        defineSlot("c16", blocks[end16 - 1].slot("out0"));
        defineSlot("c32", blocks.back().slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ScrfdNeck - mmdet's PAFPN with 56 channels
// Inputs : c8, c16, c32
// Outputs: p8, p16, p32 [B, 56, ...]
//   l2 = lat2(c32); l1 = lat1(c16) + up(l2); l0 = lat0(c8) + up(l1)   (nearest x2)
//   f_i = fpn_i(l_i); p8 = f0; q1 = f1 + down0(f0); q2 = f2 + down1(q1)
//   p16 = pafpn0(q1); p32 = pafpn1(q2)
/////////////////////////////////////////////////////////////////////////////////////////
struct ScrfdNeck : public vai::NodeGroup
{
    vai::node::Convolution lat0, lat1, lat2;
    vai::node::NearestUpsample up2, up1;
    vai::node::Convolution fpn0, fpn1, fpn2;
    vai::node::Convolution down0, down1;
    vai::node::Convolution pafpn0, pafpn1;

    static vai::node::Convolution::Config lateral(uint32_t cin, bool residual)
    {
        return { .inChannels = cin, .outChannels = 56u, .kernelSize = 1u, .stride = 1u, .acceptResidual = residual };
    }

    ScrfdNeck()
    : lat0(lateral(88u, true))
    , lat1(lateral(88u, true))
    , lat2(lateral(224u, false))
    , up2(2u)
    , up1(2u)
    , fpn0(conv3(56u, 56u, 1u, vai::ActType::None))
    , fpn1(conv3(56u, 56u, 1u, vai::ActType::None))
    , fpn2(conv3(56u, 56u, 1u, vai::ActType::None))
    , down0(conv3(56u, 56u, 2u, vai::ActType::None, true))
    , down1(conv3(56u, 56u, 2u, vai::ActType::None, true))
    , pafpn0(conv3(56u, 56u, 1u, vai::ActType::None))
    , pafpn1(conv3(56u, 56u, 1u, vai::ActType::None))
    {
        // clang-format off
        lat2 - up2 - "residual"/lat1;
        lat1 - up1 - "residual"/lat0;
        lat0 - fpn0;
        lat1 - fpn1;
        lat2 - fpn2;
        fpn0 - down0;
        fpn1 - "residual"/down0;
        down0 - down1;
        fpn2 - "residual"/down1;
        down0 - pafpn0;
        down1 - pafpn1;
        // clang-format on
        defineSlot("c8", lat0.slot("in0"));
        defineSlot("c16", lat1.slot("in0"));
        defineSlot("c32", lat2.slot("in0"));
        defineSlot("p8", fpn0.slot("out0"));
        defineSlot("p16", pafpn0.slot("out0"));
        defineSlot("p32", pafpn1.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ScrfdHead - one stride's head: 3 x (conv3 80 + ReLU), then three conv3 outputs
// Input : in0 [B, 56, H, W]
// Outputs: cls [B, 2, H, W]  sigmoid scores of the cell's two anchors
//          reg [B, 8, H, W]  box distances (l, t, r, b) per anchor, times the level's scale
//          kps [B, 20, H, W] landmark offsets (x, y) x 5 per anchor
// The scale is the reg conv's per-channel scale (its bias scaled to match).
/////////////////////////////////////////////////////////////////////////////////////////
struct ScrfdHead : public vai::NodeGroup
{
    vai::node::Convolution conv0, conv1, conv2;
    vai::node::Convolution cls, reg, kps;

    ScrfdHead()
    : conv0(conv3(56u, 80u))
    , conv1(conv3(80u, 80u))
    , conv2(conv3(80u, 80u))
    , cls(conv3(80u, 2u, 1u, vai::ActType::Sigmoid))
    , reg(conv3(80u, 8u, 1u, vai::ActType::None))
    , kps(conv3(80u, 20u, 1u, vai::ActType::None))
    {
        // clang-format off
        conv0 - conv1 - conv2 - cls;
        conv2 - reg;
        conv2 - kps;
        // clang-format on
        defineSlot("in0", conv0.slot("in0"));
        defineSlot("cls", cls.slot("out0"));
        defineSlot("reg", reg.slot("out0"));
        defineSlot("kps", kps.slot("out0"));
    }
};


}   // namespace model::experimental::faceswap::group

#endif   // EXPERIMENTAL_FACESWAP_GROUPS_SCRFD_H
