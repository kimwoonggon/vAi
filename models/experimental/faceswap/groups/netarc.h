#ifndef EXPERIMENTAL_FACESWAP_GROUPS_NETARC_H
#define EXPERIMENTAL_FACESWAP_GROUPS_NETARC_H

#include "vai/nodes/convolution.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/pad2d.h"
#include "vai/nodes/pool2d.h"
#include "vai/nodes/prelu.h"
#include "vai/nodes/reshape.h"
#include <optional>


namespace model::experimental::faceswap::group {


/////////////////////////////////////////////////////////////////////////////////////////
// SqueezeExcite - SimSwap arcface_models.SEBlock's weights for a feature map
// Input : in0  [B, C, H, W]
// Output: out0 [B, C, 1, 1]  sigmoid(fc2(prelu(fc1(mean over H, W))))
// The caller multiplies; IrBlock folds it with the residual into one EleAffine.
/////////////////////////////////////////////////////////////////////////////////////////
struct SqueezeExcite : public vai::NodeGroup
{
    vai::node::AvgPool2d pool;
    vai::node::Reshape flat;
    vai::node::Linear fc1;
    vai::node::PReLU prelu;
    vai::node::Linear fc2;
    vai::node::Reshape unflat;

    SqueezeExcite(uint32_t channels, uint32_t spatial, uint32_t reduction = 16u)
    : pool({ .kernelSize = spatial, .stride = spatial })
    , flat({ int64_t(channels) }, 3u)
    , fc1({ .inDim = channels, .outDim = channels / reduction })
    , prelu({ .axis = -1 })
    , fc2({ .inDim = channels / reduction, .outDim = channels, .actType = vai::ActType::Sigmoid })
    , unflat({ int64_t(channels), 1, 1 }, 1u)
    {
        // clang-format off
        pool - flat - fc1 - prelu - fc2 - unflat;
        // clang-format on
        defineSlot("in0", pool.slot("in0"));
        defineSlot("out0", unflat.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// IrBlock - SimSwap arcface_models.IRBlock with use_se
// Input : in0  [B, Ci, H, W]
// Output: out0 [B, Co, ceil(H / stride), ceil(W / stride)]
//   out = prelu(se(bn2(conv2(prelu(bn1(conv1(bn0(x))))))) * ... + residual)
// bn0 comes before a zero-padded conv, so it stays an EleAffine; bn1, bn2 and the
// downsample's BN fold into their convs' scale / bias. The SE product and the residual
// add are one EleAffine (in0 * scale + shift). One PReLU weight serves both PReLUs, as in
// SimSwap (one nn.PReLU module called twice).
/////////////////////////////////////////////////////////////////////////////////////////
struct IrBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::EleAffine bn0;
    vai::node::Convolution conv1;
    vai::node::PReLU prelu1;
    vai::node::Convolution conv2;
    SqueezeExcite se;
    std::optional<vai::node::Convolution> downsample;
    vai::node::EleAffine excite;   // conv2 * se + residual
    vai::node::PReLU prelu2;

    // spatial: the output's height and width (the SE pool's window)
    IrBlock(uint32_t inChannels, uint32_t outChannels, uint32_t stride, uint32_t spatial)
    : bn0({})
    , conv1({ .inChannels = inChannels, .outChannels = inChannels, .kernelSize = 3u, .stride = 1u })
    , prelu1({ .axis = -3 })
    , conv2({ .inChannels = inChannels, .outChannels = outChannels, .kernelSize = 3u, .stride = stride })
    , se(outChannels, spatial)
    , excite({ .scaleAsInput = true, .shiftAsInput = true })
    , prelu2({ .axis = -3 })
    {
        if (stride != 1u || inChannels != outChannels)
            downsample.emplace(vai::node::Convolution::Config{
                .inChannels = inChannels, .outChannels = outChannels, .kernelSize = 1u, .stride = stride });

        // clang-format off
        input - bn0 - conv1 - prelu1 - conv2 - "in0"/excite;
        conv2 - se - "scale"/excite;
        if (downsample)
            input - *downsample - "shift"/excite;
        else
            input - "shift"/excite;
        excite - prelu2;
        // clang-format on
        defineSlot("in0", input.slot("in0"));
        defineSlot("out0", prelu2.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ArcStem - conv1 (3x3, no padding) - bn1 - prelu - maxpool 2x2
// Input : in0  [B, 3, 112, 112]
// Output: out0 [B, 64, 55, 55]
// Convolution pads to keep the size; the crop of one pixel per side leaves exactly the
// outputs a padding-0 conv computes (only the cropped ones saw the zeros).
/////////////////////////////////////////////////////////////////////////////////////////
struct ArcStem : public vai::NodeGroup
{
    vai::node::Convolution conv;
    vai::node::Pad2d crop;
    vai::node::PReLU prelu;
    vai::node::MaxPool2d pool;

    ArcStem()
    : conv({ .inChannels = 3u, .outChannels = 64u, .kernelSize = 3u, .stride = 1u })
    , crop({ .left = -1, .right = -1, .top = -1, .bottom = -1 })
    , prelu({ .axis = -3 })
    , pool({ .kernelSize = 2u, .stride = 2u })
    {
        // clang-format off
        conv - crop - prelu - pool;
        // clang-format on
        defineSlot("in0", conv.slot("in0"));
        defineSlot("out0", pool.slot("out0"));
    }
};


}   // namespace model::experimental::faceswap::group

#endif   // EXPERIMENTAL_FACESWAP_GROUPS_NETARC_H
