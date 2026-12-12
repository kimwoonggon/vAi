#ifndef EXPERIMENTAL_FACESWAP_GROUPS_GENERATOR_H
#define EXPERIMENTAL_FACESWAP_GROUPS_GENERATOR_H

#include "vai/nodes/bilinear-upsample.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/group-norm.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/pad2d.h"


namespace model::experimental::faceswap::group {


/////////////////////////////////////////////////////////////////////////////////////////
// ReflectConv - nn.ReflectionPad2d(k / 2) + nn.Conv2d(k, padding=0)
// Input : in0  [B, Ci, H, W]
// Output: out0 [B, Co, H, W]
// Pad2d (reflect) - Convolution (same padding) - Pad2d (crop k / 2): the crop leaves
// exactly the outputs whose window lies inside the reflected map.
/////////////////////////////////////////////////////////////////////////////////////////
struct ReflectConv : public vai::NodeGroup
{
    vai::node::Pad2d pad;
    vai::node::Convolution conv;
    vai::node::Pad2d crop;

    ReflectConv(uint32_t inChannels, uint32_t outChannels, uint32_t kernel, vai::ActType act = vai::ActType::None)
    : pad({ .left = int32_t(kernel / 2u),
            .right = int32_t(kernel / 2u),
            .top = int32_t(kernel / 2u),
            .bottom = int32_t(kernel / 2u),
            .mode = vai::PadMode::Reflect })
    , conv({ .inChannels = inChannels, .outChannels = outChannels, .kernelSize = kernel, .stride = 1u, .actType = act })
    , crop({ .left = -int32_t(kernel / 2u),
             .right = -int32_t(kernel / 2u),
             .top = -int32_t(kernel / 2u),
             .bottom = -int32_t(kernel / 2u) })
    {
        // clang-format off
        pad - conv - crop;
        // clang-format on
        defineSlot("in0", pad.slot("in0"));
        defineSlot("out0", crop.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// AdainBlock - SimSwap fs_networks.ResnetBlock_Adain
// Inputs: in0    [B, C, H, W]
//         latent [D]  the source identity (L2-normalised netArc embedding)
// Output: out0   [B, C, H, W]
//   y = relu(adain1(conv1(x))), out = x + adain2(conv2(y))
//   adain(v) = InstanceNorm(v, eps 1e-8) * (s + 1) + t, [s, t] = Linear(latent)
// Each ApplyStyle's Linear (D -> 2C) loads as two Linears (D -> C): the scale's, whose
// bias carries the + 1, and the shift's. InstanceNorm with the scale and shift is
// GroupNorm with one group per channel and its coefficients as inputs; its statistics
// accumulate in FP32 whatever the I/O dtype.
/////////////////////////////////////////////////////////////////////////////////////////
struct AdainBlock : public vai::NodeGroup
{
    vai::node::Identity input;
    vai::node::Identity latent;
    ReflectConv conv1;
    vai::node::Linear scale1, shift1;
    vai::node::GroupNorm norm1;
    ReflectConv conv2;
    vai::node::Linear scale2, shift2;
    vai::node::GroupNorm norm2;

    AdainBlock(uint32_t channels, uint32_t latentDim)
    : conv1(channels, channels, 3u)
    , scale1({ .inDim = latentDim, .outDim = channels })
    , shift1({ .inDim = latentDim, .outDim = channels })
    , norm1({ .groups = channels, .eps = 1e-8f, .coeffsAsInputs = true, .actType = vai::ActType::Relu })
    , conv2(channels, channels, 3u)
    , scale2({ .inDim = latentDim, .outDim = channels })
    , shift2({ .inDim = latentDim, .outDim = channels })
    , norm2({ .groups = channels, .eps = 1e-8f, .coeffsAsInputs = true, .acceptResidual = true })
    {
        // clang-format off
        input - conv1 - norm1 - conv2 - norm2;
        latent - scale1 - "scale"/norm1;
        latent - shift1 - "shift"/norm1;
        latent - scale2 - "scale"/norm2;
        latent - shift2 - "shift"/norm2;
        input - "residual"/norm2;
        // clang-format on
        defineSlot("in0", input.slot("in0"));
        defineSlot("latent", latent.slot("in0"));
        defineSlot("out0", norm2.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// UpBlock - nn.Upsample(2, bilinear) - Conv2d(3, padding 1) - BatchNorm2d - ReLU
// Input : in0  [B, Ci, H, W]
// Output: out0 [B, Co, 2H, 2W]
/////////////////////////////////////////////////////////////////////////////////////////
struct UpBlock : public vai::NodeGroup
{
    vai::node::BilinearUpsample up;
    vai::node::Convolution conv;

    UpBlock(uint32_t inChannels, uint32_t outChannels)
    : up({ .scale = 2u })
    , conv({ .inChannels = inChannels,
             .outChannels = outChannels,
             .kernelSize = 3u,
             .stride = 1u,
             .actType = vai::ActType::Relu })
    {
        // clang-format off
        up - conv;
        // clang-format on
        defineSlot("in0", up.slot("in0"));
        defineSlot("out0", conv.slot("out0"));
    }
};


}   // namespace model::experimental::faceswap::group

#endif   // EXPERIMENTAL_FACESWAP_GROUPS_GENERATOR_H
