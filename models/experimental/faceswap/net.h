/*=============================================================================
  Written by   (contributor)
  Model        SimSwap 224 (neuralchen/SimSwap, CC BY-NC 4.0): the identity
               encoder netArc (arcface_models.ResNet(IRBlock, [3, 4, 23, 3],
               use_se=True), an IR-SE ResNet-101) and the generator
               (fs_networks.Generator_Adain_Upsample, 9 AdaIN blocks); and
               insightface's face detector SCRFD-10G with 5 landmarks
               (scrfd_10g_bnkps, antelopev2; non-commercial research only).
=============================================================================*/

#ifndef EXPERIMENTAL_FACESWAP_NET_H
#define EXPERIMENTAL_FACESWAP_NET_H

#include "groups/generator.h"
#include "groups/netarc.h"
#include "groups/scrfd.h"
#include "vai/engine/neural-net.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/reshape.h"
#include <array>
#include <cstdint>
#include <string>
#include <vector>


namespace model::experimental::faceswap {

struct ModelConfig
{
    uint32_t latentDim = 512;                              // the identity embedding
    std::array<uint32_t, 4> arcLayers = { 3, 4, 23, 3 };   // IR-SE blocks per stage
    uint32_t arcInput = 112;                               // netArc's crop
    uint32_t genInput = 224;                               // the generator's crop
    uint32_t genBlocks = 9;                                // AdaIN residual blocks
};

struct RuntimeConfig
{
    bool debug = false;   // also output every stage (verify.h)
};


/////////////////////////////////////////////////////////////////////////////////////////
// ArcNet - netArc, the identity encoder
// Input : in0  [B, 3, 112, 112]  RGB / 255, ImageNet mean / std (processing.h)
// Output: out0 [B, 512]          bn3's output; the caller L2-normalises it
// debug : stem, layer1 .. layer4
/////////////////////////////////////////////////////////////////////////////////////////
struct ArcNet : public vai::NeuralNet
{
    ModelConfig cfg;

    group::ArcStem stem;
    std::vector<group::IrBlock> blocks;
    std::array<uint32_t, 4> stageEnd{};   // index past each stage's last block
    vai::node::EleAffine bn2;
    vai::node::Reshape flat;
    vai::node::Linear fc;
    vai::node::EleAffine bn3;

    ArcNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& cfg = {}, const RuntimeConfig& rt = {})
    : NeuralNet(netCfg)
    , cfg(cfg)
    , bn2({})
    , flat({ int64_t(512u * 7u * 7u) }, 3u)
    , fc({ .inDim = 512u * 7u * 7u, .outDim = cfg.latentDim })
    , bn3({})
    {
        VAI_ASSERT(cfg.arcInput == 112u);
        constexpr std::array<uint32_t, 4> channels = { 64, 128, 256, 512 };
        uint32_t total = 0;
        for (uint32_t n : cfg.arcLayers)
            total += n;
        blocks.reserve(total);
        uint32_t cin = 64, spatial = 55;   // after the stem
        for (uint32_t s = 0; s < 4; ++s)
        {
            const uint32_t stride = s == 0 ? 1u : 2u;
            spatial = (spatial + stride - 1u) / stride;
            for (uint32_t i = 0; i < cfg.arcLayers[s]; ++i)
            {
                blocks.emplace_back(i == 0 ? cin : channels[s], channels[s], i == 0 ? stride : 1u, spatial);
            }
            cin = channels[s];
            stageEnd[s] = uint32_t(blocks.size());
        }
        VAI_ASSERT(spatial == 7u);

        // clang-format off
        input("in0") - stem - blocks[0];
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - bn2 - flat - fc - bn3 - output("out0");
        // clang-format on

        if (rt.debug)
        {
            // clang-format off
            stem - output("stem");
            for (uint32_t s = 0; s < 4; ++s)
                blocks[stageEnd[s] - 1] - output("layer" + std::to_string(s + 1));
            // clang-format on
        }
        // The embedding goes to the host as fp32, whatever oDefaultDtype is.
        bn3.setODtype(vai::Dtype::Fp32, dtypeKey());
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// GenNet - the generator: a target face crop and an identity in, the swapped face out
// Inputs: in0    [B, 3, 224, 224]  RGB / 255 (no normalisation)
//         latent [512]             the L2-normalised netArc embedding of the source
// Output: out0   [B, 3, 224, 224]  RGB in [0, 1]: (tanh + 1) / 2
// debug : first, down1 .. down3, block0 .. block8, up3 .. up1
/////////////////////////////////////////////////////////////////////////////////////////
struct GenNet : public vai::NeuralNet
{
    ModelConfig cfg;

    vai::node::Identity latent;
    group::ReflectConv first;
    vai::node::Convolution down1, down2, down3;
    std::vector<group::AdainBlock> blocks;
    group::UpBlock up3, up2, up1;
    group::ReflectConv last;
    vai::node::EleAffine toUnit;   // (x + 1) / 2

    static vai::node::Convolution::Config down(uint32_t cin, uint32_t cout)
    {
        return {
            .inChannels = cin, .outChannels = cout, .kernelSize = 3u, .stride = 2u, .actType = vai::ActType::Relu
        };
    }

    GenNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& cfg = {}, const RuntimeConfig& rt = {})
    : NeuralNet(netCfg)
    , cfg(cfg)
    , first(3u, 64u, 7u, vai::ActType::Relu)
    , down1(down(64u, 128u))
    , down2(down(128u, 256u))
    , down3(down(256u, 512u))
    , up3(512u, 256u)
    , up2(256u, 128u)
    , up1(128u, 64u)
    , last(64u, 3u, 7u, vai::ActType::Tanh)
    , toUnit({})
    {
        VAI_ASSERT(cfg.genInput == 224u);
        blocks.reserve(cfg.genBlocks);
        for (uint32_t i = 0; i < cfg.genBlocks; ++i)
            blocks.emplace_back(512u, cfg.latentDim);

        // clang-format off
        input("in0") - first - down1 - down2 - down3 - blocks[0];
        for (size_t i = 1; i < blocks.size(); ++i)
            blocks[i - 1] - blocks[i];
        blocks.back() - up3 - up2 - up1 - last - toUnit - output("out0");
        input("latent") - latent;
        for (auto& b : blocks)
            latent - "latent"/b;
        // clang-format on

        if (rt.debug)
        {
            // clang-format off
            first - output("first");
            down1 - output("down1");
            down2 - output("down2");
            down3 - output("down3");
            for (size_t i = 0; i < blocks.size(); ++i)
                blocks[i] - output("block" + std::to_string(i));
            up3 - output("up3");
            up2 - output("up2");
            up1 - output("up1");
            // clang-format on
        }
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ScrfdNet - SCRFD-10G with 5 landmarks
// Input : in0 [B, 3, S, S]  RGB, (x - 127.5) / 128, S a multiple of 32 (640)
// Outputs: cls8 / reg8 / kps8, cls16 / ..., cls32 / ...  (ScrfdHead's maps, FP32;
//          processing.h's scrfdDecode turns them into faces)
// debug : c8, c16, c32 (backbone), p8, p16, p32 (neck)
/////////////////////////////////////////////////////////////////////////////////////////
struct ScrfdNet : public vai::NeuralNet
{
    group::ScrfdBackbone backbone;
    group::ScrfdNeck neck;
    std::array<group::ScrfdHead, 3> heads;

    ScrfdNet(const vai::NeuralNetConfig& netCfg, const RuntimeConfig& rt = {})
    : NeuralNet(netCfg)
    {
        constexpr const char* strides[] = { "8", "16", "32" };
        // clang-format off
        input("in0") - backbone;
        backbone/"c8" - "c8"/neck;
        backbone/"c16" - "c16"/neck;
        backbone/"c32" - "c32"/neck;
        // clang-format on
        for (size_t i = 0; i < 3; ++i)
        {
            const std::string s = strides[i];
            // clang-format off
            neck/("p" + s) - heads[i];
            heads[i]/"cls" - output("cls" + s);
            heads[i]/"reg" - output("reg" + s);
            heads[i]/"kps" - output("kps" + s);
            // clang-format on
            for (vai::node::Convolution* c : { &heads[i].cls, &heads[i].reg, &heads[i].kps })
                c->setODtype(vai::Dtype::Fp32, dtypeKey());
        }
        if (rt.debug)
        {
            for (const char* s : strides)
            {
                // clang-format off
                backbone/(std::string("c") + s) - output(std::string("c") + s);
                neck/(std::string("p") + s) - output(std::string("p") + s);
                // clang-format on
            }
        }
    }
};


}   // namespace model::experimental::faceswap

#endif   // EXPERIMENTAL_FACESWAP_NET_H
