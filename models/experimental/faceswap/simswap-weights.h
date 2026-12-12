/*=============================================================================
  Written by   (contributor)
  Checkpoint   SimSwap's release 1.0 (github.com/neuralchen/SimSwap, CC BY-NC 4.0):
                 download   checkpoints.zip -> people/latest_net_G.pth
                            arcface_checkpoint.tar
                              -> data/ckpts/faceswap/downloads/simswap/
                 convert    convert-checkpoint.py (bit for bit, FP32, SimSwap's keys)
                              -> data/ckpts/faceswap/simswap/generator/model.safetensors
                              -> data/ckpts/faceswap/simswap/netarc/model.safetensors
  Loading      Weights load at the net's wDefaultDtype. Each BatchNorm (eps 1e-5, as
               the pickled netArc's and fs_networks' nn.BatchNorm2d) becomes a scale and
               a shift computed in FP32: folded into the convolution before it, or an
               EleAffine where a zero-padded convolution follows (IRBlock's bn0).
               Each ApplyStyle Linear (D -> 2C) is split in two Linears; the scale's
               bias gets the + 1.
=============================================================================*/

#ifndef EXPERIMENTAL_FACESWAP_SIMSWAP_WEIGHTS_H
#define EXPERIMENTAL_FACESWAP_SIMSWAP_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <cmath>
#include <string>
#include <vector>


namespace model::experimental::faceswap::simswap {

class Loader
{
    const vai::Checkpoint& ckpt_;
    vai::Dtype wDt_;

public:
    Loader(const vai::Checkpoint& ckpt, vai::Dtype wDt)
    : ckpt_(ckpt)
    , wDt_(wDt)
    {
    }

    std::vector<float> floats(const std::string& key) const
    {
        const vai::Tensor t(ckpt_[key], vai::Dtype::Fp32);
        const float* p = static_cast<const float*>(t.hostData());
        return { p, p + t.numElements() };
    }

    vai::Tensor tensor(const std::string& key) const { return vai::Tensor(ckpt_[key], wDt_); }

    vai::Tensor make(std::vector<float> values, std::vector<uint32_t> shape) const
    {
        return vai::Tensor(shape, wDt_).setFloats(std::move(values));
    }

    // BatchNorm `bn` as y = scale * x + shift; `bias` (a conv's own) is folded in first.
    void batchNorm(
        const std::string& bn, std::vector<float>& scale, std::vector<float>& shift,
        const std::vector<float>* bias = nullptr) const
    {
        constexpr float eps = 1e-5f;
        const auto g = floats(bn + ".weight"), b = floats(bn + ".bias");
        const auto mean = floats(bn + ".running_mean"), var = floats(bn + ".running_var");
        scale.resize(g.size());
        shift.resize(g.size());
        for (size_t c = 0; c < g.size(); ++c)
        {
            scale[c] = g[c] / std::sqrt(var[c] + eps);
            shift[c] = b[c] + ((bias ? (*bias)[c] : 0.0f) - mean[c]) * scale[c];
        }
    }

    // A convolution and the BatchNorm after it: scale and bias fold the BN (and the conv's bias).
    void convBn(vai::node::Convolution& conv, const std::string& convKey, const std::string& bn, bool hasBias) const
    {
        conv["weight"] = tensor(convKey + ".weight");
        std::vector<float> scale, shift, bias;
        if (hasBias)
            bias = floats(convKey + ".bias");
        batchNorm(bn, scale, shift, hasBias ? &bias : nullptr);
        const uint32_t n = uint32_t(scale.size());
        conv["scale"] = make(std::move(scale), { n });
        conv["bias"] = make(std::move(shift), { n });
    }

    void conv(vai::node::Convolution& conv, const std::string& key) const
    {
        conv["weight"] = tensor(key + ".weight");
        conv["bias"] = tensor(key + ".bias");
    }

    // A BatchNorm as an EleAffine over [C, 1, 1] (spatial) or [C].
    void bnAffine(vai::node::EleAffine& aff, const std::string& bn, bool spatial) const
    {
        std::vector<float> scale, shift;
        batchNorm(bn, scale, shift);
        const uint32_t n = uint32_t(scale.size());
        const std::vector<uint32_t> shape = spatial ? std::vector<uint32_t>{ n, 1u, 1u } : std::vector<uint32_t>{ n };
        aff["scale"] = make(std::move(scale), shape);
        aff["shift"] = make(std::move(shift), shape);
    }

    void linear(vai::node::Linear& fc, const std::string& key) const
    {
        fc["weight"] = tensor(key + ".weight");
        fc["bias"] = tensor(key + ".bias");
    }

    // ApplyStyle's Linear [2C, D]: rows [0, C) are the scale's (bias + 1), [C, 2C) the shift's.
    void style(vai::node::Linear& scale, vai::node::Linear& shift, const std::string& key) const
    {
        const vai::SafetensorRef w = ckpt_[key + ".weight"];
        const std::vector<float> b = floats(key + ".bias");
        const uint32_t C = uint32_t(b.size() / 2);
        scale["weight"] = vai::slice(w, 0u, C, wDt_);
        shift["weight"] = vai::slice(w, C, 2u * C, wDt_);
        std::vector<float> bs(b.begin(), b.begin() + C), bt(b.begin() + C, b.end());
        for (float& v : bs)
            v += 1.0f;
        scale["bias"] = make(std::move(bs), { C });
        shift["bias"] = make(std::move(bt), { C });
    }

    void prelu(vai::node::PReLU& p, const std::string& key) const { p["weight"] = tensor(key + ".weight"); }
};


inline void loadArc(ArcNet& net, const vai::Checkpoint& ckpt)
{
    const Loader l(ckpt, net.config().wDefaultDtype);
    l.convBn(net.stem.conv, "conv1", "bn1", false);
    l.prelu(net.stem.prelu, "prelu");

    uint32_t b = 0;
    for (uint32_t s = 0; s < 4; ++s)
        for (uint32_t i = 0; i < net.cfg.arcLayers[s]; ++i, ++b)
        {
            group::IrBlock& blk = net.blocks[b];
            const std::string p = "layer" + std::to_string(s + 1) + "." + std::to_string(i);
            l.bnAffine(blk.bn0, p + ".bn0", true);
            l.convBn(blk.conv1, p + ".conv1", p + ".bn1", false);
            l.prelu(blk.prelu1, p + ".prelu");
            l.convBn(blk.conv2, p + ".conv2", p + ".bn2", false);
            l.linear(blk.se.fc1, p + ".se.fc.0");
            l.prelu(blk.se.prelu, p + ".se.fc.1");
            l.linear(blk.se.fc2, p + ".se.fc.2");
            if (blk.downsample)
                l.convBn(*blk.downsample, p + ".downsample.0", p + ".downsample.1", false);
            l.prelu(blk.prelu2, p + ".prelu");
        }

    l.bnAffine(net.bn2, "bn2", true);
    l.linear(net.fc, "fc");
    l.bnAffine(net.bn3, "bn3", false);
}


inline void loadGen(GenNet& net, const vai::Checkpoint& ckpt)
{
    const Loader l(ckpt, net.config().wDefaultDtype);
    l.convBn(net.first.conv, "first_layer.1", "first_layer.2", true);
    l.convBn(net.down1, "down1.0", "down1.1", true);
    l.convBn(net.down2, "down2.0", "down2.1", true);
    l.convBn(net.down3, "down3.0", "down3.1", true);
    for (size_t i = 0; i < net.blocks.size(); ++i)
    {
        group::AdainBlock& blk = net.blocks[i];
        const std::string p = "BottleNeck." + std::to_string(i);
        l.conv(blk.conv1.conv, p + ".conv1.1");
        l.style(blk.scale1, blk.shift1, p + ".style1.linear");
        l.conv(blk.conv2.conv, p + ".conv2.1");
        l.style(blk.scale2, blk.shift2, p + ".style2.linear");
    }
    l.convBn(net.up3.conv, "up3.1", "up3.2", true);
    l.convBn(net.up2.conv, "up2.1", "up2.2", true);
    l.convBn(net.up1.conv, "up1.1", "up1.2", true);
    l.conv(net.last.conv, "last_layer.1");
    net.toUnit["scale"] = l.make({ 0.5f }, { 1u });
    net.toUnit["shift"] = l.make({ 0.5f }, { 1u });
}

}   // namespace model::experimental::faceswap::simswap

template <>
inline void loadWeights<"simswap", model::experimental::faceswap::ArcNet>(model::experimental::faceswap::ArcNet& net)
{
    model::experimental::faceswap::simswap::loadArc(
        net, vai::Checkpoint(VAI_DATA_DIR "/ckpts/faceswap/simswap/netarc"));
}

template <>
inline void loadWeights<"simswap", model::experimental::faceswap::GenNet>(model::experimental::faceswap::GenNet& net)
{
    model::experimental::faceswap::simswap::loadGen(
        net, vai::Checkpoint(VAI_DATA_DIR "/ckpts/faceswap/simswap/generator"));
}

#endif   // EXPERIMENTAL_FACESWAP_SIMSWAP_WEIGHTS_H
