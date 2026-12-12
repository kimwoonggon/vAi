/*=============================================================================
  Written by   (contributor)
  Checkpoint   insightface v0.7's antelopev2.zip (non-commercial research only):
                 download   github.com/deepinsight/insightface/releases/tag/v0.7
                              -> data/ckpts/faceswap/downloads/insightface/antelopev2/
                                 scrfd_10g_bnkps.onnx
                 convert    convert-checkpoint.py (bit for bit, FP32): the 58
                            convolutions in ONNX graph order as conv<i>.weight /
                            .bias, the head's scales as scale<j>
                              -> data/ckpts/faceswap/insightface/scrfd/model.safetensors
  Loading      The graph's BatchNorms are folded already. Each stride's box
               regression is multiplied by its scale (ONNX Mul): the reg conv's
               per-channel scale, its bias times the scale.
=============================================================================*/

#ifndef EXPERIMENTAL_FACESWAP_INSIGHTFACE_WEIGHTS_H
#define EXPERIMENTAL_FACESWAP_INSIGHTFACE_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <string>
#include <vector>


namespace model::experimental::faceswap::insightface {

inline void loadScrfd(ScrfdNet& net, const vai::Checkpoint& ckpt)
{
    const vai::Dtype wDt = net.config().wDefaultDtype;
    auto floats = [&](const std::string& key) {
        const vai::Tensor t(ckpt[key], vai::Dtype::Fp32);
        const float* p = static_cast<const float*>(t.hostData());
        return std::vector<float>(p, p + t.numElements());
    };
    uint32_t next = 0;   // the next conv in graph order
    auto conv = [&](vai::node::Convolution& c) {
        const std::string k = "conv" + std::to_string(next++);
        c["weight"] = vai::Tensor(ckpt[k + ".weight"], wDt);
        c["bias"] = vai::Tensor(ckpt[k + ".bias"], wDt);
    };

    auto& bb = net.backbone;
    conv(bb.stem0);
    conv(bb.stem1);
    conv(bb.stem2);
    for (auto& b : bb.blocks)
    {
        conv(b.conv1);
        conv(b.conv2);
        if (b.shortcut)
            conv(*b.shortcut);
    }
    auto& nk = net.neck;
    for (vai::node::Convolution* c :
         { &nk.lat0, &nk.lat1, &nk.lat2, &nk.fpn0, &nk.fpn1, &nk.fpn2, &nk.down0, &nk.down1, &nk.pafpn0, &nk.pafpn1 })
        conv(*c);
    for (uint32_t i = 0; i < 3; ++i)
    {
        auto& h = net.heads[i];
        conv(h.conv0);
        conv(h.conv1);
        conv(h.conv2);
        conv(h.cls);
        const std::string k = "conv" + std::to_string(next++);
        const float s = floats("scale" + std::to_string(i))[0];
        std::vector<float> bias = floats(k + ".bias");
        for (float& v : bias)
            v *= s;
        const uint32_t n = uint32_t(bias.size());
        h.reg["weight"] = vai::Tensor(ckpt[k + ".weight"], wDt);
        h.reg["scale"] = vai::Tensor(std::vector<uint32_t>{ n }, wDt).setFloats(std::vector<float>(n, s));
        h.reg["bias"] = vai::Tensor(std::vector<uint32_t>{ n }, wDt).setFloats(std::move(bias));
        conv(h.kps);
    }
    VAI_ASSERT(next == 58u);
}

}   // namespace model::experimental::faceswap::insightface

template <>
inline void loadWeights<"insightface", model::experimental::faceswap::ScrfdNet>(
    model::experimental::faceswap::ScrfdNet& net)
{
    model::experimental::faceswap::insightface::loadScrfd(
        net, vai::Checkpoint(VAI_DATA_DIR "/ckpts/faceswap/insightface/scrfd"));
}

#endif   // EXPERIMENTAL_FACESWAP_INSIGHTFACE_WEIGHTS_H
