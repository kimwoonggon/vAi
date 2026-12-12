/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/campplus/<model>/model.safetensors, which
               campplus-weights-convertor.py copies out of an official 3D-Speaker
               checkpoint (ModelScope, Apache-2.0) under its PyTorch names, FP32.
               The loader folds the BatchNorms (inference statistics, eps 1e-5):
               one after a 2-D convolution into its scale and bias, one after a
               projection into its weight and bias, one ahead of a ReLU into an
               EleAffine. The TDNN layer's stays an EleAffine (see below).
=============================================================================*/

#ifndef EXPERIMENTAL_CAMPPLUS_CAMPPLUS_WEIGHTS_H
#define EXPERIMENTAL_CAMPPLUS_CAMPPLUS_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::campplus {

namespace detail {

inline std::vector<float> floats(const vai::Checkpoint& ckpt, const std::string& key)
{
    const vai::SafetensorRef ref = ckpt[key];
    if (ref.getDataType() != "F32")
        throw std::runtime_error("campplus: " + key + " is " + ref.getDataType() + ", not F32");
    std::vector<float> v(ref.byteSize() / sizeof(float));
    ref.readInto(v.data());
    return v;
}

// A BatchNorm's inference affine: y = scale * x + shift.
struct Affine
{
    std::vector<float> scale, shift;
};

inline Affine batchNorm(const vai::Checkpoint& ckpt, const std::string& prefix, bool affine = true)
{
    const std::vector<float> mean = floats(ckpt, prefix + "running_mean");
    const std::vector<float> var = floats(ckpt, prefix + "running_var");
    Affine a{ std::vector<float>(mean.size()), std::vector<float>(mean.size()) };
    const std::vector<float> gamma = affine ? floats(ckpt, prefix + "weight") : std::vector<float>(mean.size(), 1.0f);
    const std::vector<float> beta = affine ? floats(ckpt, prefix + "bias") : std::vector<float>(mean.size(), 0.0f);
    for (size_t c = 0; c < mean.size(); ++c)
    {
        a.scale[c] = float(double(gamma[c]) / std::sqrt(double(var[c]) + ModelConfig::bnEps));
        a.shift[c] = float(double(beta[c]) - double(mean[c]) * a.scale[c]);
    }
    return a;
}

inline vai::Tensor tensor(std::vector<uint32_t> shape, const std::vector<float>& v, vai::Dtype dt)
{
    return vai::Tensor(std::move(shape), dt).setFloats(v);
}

// A convolution followed by its BatchNorm, the BN as the node's scale and bias.
inline void convBn(vai::node::Convolution& conv, const vai::Checkpoint& ckpt, const std::string& weight,
                   const std::string& bn, vai::Dtype dt)
{
    const vai::SafetensorRef w = ckpt[weight];
    conv["weight"] = vai::Tensor(w, dt);
    const Affine a = batchNorm(ckpt, bn);
    const uint32_t c = uint32_t(a.scale.size());
    conv["scale"] = tensor({ c }, a.scale, dt);
    conv["bias"] = tensor({ c }, a.shift, dt);
}

// A projection (weight [out, in, 1] or [out, in, k]) with a BatchNorm on its output folded
// into the weight's rows and a bias.
inline std::pair<std::vector<float>, std::vector<float>> foldRows(const std::vector<float>& w, const Affine& a)
{
    const size_t rows = a.scale.size(), cols = w.size() / rows;
    std::vector<float> out(w.size());
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < cols; ++i)
            out[r * cols + i] = w[r * cols + i] * a.scale[r];
    return { out, a.shift };
}

inline void preBn(vai::node::EleAffine& node, const vai::Checkpoint& ckpt, const std::string& bn, vai::Dtype dt)
{
    const Affine a = batchNorm(ckpt, bn);
    const uint32_t c = uint32_t(a.scale.size());
    node["scale"] = tensor({ c }, a.scale, dt);
    node["shift"] = tensor({ c }, a.shift, dt);
}

inline void resBlock(ResBlock& block, const vai::Checkpoint& ckpt, const std::string& p, vai::Dtype dt)
{
    convBn(block.conv1, ckpt, p + "conv1.weight", p + "bn1.", dt);
    convBn(block.conv2, ckpt, p + "conv2.weight", p + "bn2.", dt);
    if (block.shortcut)
        convBn(*block.shortcut, ckpt, p + "shortcut.0.weight", p + "shortcut.1.", dt);
}

}   // namespace detail

inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    using namespace detail;
    using Cfg = ModelConfig;
    const vai::Dtype dt = net.config().wDefaultDtype;

    convBn(net.head.conv1, ckpt, "head.conv1.weight", "head.bn1.", dt);
    resBlock(net.head.layer1a, ckpt, "head.layer1.0.", dt);
    resBlock(net.head.layer1b, ckpt, "head.layer1.1.", dt);
    resBlock(net.head.layer2a, ckpt, "head.layer2.0.", dt);
    resBlock(net.head.layer2b, ckpt, "head.layer2.1.", dt);
    convBn(net.head.conv2, ckpt, "head.conv2.weight", "head.bn2.", dt);

    // The TDNN layer's BatchNorm stays a separate affine. Its scale is 0.002-0.025, and
    // folded into the weights it would push an eighth of them under FP16's normal range,
    // where vAi's conversion flushes them to zero: a bias the BN's large mean subtraction
    // amplifies (embedding cosine 0.9995 instead of 0.99999 in FP16).
    net.xvec.tdnn["weight"] = vai::Tensor(ckpt["xvector.tdnn.linear.weight"], dt);
    preBn(net.xvec.tdnnBn, ckpt, "xvector.tdnn.nonlinear.batchnorm.", dt);

    for (size_t blk = 0; blk < 3; ++blk)
    {
        const uint32_t in = Cfg::blockIn(blk);
        for (size_t l = 0; l < net.xvec.blocks[blk].size(); ++l)
        {
            CamLayer& layer = net.xvec.blocks[blk][l];
            const uint32_t cin = in + uint32_t(l) * Cfg::growth;
            const std::string p = "xvector.block" + std::to_string(blk + 1) + ".tdnnd" + std::to_string(l + 1) + ".";
            preBn(layer.bn, ckpt, p + "nonlinear1.batchnorm.", dt);
            auto [w, b] = foldRows(floats(ckpt, p + "linear1.weight"), batchNorm(ckpt, p + "nonlinear2.batchnorm."));
            layer.bottleneck["weight"] = tensor({ Cfg::bottleneck, cin }, w, dt);
            layer.bottleneck["bias"] = tensor({ Cfg::bottleneck }, b, dt);
            layer.local["weight"] = vai::Tensor(ckpt[p + "cam_layer.linear_local.weight"], dt);
            const uint32_t hidden = Cfg::bottleneck / Cfg::camReduction;
            layer.mask1["weight"] = vai::Tensor(ckpt[p + "cam_layer.linear1.weight"], dt).reshape({ hidden, Cfg::bottleneck });
            layer.mask1["bias"] = vai::Tensor(ckpt[p + "cam_layer.linear1.bias"], dt);
            layer.mask2["weight"] = vai::Tensor(ckpt[p + "cam_layer.linear2.weight"], dt).reshape({ Cfg::growth, hidden });
            layer.mask2["bias"] = vai::Tensor(ckpt[p + "cam_layer.linear2.bias"], dt);
        }
        const uint32_t c = in + Cfg::blocks[blk].layers * Cfg::growth;
        const std::string p = "xvector.transit" + std::to_string(blk + 1) + ".";
        preBn(net.xvec.transits[blk].bn, ckpt, p + "nonlinear.batchnorm.", dt);
        net.xvec.transits[blk].proj["weight"] = vai::Tensor(ckpt[p + "linear.weight"], dt).reshape({ c / 2, c });
    }

    preBn(net.xvec.outBn, ckpt, "xvector.out_nonlinear.batchnorm.", dt);
    auto [w, b] = foldRows(floats(ckpt, "xvector.dense.linear.weight"),
                           batchNorm(ckpt, "xvector.dense.nonlinear.batchnorm.", false));
    net.xvec.dense["weight"] = tensor({ Cfg::embedding, 2 * Cfg::frames }, w, dt);
    net.xvec.dense["bias"] = tensor({ Cfg::embedding }, b, dt);
}

}   // namespace model::experimental::campplus

#endif   // EXPERIMENTAL_CAMPPLUS_CAMPPLUS_WEIGHTS_H
