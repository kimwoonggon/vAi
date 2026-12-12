/*=============================================================================
  Written by   (contributor)
  Model        CAM++ (3D-Speaker, Apache-2.0): a speaker embedding, 192 values
               per clip, from 80-bin log-mel filterbank frames.
=============================================================================*/

#ifndef EXPERIMENTAL_CAMPPLUS_NET_H
#define EXPERIMENTAL_CAMPPLUS_NET_H

#include "vai/engine/neural-net.h"
#include "vai/nodes/activation.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/conv1d.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/ele-affine.h"
#include "vai/nodes/identity.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/mean-std.h"
#include "vai/nodes/mul.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/segment-mean.h"
#include "vai/nodes/slice.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include <deque>
#include <optional>
#include <string>


namespace model::experimental::campplus {


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - 3D-Speaker's CAMPPlus as both official checkpoints configure it
//
// FCM, the front: 2-D convolutions over [32, 80 bins, T frames]. Three of them stride 2
// along the bins only (80 -> 40 -> 20 -> 10); time keeps every frame. Flattened to
// [320, T]. The x-vector part: a k5 stride-2 TDNN layer to [128, T2], three densely
// connected blocks of CAM layers (12, 24, 16 layers adding 32 channels each, the last
// two dilated 2), each followed by a transit layer halving the channels (512 at the
// end), statistics pooling (mean and std, 1024) and a dense layer to the embedding.
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    static constexpr uint32_t bins = 80;
    static constexpr uint32_t fcmChannels = 32;
    static constexpr uint32_t fcmOut = fcmChannels * (bins / 8);   // 320
    static constexpr uint32_t tdnnChannels = 128;
    static constexpr uint32_t growth = 32;            // channels each CAM layer adds
    static constexpr uint32_t bottleneck = 128;       // bn_size 4 x growth
    static constexpr uint32_t camReduction = 2;       // the mask's hidden layer: bottleneck / 2
    static constexpr uint32_t camSegment = 100;       // frames per segment of the mask's context
    static constexpr uint32_t embedding = 192;
    static constexpr float bnEps = 1e-5f;

    struct Block
    {
        uint32_t layers, dilation;
    };
    static constexpr std::array<Block, 3> blocks = { { { 12, 1 }, { 24, 2 }, { 16, 2 } } };

    // the channels entering block i (after the previous transit)
    static constexpr uint32_t blockIn(size_t i)
    {
        uint32_t c = tdnnChannels;
        for (size_t b = 0; b < i; ++b)
            c = (c + blocks[b].layers * growth) / 2;
        return c;
    }
    static constexpr uint32_t frames = 512;   // blockIn(3), checked below
};
static_assert(ModelConfig::blockIn(3) == ModelConfig::frames);


// A tensor's values as floats, downloaded if they are on the GPU.
inline std::vector<float> toFloats(vai::Tensor tensor)
{
    const size_t n = tensor.numElements();
    if (tensor.dtype() == vai::Dtype::Fp32)
    {
        const float* values = tensor.getData<float>();
        return { values, values + n };
    }
    if (tensor.dtype() != vai::Dtype::Fp16)
        throw std::invalid_argument("toFloats: FP32 or FP16 only");
    const uint16_t* halves = tensor.getData<uint16_t>();
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
    {
        const uint32_t exponent = (halves[i] >> 10) & 31;
        const uint32_t mantissa = halves[i] & 1023;
        float value;
        if (exponent == 31)
            value = mantissa ? NAN : INFINITY;
        else if (exponent == 0)
            value = std::ldexp(float(mantissa), -24);
        else
            value = std::ldexp(float(mantissa + 1024), int(exponent) - 25);
        out[i] = halves[i] >> 15 ? -value : value;
    }
    return out;
}


// Every other row of [C, H, W]: a stride (2, 1) taken after a stride-1 convolution.
// With odd kernels and their symmetric padding, row h of the strided output is row 2h
// of the unstrided one, so the two agree exactly.
struct EvenRows : public vai::NodeGroup
{
    vai::node::Reshape pairs;   // [C, H, W] -> [C, H / 2, 2, W]
    vai::node::Slice first;     // [C, H / 2, 1, W]
    vai::node::Reshape merge;   // [C, H / 2, W]

    EvenRows(uint32_t channels, uint32_t rows)
    : pairs({ int64_t(channels), int64_t(rows / 2), 2, -1 })
    , first({ .axis = 2, .start = 0, .count = 1 })
    , merge({ int64_t(channels), int64_t(rows / 2), -1 })
    {
        pairs - first - merge;
        defineSlot("in0", pairs.slot("in0"));
        defineSlot("out0", merge.slot("out0"));
    }
};


// FCM's BasicResBlock on [32, rows, Tb]: conv-BN-ReLU, conv-BN, + shortcut, ReLU. With
// stride 2, the first convolution and the shortcut keep the even rows. The head runs on a
// bucketed length Tb >= T (HeadNet): every 3x3 convolution's input has its frames >= T set
// to zero (inMask, [Tb] of 1 and 0), which is the convolution's own zero padding at T, so
// frames < T are those of the unpadded network.
struct ResBlock : public vai::NodeGroup
{
    using Cfg = ModelConfig;
    vai::node::Identity entry, maskFan;
    vai::node::Convolution conv1, conv2;
    vai::node::EleAffine mask1, maskOut;
    std::optional<EvenRows> down, shortDown;
    std::optional<vai::node::Convolution> shortcut;

    ResBlock(uint32_t rows, bool stride2)
    : conv1({ .inChannels = Cfg::fcmChannels, .outChannels = Cfg::fcmChannels, .kernelSize = 3, .stride = 1,
              .actType = vai::ActType::Relu })
    , conv2({ .inChannels = Cfg::fcmChannels, .outChannels = Cfg::fcmChannels, .kernelSize = 3, .stride = 1,
              .acceptResidual = true, .residualOrder = vai::ResidualOrder::BeforeActivation,
              .actType = vai::ActType::Relu })
    , mask1({ .scaleAsInput = true })
    , maskOut({ .scaleAsInput = true })
    {
        if (stride2)
        {
            down.emplace(Cfg::fcmChannels, rows);
            shortDown.emplace(Cfg::fcmChannels, rows);
            shortcut.emplace(vai::node::Convolution::Config{
                .inChannels = Cfg::fcmChannels, .outChannels = Cfg::fcmChannels, .kernelSize = 1, .stride = 1 });
            entry - conv1 - *down - mask1 - conv2 - maskOut;
            entry - *shortDown - *shortcut - "residual"/conv2;
        }
        else
        {
            entry - conv1 - mask1 - conv2 - maskOut;
            entry - "residual"/conv2;
        }
        maskFan - "scale"/mask1;
        maskFan - "scale"/maskOut;
        defineSlot("in0", entry.slot("in0"));
        defineSlot("inMask", maskFan.slot("in0"));
        defineSlot("out0", maskOut.slot("out0"));
    }
};


// One CAM dense TDNN layer on [T, C] (channels last): BN-ReLU, a 1x1 to the bottleneck
// (its BN-ReLU folded in), then the context-aware masked k3 convolution, appended to
// the input as 32 new channels.
//   y = conv_k3(h) * sigmoid(W2 relu(W1 (mean_T(h) + segmean_100(h)) + b1) + b2)
struct CamLayer : public vai::NodeGroup
{
    using Cfg = ModelConfig;
    vai::node::Identity entry;
    vai::node::EleAffine bn;          // nonlinear1's BatchNorm
    vai::node::Activation relu;
    vai::node::Linear bottleneck;     // linear1, nonlinear2 folded, ReLU
    vai::node::Permute toCT, toTC;
    vai::node::Conv1d local;          // cam_layer.linear_local
    vai::node::SegmentMean context;
    vai::node::Linear mask1, mask2;   // cam_layer.linear1 (ReLU), linear2 (sigmoid)
    vai::node::Mul masked;
    vai::node::Concat append;

    CamLayer(uint32_t inChannels, uint32_t dilation)
    : bn({})
    , relu({ .actType = vai::ActType::Relu })
    , bottleneck({ .inDim = inChannels, .outDim = Cfg::bottleneck, .actType = vai::ActType::Relu })
    , toCT({ 1, 0 }, {})
    , toTC({ 1, 0 }, {})
    , local({ .inChannels = Cfg::bottleneck, .outChannels = Cfg::growth, .kernelSize = 3, .dilation = dilation,
              .padLeft = dilation, .padRight = dilation })
    , context({ .segment = Cfg::camSegment, .plusWhole = true })
    , mask1({ .inDim = Cfg::bottleneck, .outDim = Cfg::bottleneck / Cfg::camReduction, .actType = vai::ActType::Relu })
    , mask2({ .inDim = Cfg::bottleneck / Cfg::camReduction, .outDim = Cfg::growth, .actType = vai::ActType::Sigmoid })
    , append({ .axis = -1 })
    {
        // clang-format off
        entry - bn - relu - bottleneck - toCT - local - toTC - masked;
        bottleneck - context - mask1 - mask2 - "in1"/masked;
        entry - append;
        masked - "in1"/append;
        // clang-format on
        defineSlot("in0", entry.slot("in0"));
        defineSlot("out0", append.slot("out0"));
    }
};


// A transit layer, or the last BN-ReLU (no projection): BN-ReLU on [T, C], then a 1x1.
struct Transit : public vai::NodeGroup
{
    vai::node::EleAffine bn;
    vai::node::Activation relu;
    vai::node::Linear proj;

    Transit(uint32_t inChannels)
    : bn({})
    , relu({ .actType = vai::ActType::Relu })
    , proj({ .inDim = inChannels, .outDim = inChannels / 2 })
    {
        bn - relu - proj;
        defineSlot("in0", bn.slot("in0"));
        defineSlot("out0", proj.slot("out0"));
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - one clip per call, in two vAi nets with the filterbank's length T in between.
//
//   HeadNet: FCM on [1, 80, Tb], Tb = bucket(T) (a few fixed lengths), the frames >= T
//            masked to zero before every 3x3 convolution -> outHead [320, Tb]. Its 2-D
//            convolutions specialize their pipelines on the spatial size, so on Xclipse
//            each new length cost ~0.7 s of pipeline creation (6 x ~120 ms); with buckets
//            a length costs that once per bucket, and only the bucket's first clip.
//   XvectorNet: the rest on [320, T] (the head's first T frames): outEmbedding [1, 192].
//
//   stages, for --verify: outHead [320, T], outTdnn [T2, 128], outBlock1..3 [T2, C],
//   outFrames [T2, 512], outStats [1, 1024];  T2 = (T - 1) / 2 + 1
/////////////////////////////////////////////////////////////////////////////////////////
struct HeadNet : public vai::NeuralNet
{
    using Cfg = ModelConfig;

    vai::node::Identity maskFan;
    vai::node::Convolution conv1;
    vai::node::EleAffine mask1;
    ResBlock layer1a, layer1b, layer2a, layer2b;
    vai::node::Convolution conv2;
    EvenRows conv2Down;
    vai::node::Reshape flatten;   // [32, 10, Tb] -> [320, Tb]

    explicit HeadNet(const vai::NeuralNetConfig& netCfg)
    : NeuralNet(netCfg)
    , conv1({ .inChannels = 1, .outChannels = Cfg::fcmChannels, .kernelSize = 3, .stride = 1,
              .actType = vai::ActType::Relu })
    , mask1({ .scaleAsInput = true })
    , layer1a(Cfg::bins, true)
    , layer1b(Cfg::bins / 2, false)
    , layer2a(Cfg::bins / 2, true)
    , layer2b(Cfg::bins / 4, false)
    , conv2({ .inChannels = Cfg::fcmChannels, .outChannels = Cfg::fcmChannels, .kernelSize = 3, .stride = 1,
              .actType = vai::ActType::Relu })
    , conv2Down(Cfg::fcmChannels, Cfg::bins / 4)
    , flatten({ int64_t(Cfg::fcmOut), -1 })
    {
        // clang-format off
        input("inFbank") - conv1 - mask1 - layer1a - layer1b - layer2a - layer2b - conv2 - conv2Down - flatten
            - output("outHead");
        input("inMask") - maskFan - "scale"/mask1;
        maskFan - "inMask"/layer1a;
        maskFan - "inMask"/layer1b;
        maskFan - "inMask"/layer2a;
        maskFan - "inMask"/layer2b;
        // clang-format on
    }
};

struct XvectorNet : public vai::NeuralNet
{
    using Cfg = ModelConfig;

    vai::node::Conv1d tdnn;
    vai::node::Permute toTC;
    vai::node::EleAffine tdnnBn;   // its BatchNorm, after the permute (see campplus-weights.h)
    vai::node::Activation tdnnRelu;
    std::array<std::deque<CamLayer>, 3> blocks;
    std::deque<Transit> transits;
    vai::node::EleAffine outBn;
    vai::node::Activation outRelu;
    vai::node::MeanStd stats;
    vai::node::Reshape statsRow;   // [1024] -> [1, 1024]
    vai::node::Linear dense;       // its affine-free BatchNorm folded in

    explicit XvectorNet(const vai::NeuralNetConfig& netCfg)
    : NeuralNet(netCfg)
    , tdnn({ .inChannels = Cfg::fcmOut, .outChannels = Cfg::tdnnChannels, .kernelSize = 5, .stride = 2,
             .padLeft = 2, .padRight = 2 })
    , toTC({ 1, 0 }, {})
    , tdnnBn({})
    , tdnnRelu({ .actType = vai::ActType::Relu })
    , outBn({})
    , outRelu({ .actType = vai::ActType::Relu })
    , statsRow({ 1, -1 })
    , dense({ .inDim = 2 * Cfg::frames, .outDim = Cfg::embedding })
    {
        for (size_t b = 0; b < 3; ++b)
        {
            const uint32_t in = Cfg::blockIn(b);
            for (uint32_t l = 0; l < Cfg::blocks[b].layers; ++l)
                blocks[b].emplace_back(in + l * Cfg::growth, Cfg::blocks[b].dilation);
            transits.emplace_back(in + Cfg::blocks[b].layers * Cfg::growth);
        }

        input("inHead") - tdnn - toTC - tdnnBn - tdnnRelu - blocks[0].front();
        for (size_t b = 0; b < 3; ++b)
        {
            for (size_t l = 1; l < blocks[b].size(); ++l)
                blocks[b][l - 1] - blocks[b][l];
            blocks[b].back() - transits[b] - output("outBlock" + std::to_string(b + 1));
            if (b + 1 < 3)
                transits[b] - blocks[b + 1].front();
        }
        // clang-format off
        transits[2] - outBn - outRelu - stats - statsRow - dense - output("outEmbedding");
        tdnnRelu - output("outTdnn");
        outRelu - output("outFrames");
        statsRow - output("outStats");
        // clang-format on
    }
};

class Net
{
    vai::NeuralNetConfig cfg_;

public:
    HeadNet head;
    XvectorNet xvec;
    bool maskPadding = true;   // false: a known fault (the padding leaks into frames < T), for conformance.py

    explicit Net(const vai::NeuralNetConfig& netCfg)
    : cfg_(netCfg)
    , head(netCfg)
    , xvec(netCfg)
    {
    }

    const vai::NeuralNetConfig& config() const { return cfg_; }

    // The head's length for T frames: 200, 400, 800, then steps of 400 (8 s of audio at 4 s
    // steps, so a 12 s segment cap meets 4 buckets and a 30 s one 9).
    static uint32_t bucket(uint32_t T)
    {
        if (T <= 200)
            return 200;
        if (T <= 400)
            return 400;
        return (T + 399) / 400 * 400;
    }

    // fbank [1, 80, T] fp32. embedding gets [1, 192]; stages (all or none) the --verify outputs.
    void forward(const vai::Tensor& fbank, vai::Tensor* embedding, std::array<vai::Tensor*, 7> stages = {})
    {
        const auto& shape = fbank.shape();
        const uint32_t T = shape.back(), Tb = bucket(T), bins = shape[shape.size() - 2];
        // the filterbank and the mask on Tb frames (zeros past T)
        const float* f = static_cast<const float*>(fbank.hostData());
        std::vector<float> padded(size_t(bins) * Tb, 0.0f), mask(Tb, 0.0f);
        for (uint32_t b = 0; b < bins; ++b)
            std::copy(f + size_t(b) * T, f + size_t(b + 1) * T, padded.begin() + size_t(b) * Tb);
        std::fill(mask.begin(), maskPadding ? mask.begin() + T : mask.end(), 1.0f);
        const vai::Tensor in = vai::Tensor({ 1, bins, Tb }, vai::Dtype::Fp32).setFloats(std::move(padded));
        const vai::Tensor m = vai::Tensor({ Tb }, cfg_.oDefaultDtype).setFloats(std::move(mask));
        vai::Tensor full;
        head({ { "inFbank", in }, { "inMask", m } }, { { "outHead", &full } });

        // its first T frames
        const std::vector<float> h = toFloats(full);
        std::vector<float> trimmed(size_t(ModelConfig::fcmOut) * T);
        for (uint32_t c = 0; c < ModelConfig::fcmOut; ++c)
            std::copy(h.begin() + size_t(c) * Tb, h.begin() + size_t(c) * Tb + T, trimmed.begin() + size_t(c) * T);
        vai::Tensor x = vai::Tensor({ ModelConfig::fcmOut, T }, vai::Dtype::Fp32).setFloats(trimmed);
        if (stages[0])
            *stages[0] = vai::Tensor({ ModelConfig::fcmOut, T }, vai::Dtype::Fp32).setFloats(std::move(trimmed));

        vai::TensorRefDict outs = { { "outEmbedding", embedding } };
        const char* names[] = { "outTdnn", "outBlock1", "outBlock2", "outBlock3", "outFrames", "outStats" };
        for (size_t i = 1; i < stages.size(); ++i)
            if (stages[i])
                outs[names[i - 1]] = stages[i];
        xvec({ { "inHead", x } }, outs);
    }
};




}   // namespace model::experimental::campplus

#endif   // EXPERIMENTAL_CAMPPLUS_NET_H
