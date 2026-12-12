/*=============================================================================
  Written by   (contributor)
  Model        Silero VAD (snakers4/silero-vad, MIT), the 16 kHz network of
               silero_vad.onnx: one speech probability per 32 ms frame.
=============================================================================*/

#ifndef EXPERIMENTAL_SILEROVAD_NET_H
#define EXPERIMENTAL_SILEROVAD_NET_H

#include "vai/engine/neural-net.h"
#include "vai/nodes/activation.h"
#include "vai/nodes/complex-magnitude.h"
#include "vai/nodes/conv1d.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/lstm.h"
#include "vai/nodes/reshape.h"
#include <array>
#include <cstdint>


namespace model::experimental::silerovad {


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - the 16 kHz branch of the official model (8 kHz is not ported)
//
// A frame is 512 new samples behind the previous frame's last 64 (the context),
// 576 in all. The STFT pads them on the right by 64, reflected, and takes four
// 256-point windows 128 apart; 129 magnitudes each. Four conv + ReLU blocks bring
// [129, 4] to [128, 1]; an LSTM cell carries [h, c] from frame to frame; ReLU, a
// 1x1 convolution and a sigmoid give the speech probability.
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    static constexpr uint32_t sampleRate = 16000;
    static constexpr uint32_t frameSamples = 512;   // 32 ms
    static constexpr uint32_t contextSamples = 64;
    static constexpr uint32_t windowSamples = frameSamples + contextSamples;   // 576
    static constexpr uint32_t fftSize = 256;
    static constexpr uint32_t hopSize = 128;
    static constexpr uint32_t reflectPad = 64;          // right side only
    static constexpr uint32_t bins = fftSize / 2 + 1;   // 129
    static constexpr uint32_t hidden = 128;

    struct Block
    {
        uint32_t in, out, stride;
    };
    static constexpr std::array<Block, 4> encoder = { {
        { bins, 128, 1 },
        { 128, 64, 2 },
        { 64, 64, 2 },
        { 64, 128, 1 },
    } };
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - N frames per call: the front-end and encoder run on all N at once, the LSTM
// steps through them in order inside one dispatch.
//
//   inWindows [N, 1, 576]  each frame's context + samples (fp32)
//   inState   [2, 128]     h, c before the first frame (fp32); outState of the last call
//   outProb   [N, 1]       speech probability per frame
//   outState  [2, 128]     h, c after the last frame (fp32)
//   outMagnitude [N, 129, 4], outEncoder [N, 128]  the stages, for --verify
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    using Cfg = ModelConfig;

    vai::node::Conv1d stft;
    vai::node::ComplexMagnitude magnitude;
    vai::node::Conv1d enc0, enc1, enc2, enc3;
    vai::node::Reshape flatten;
    vai::node::Lstm lstm;
    vai::node::Activation relu;
    vai::node::Linear head;

    explicit Net(const vai::NeuralNetConfig& netCfg)
    : NeuralNet(netCfg)
    , stft({
          .inChannels = 1,
          .outChannels = 2 * Cfg::bins,
          .kernelSize = Cfg::fftSize,
          .stride = Cfg::hopSize,
          .padRight = Cfg::reflectPad,
          .padMode = vai::node::Conv1d::PadMode::Reflect,
      })
    , enc0(block(0))
    , enc1(block(1))
    , enc2(block(2))
    , enc3(block(3))
    , flatten({ -1, int64_t(Cfg::hidden) })
    , lstm({ .inputSize = Cfg::hidden, .hiddenSize = Cfg::hidden })
    , relu({ .actType = vai::ActType::Relu })
    , head({ .inDim = Cfg::hidden, .outDim = 1, .actType = vai::ActType::Sigmoid })
    {
        // clang-format off
        input("inWindows") - stft - magnitude - enc0 - enc1 - enc2 - enc3 - flatten - lstm - relu - head
            - output("outProb");
        input("inState") - "state"/lstm;
        lstm/"stateN" - output("outState");
        magnitude - output("outMagnitude");
        flatten - output("outEncoder");
        // clang-format on
    }

    // windows [N, 1, 576]; state [2, 128] fp32. prob gets [N, 1], stateOut [2, 128].
    // stages: also the magnitude and the encoder's output (costs a readback).
    void forward(
        const vai::Tensor& windows, const vai::Tensor& state, vai::Tensor* prob, vai::Tensor* stateOut,
        vai::Tensor* magnitudeOut = nullptr, vai::Tensor* encoderOut = nullptr)
    {
        vai::TensorRefDict outs = { { "outProb", prob }, { "outState", stateOut } };
        if (magnitudeOut)
            outs["outMagnitude"] = magnitudeOut;
        if (encoderOut)
            outs["outEncoder"] = encoderOut;
        (*this)({ { "inWindows", windows }, { "inState", state } }, outs);
    }

private:
    static vai::node::Conv1d::Config block(size_t i)
    {
        return {
            .inChannels = Cfg::encoder[i].in,
            .outChannels = Cfg::encoder[i].out,
            .kernelSize = 3,
            .stride = Cfg::encoder[i].stride,
            .padLeft = 1,
            .padRight = 1,
            .actType = vai::ActType::Relu,
        };
    }
};


}   // namespace model::experimental::silerovad

#endif   // EXPERIMENTAL_SILEROVAD_NET_H
