/*=============================================================================
  Written by   (contributor)
  Fallback     The same Silero VAD network on the CPU, plain C++ (no BLAS, no
               ML runtime), FP32, one frame per call. For a device whose Vulkan
               dispatch cost outweighs a network this small (~0.68 M multiply-
               adds per 32 ms frame). The math and the order of the stages
               follow net.h; the weights come from the same checkpoint.
=============================================================================*/

#ifndef EXPERIMENTAL_SILEROVAD_CPU_NET_H
#define EXPERIMENTAL_SILEROVAD_CPU_NET_H

#include "net.h"
#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>


namespace model::experimental::silerovad {


class CpuNet
{
    using Cfg = ModelConfig;
    static constexpr uint32_t kFrames = (Cfg::windowSamples + Cfg::reflectPad - Cfg::fftSize) / Cfg::hopSize + 1;   // 4

    struct Conv
    {
        uint32_t in, out, stride;
        std::vector<float> weight;   // [out, in * 3]
        std::vector<float> bias;
    };

    std::vector<float> basis_;   // [2 * bins, fftSize]
    std::array<Conv, 4> enc_;
    std::vector<float> wih_, whh_;   // [4H, H] each, gate rows i, f, g, o
    std::vector<float> bih_, bhh_;   // [4H] each
    std::vector<float> headW_;
    float headB_ = 0.0f;

    // Scratch
    std::vector<float> padded_, spec_, act0_, act1_, col_, gates_;

    static std::vector<float> read(const vai::Checkpoint& ckpt, const std::string& key)
    {
        const vai::Tensor t(ckpt[key], vai::Dtype::Fp32);   // on the host only
        const float* v = static_cast<const float*>(t.hostData());
        return { v, v + t.numElements() };
    }

    // Eight running sums, so the compiler can keep them in vector lanes without
    // reassociating; then summed pairwise.
    static float dot(const float* a, const float* b, size_t n)
    {
        float s[8] = {};
        size_t i = 0;
        for (; i + 8 <= n; i += 8)
            for (size_t l = 0; l < 8; ++l)
                s[l] += a[i + l] * b[i + l];
        float tail = 0.0f;
        for (; i < n; ++i)
            tail += a[i] * b[i];
        return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7])) + tail;
    }

    static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

public:
    explicit CpuNet(const vai::Checkpoint& ckpt)
    {
        basis_ = read(ckpt, "stft.forward_basis_buffer");
        for (size_t i = 0; i < 4; ++i)
        {
            const std::string prefix = "encoder." + std::to_string(i) + ".reparam_conv.";
            enc_[i] = {
                Cfg::encoder[i].in,
                Cfg::encoder[i].out,
                Cfg::encoder[i].stride,
                read(ckpt, prefix + "weight"),
                read(ckpt, prefix + "bias")
            };
        }
        wih_ = read(ckpt, "decoder.rnn.weight_ih");
        whh_ = read(ckpt, "decoder.rnn.weight_hh");
        bih_ = read(ckpt, "decoder.rnn.bias_ih");
        bhh_ = read(ckpt, "decoder.rnn.bias_hh");
        headW_ = read(ckpt, "decoder.decoder.2.weight");
        headB_ = read(ckpt, "decoder.decoder.2.bias")[0];

        padded_.resize(Cfg::windowSamples + Cfg::reflectPad);
        spec_.resize(Cfg::bins * kFrames);
        act0_.resize(128 * kFrames);
        act1_.resize(128 * kFrames);
        col_.resize(size_t(Cfg::bins) * 3 * kFrames);   // the widest block: 129 in, 4 columns
        gates_.resize(4 * Cfg::hidden);
    }

    // Gate rows taken in ONNX's LSTM layout (i, o, f, c) where PyTorch's (i, f, g, o)
    // is stored: a known porting fault, for conformance's must-fail check.
    void misorderGates()
    {
        const uint32_t H = Cfg::hidden;
        auto swap = [&](std::vector<float>& m, uint32_t cols) {
            std::vector<float> copy = m;
            const uint32_t from[4] = { 0, 3, 1, 2 };   // i <- i, f <- o, g <- f, o <- g
            for (uint32_t g = 0; g < 4; ++g)
                std::copy_n(
                    copy.begin() + size_t(from[g]) * H * cols, size_t(H) * cols, m.begin() + size_t(g) * H * cols);
        };
        swap(wih_, H), swap(whh_, H), swap(bih_, 1), swap(bhh_, 1);
    }

    // window [576]: context + frame. state [2 * 128]: h then c, updated in place.
    // magnitude [129 * 4] and encoder [128] receive the stages when not null.
    float step(
        const float* window, float* state, float* magnitude = nullptr, float* encoder = nullptr, bool zeroPad = false)
    {
        const uint32_t W = Cfg::windowSamples, F = Cfg::bins, N = Cfg::fftSize, H = Cfg::hidden;

        // Right reflection by 64 (index W + j reads W - 2 - j)
        std::copy_n(window, W, padded_.begin());
        for (uint32_t j = 0; j < Cfg::reflectPad; ++j)
            padded_[W + j] = zeroPad ? 0.0f : window[W - 2 - j];

        // STFT magnitude [F, 4]
        for (uint32_t f = 0; f < F; ++f)
            for (uint32_t t = 0; t < kFrames; ++t)
            {
                const float* x = padded_.data() + t * Cfg::hopSize;
                const float re = dot(basis_.data() + size_t(f) * N, x, N);
                const float im = dot(basis_.data() + size_t(F + f) * N, x, N);
                spec_[f * kFrames + t] = std::sqrt(re * re + im * im);
            }
        if (magnitude)
            std::copy(spec_.begin(), spec_.end(), magnitude);

        // Encoder: conv k3, pad 1, ReLU. Each output column gathers its 3 x in inputs
        // (im2col) so a weight row is one contiguous dot.
        const float* x = spec_.data();
        uint32_t T = kFrames;
        float* bufs[2] = { act0_.data(), act1_.data() };
        for (size_t b = 0; b < 4; ++b)
        {
            const Conv& c = enc_[b];
            const uint32_t To = (T + 2 - 3) / c.stride + 1;
            const uint32_t K = c.in * 3;
            for (uint32_t t = 0; t < To; ++t)
                for (uint32_t ci = 0; ci < c.in; ++ci)
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        const int s = int(t * c.stride + k) - 1;
                        col_[size_t(t) * K + ci * 3 + k] = (s < 0 || s >= int(T)) ? 0.0f : x[size_t(ci) * T + s];
                    }
            float* y = bufs[b % 2];
            for (uint32_t co = 0; co < c.out; ++co)
                for (uint32_t t = 0; t < To; ++t)
                    y[size_t(co) * To + t] = std::max(
                        0.0f, dot(c.weight.data() + size_t(co) * K, col_.data() + size_t(t) * K, K) + c.bias[co]);
            x = y;
            T = To;
        }
        if (encoder)
            std::copy_n(x, H, encoder);

        // LSTM cell
        float* h = state;
        float* cs = state + H;
        for (uint32_t r = 0; r < 4 * H; ++r)
            gates_[r] =
                bih_[r] + bhh_[r] + dot(wih_.data() + size_t(r) * H, x, H) + dot(whh_.data() + size_t(r) * H, h, H);
        for (uint32_t j = 0; j < H; ++j)
        {
            const float c = sigmoid(gates_[H + j]) * cs[j] + sigmoid(gates_[j]) * std::tanh(gates_[2 * H + j]);
            cs[j] = c;
            h[j] = sigmoid(gates_[3 * H + j]) * std::tanh(c);
        }

        // ReLU, 1x1 conv, sigmoid
        float acc = headB_;
        for (uint32_t j = 0; j < H; ++j)
            acc += headW_[j] * std::max(0.0f, h[j]);
        return sigmoid(acc);
    }
};


}   // namespace model::experimental::silerovad

#endif   // EXPERIMENTAL_SILEROVAD_CPU_NET_H
