/*=============================================================================
  Written by   (contributor)
  Fallback     The same CAM++ network on the CPU, plain C++ (no BLAS, no ML
               runtime), FP32, for a device without a usable Vulkan GPU. The
               math and the order of the stages follow net.h, the weights and
               their BatchNorm folding campplus-weights.h (same checkpoint).
               Activations are channel-major, [C, T] (time contiguous), so
               every inner loop runs along time and vectorizes. The CAM mask's
               context is constant over each 100-frame segment, so its two
               small layers run once per segment, not per frame (the same
               values). Output rows are split across threads.
=============================================================================*/

#ifndef EXPERIMENTAL_CAMPPLUS_CPU_NET_H
#define EXPERIMENTAL_CAMPPLUS_CPU_NET_H

#include "campplus-weights.h"
#include "net.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>


namespace model::experimental::campplus {


class CpuNet
{
    using Cfg = ModelConfig;

    struct Conv2d   // 3x3 (or 1x1), padding 1 (0), folded BatchNorm
    {
        uint32_t in = 0, out = 0, k = 3;
        std::vector<float> weight;   // [out, in, k, k]
        std::vector<float> scale, shift;
    };
    struct Res
    {
        Conv2d conv1, conv2;
        bool stride2 = false;
        Conv2d shortcut;   // 1x1, stride2 blocks only
    };
    struct Affine
    {
        std::vector<float> scale, shift;
    };
    struct Dense   // [out, in] (x k for a convolution), bias may be empty
    {
        uint32_t in = 0, out = 0;
        std::vector<float> weight, bias;
    };
    struct Cam
    {
        Affine bn;
        Dense bottleneck;   // [128, cin]
        Dense local;        // [32, 128 * 3], no bias
        Dense mask1, mask2; // [64, 128], [32, 64]
        uint32_t dilation = 1;
    };

    Conv2d conv1_, conv2_;
    std::array<Res, 4> res_;
    Dense tdnn_;   // [128, 320 * 5]
    Affine tdnnBn_;
    std::array<std::vector<Cam>, 3> blocks_;
    std::array<Affine, 3> transitBn_;
    std::array<Dense, 3> transit_;
    Affine outBn_;
    Dense dense_;   // [192, 1024], the affine-free BatchNorm folded in
    unsigned threads_;

    // f(begin, end) over [0, n) split into threads_ parts.
    template <typename F>
    void parallel(uint32_t n, F&& f) const
    {
        const unsigned parts = std::min<unsigned>(threads_, n);
        if (parts <= 1)
        {
            f(0u, n);
            return;
        }
        std::vector<std::thread> pool;
        pool.reserve(parts - 1);
        const uint32_t step = (n + parts - 1) / parts;
        for (unsigned p = 1; p < parts; ++p)
        {
            const uint32_t b = std::min(n, p * step), e = std::min(n, b + step);
            if (b < e)
                pool.emplace_back([&f, b, e] { f(b, e); });
        }
        f(0u, std::min(n, step));
        for (auto& t : pool)
            t.join();
    }

    static Conv2d conv2d(const vai::Checkpoint& ckpt, const std::string& weight, const std::string& bn, uint32_t k)
    {
        Conv2d c;
        c.weight = detail::floats(ckpt, weight);
        const detail::Affine a = detail::batchNorm(ckpt, bn);
        c.out = uint32_t(a.scale.size());
        c.k = k;
        c.in = uint32_t(c.weight.size() / (size_t(c.out) * k * k));
        c.scale = a.scale;
        c.shift = a.shift;
        return c;
    }

    static Affine affine(const vai::Checkpoint& ckpt, const std::string& bn)
    {
        const detail::Affine a = detail::batchNorm(ckpt, bn);
        return { a.scale, a.shift };
    }

    static Dense dense(std::vector<float> weight, std::vector<float> bias, uint32_t out)
    {
        Dense d;
        d.out = out;
        d.in = uint32_t(weight.size() / out);
        d.weight = std::move(weight);
        d.bias = std::move(bias);
        return d;
    }

    // [in, H, W] -> [out, H / s, W]: 3x3 padding 1 (or 1x1), stride s along H, the folded BN,
    // then + residual (same shape as the output) and ReLU when asked.
    void runConv2d(const Conv2d& c, const std::vector<float>& x, uint32_t H, uint32_t W, uint32_t s, bool relu,
                   const std::vector<float>* residual, std::vector<float>& y) const
    {
        const uint32_t Ho = H / s, k = c.k, pad = k / 2;
        y.assign(size_t(c.out) * Ho * W, 0.0f);
        parallel(c.out, [&](uint32_t o0, uint32_t o1) {
            for (uint32_t o = o0; o < o1; ++o)
            {
                float* acc = y.data() + size_t(o) * Ho * W;
                for (uint32_t i = 0; i < c.in; ++i)
                    for (uint32_t kh = 0; kh < k; ++kh)
                        for (uint32_t kw = 0; kw < k; ++kw)
                        {
                            const float w = c.weight[((size_t(o) * c.in + i) * k + kh) * k + kw];
                            const int shift = int(kw) - int(pad);
                            const uint32_t w0 = shift < 0 ? uint32_t(-shift) : 0;
                            const uint32_t w1 = shift > 0 ? W - uint32_t(shift) : W;
                            for (uint32_t ho = 0; ho < Ho; ++ho)
                            {
                                const int hi = int(ho * s + kh) - int(pad);
                                if (hi < 0 || hi >= int(H))
                                    continue;
                                const float* row = x.data() + (size_t(i) * H + uint32_t(hi)) * W;
                                float* dst = acc + size_t(ho) * W;
                                for (uint32_t t = w0; t < w1; ++t)
                                    dst[t] += w * row[int(t) + shift];
                            }
                        }
                const float sc = c.scale[o], sh = c.shift[o];
                const float* res = residual ? residual->data() + size_t(o) * Ho * W : nullptr;
                for (size_t n = 0; n < size_t(Ho) * W; ++n)
                {
                    float v = acc[n] * sc + sh;
                    if (res)
                        v += res[n];
                    acc[n] = relu ? std::max(v, 0.0f) : v;
                }
            }
        });
    }

    // y [out, T] = W x [in, T] (+ bias), ReLU / sigmoid when asked.
    enum class Act { None, Relu, Sigmoid };
    void runDense(const Dense& d, const float* x, uint32_t T, Act act, float* y) const
    {
        parallel(d.out, [&](uint32_t o0, uint32_t o1) {
            for (uint32_t o = o0; o < o1; ++o)
            {
                float* dst = y + size_t(o) * T;
                std::fill(dst, dst + T, d.bias.empty() ? 0.0f : d.bias[o]);
                const float* w = d.weight.data() + size_t(o) * d.in;
                for (uint32_t i = 0; i < d.in; ++i)
                {
                    const float wi = w[i];
                    const float* src = x + size_t(i) * T;
                    for (uint32_t t = 0; t < T; ++t)
                        dst[t] += wi * src[t];
                }
                if (act == Act::Relu)
                    for (uint32_t t = 0; t < T; ++t)
                        dst[t] = std::max(dst[t], 0.0f);
                else if (act == Act::Sigmoid)
                    for (uint32_t t = 0; t < T; ++t)
                        dst[t] = 1.0f / (1.0f + std::exp(-dst[t]));
            }
        });
    }

    // y [out, T] = relu(scale * x + shift) for the first `rows` rows of x.
    static void affineRelu(const Affine& a, const float* x, uint32_t rows, uint32_t T, float* y)
    {
        for (uint32_t c = 0; c < rows; ++c)
        {
            const float sc = a.scale[c], sh = a.shift[c];
            for (uint32_t t = 0; t < T; ++t)
                y[size_t(c) * T + t] = std::max(x[size_t(c) * T + t] * sc + sh, 0.0f);
        }
    }

public:
    explicit CpuNet(const vai::Checkpoint& ckpt, unsigned threads = 0)
    : threads_(threads ? threads : std::max(1u, std::min(4u, std::thread::hardware_concurrency())))
    {
        conv1_ = conv2d(ckpt, "head.conv1.weight", "head.bn1.", 3);
        const char* layers[] = { "head.layer1.0.", "head.layer1.1.", "head.layer2.0.", "head.layer2.1." };
        for (size_t r = 0; r < 4; ++r)
        {
            const std::string p = layers[r];
            res_[r].conv1 = conv2d(ckpt, p + "conv1.weight", p + "bn1.", 3);
            res_[r].conv2 = conv2d(ckpt, p + "conv2.weight", p + "bn2.", 3);
            res_[r].stride2 = r % 2 == 0;
            if (res_[r].stride2)
                res_[r].shortcut = conv2d(ckpt, p + "shortcut.0.weight", p + "shortcut.1.", 1);
        }
        conv2_ = conv2d(ckpt, "head.conv2.weight", "head.bn2.", 3);

        tdnn_ = dense(detail::floats(ckpt, "xvector.tdnn.linear.weight"), {}, Cfg::tdnnChannels);
        tdnnBn_ = affine(ckpt, "xvector.tdnn.nonlinear.batchnorm.");

        for (size_t b = 0; b < 3; ++b)
        {
            for (uint32_t l = 0; l < Cfg::blocks[b].layers; ++l)
            {
                const std::string p = "xvector.block" + std::to_string(b + 1) + ".tdnnd" + std::to_string(l + 1) + ".";
                Cam cam;
                cam.dilation = Cfg::blocks[b].dilation;
                cam.bn = affine(ckpt, p + "nonlinear1.batchnorm.");
                auto [w, bias] = detail::foldRows(detail::floats(ckpt, p + "linear1.weight"),
                                                  detail::batchNorm(ckpt, p + "nonlinear2.batchnorm."));
                cam.bottleneck = dense(std::move(w), std::move(bias), Cfg::bottleneck);
                cam.local = dense(detail::floats(ckpt, p + "cam_layer.linear_local.weight"), {}, Cfg::growth);
                cam.mask1 = dense(detail::floats(ckpt, p + "cam_layer.linear1.weight"),
                                  detail::floats(ckpt, p + "cam_layer.linear1.bias"), Cfg::bottleneck / Cfg::camReduction);
                cam.mask2 = dense(detail::floats(ckpt, p + "cam_layer.linear2.weight"),
                                  detail::floats(ckpt, p + "cam_layer.linear2.bias"), Cfg::growth);
                blocks_[b].push_back(std::move(cam));
            }
            const std::string p = "xvector.transit" + std::to_string(b + 1) + ".";
            transitBn_[b] = affine(ckpt, p + "nonlinear.batchnorm.");
            const uint32_t c = Cfg::blockIn(b) + Cfg::blocks[b].layers * Cfg::growth;
            transit_[b] = dense(detail::floats(ckpt, p + "linear.weight"), {}, c / 2);
        }
        outBn_ = affine(ckpt, "xvector.out_nonlinear.batchnorm.");
        auto [w, bias] = detail::foldRows(detail::floats(ckpt, "xvector.dense.linear.weight"),
                                          detail::batchNorm(ckpt, "xvector.dense.nonlinear.batchnorm.", false));
        dense_ = dense(std::move(w), std::move(bias), Cfg::embedding);
    }

    // What --verify compares, channel-major like the reference: head [320, T], tdnn [128, T2],
    // block1..3 [C, T2], frames [512, T2], stats [1024].
    struct Stages
    {
        std::vector<float> head, tdnn, block1, block2, block3, frames, stats;
    };

    // fbank: [80, T] bin-major (processing.h). Returns the embedding (192 values).
    std::vector<float> forward(const std::vector<float>& fbank, uint32_t T, Stages* stages = nullptr) const
    {
        if (T < 3 || fbank.size() != size_t(Cfg::bins) * T)
            throw std::invalid_argument("CpuNet: fbank must be [80, T], T >= 3");

        // FCM: [1, 80, T] -> [32, 10, T]
        std::vector<float> x, y, z, s;
        runConv2d(conv1_, fbank, Cfg::bins, T, 1, true, nullptr, x);
        uint32_t H = Cfg::bins;
        for (const Res& r : res_)
        {
            const uint32_t st = r.stride2 ? 2 : 1;
            runConv2d(r.conv1, x, H, T, st, true, nullptr, y);
            const std::vector<float>* shortcut = &x;
            if (r.stride2)
            {
                runConv2d(r.shortcut, x, H, T, 2, false, nullptr, s);
                shortcut = &s;
            }
            runConv2d(r.conv2, y, H / st, T, 1, true, shortcut, z);
            x.swap(z);
            H /= st;
        }
        runConv2d(conv2_, x, H, T, 2, true, nullptr, y);   // [32, 10, T] = [320, T]
        if (stages)
            stages->head = y;

        // TDNN: k5, stride 2, padding 2 -> [128, T2], BN, ReLU
        const uint32_t T2 = (T + 4 - 5) / 2 + 1;
        std::vector<float> feat(size_t(Cfg::frames + Cfg::blocks[2].layers * Cfg::growth) * T2);   // the widest block
        {
            const uint32_t in = Cfg::fcmOut;
            parallel(Cfg::tdnnChannels, [&](uint32_t o0, uint32_t o1) {
                for (uint32_t o = o0; o < o1; ++o)
                {
                    float* dst = feat.data() + size_t(o) * T2;
                    std::fill(dst, dst + T2, 0.0f);
                    for (uint32_t i = 0; i < in; ++i)
                        for (uint32_t k = 0; k < 5; ++k)
                        {
                            const float w = tdnn_.weight[(size_t(o) * in + i) * 5 + k];
                            const float* src = y.data() + size_t(i) * T;
                            // input frame 2t + k - 2, inside [0, T)
                            const uint32_t t0 = k < 2 ? (2 - k + 1) / 2 : 0;
                            const uint32_t t1 = std::min(T2, (T + 2 - k + 1) / 2);
                            for (uint32_t t = t0; t < t1; ++t)
                                dst[t] += w * src[2 * t + k - 2];
                        }
                    const float sc = tdnnBn_.scale[o], sh = tdnnBn_.shift[o];
                    for (uint32_t t = 0; t < T2; ++t)
                        dst[t] = std::max(dst[t] * sc + sh, 0.0f);
                }
            });
        }
        if (stages)
            stages->tdnn.assign(feat.begin(), feat.begin() + size_t(Cfg::tdnnChannels) * T2);

        // Dense blocks: each CAM layer appends 32 rows to feat; a transit halves them.
        const uint32_t segment = Cfg::camSegment, nseg = (T2 + segment - 1) / segment;
        std::vector<float> h(feat.size()), b(size_t(Cfg::bottleneck) * T2), local(size_t(Cfg::growth) * T2);
        std::vector<float> ctx(size_t(Cfg::bottleneck) * nseg), m1(size_t(Cfg::bottleneck / 2) * nseg),
            m2(size_t(Cfg::growth) * nseg);
        uint32_t channels = Cfg::tdnnChannels;
        for (size_t blk = 0; blk < 3; ++blk)
        {
            for (const Cam& cam : blocks_[blk])
            {
                affineRelu(cam.bn, feat.data(), channels, T2, h.data());
                runDense(cam.bottleneck, h.data(), T2, Act::Relu, b.data());
                // local: k3 dilated convolution, padding = dilation, 128 -> 32
                const uint32_t d = cam.dilation;
                parallel(Cfg::growth, [&](uint32_t o0, uint32_t o1) {
                    for (uint32_t o = o0; o < o1; ++o)
                    {
                        float* dst = local.data() + size_t(o) * T2;
                        std::fill(dst, dst + T2, 0.0f);
                        for (uint32_t i = 0; i < Cfg::bottleneck; ++i)
                        {
                            const float* src = b.data() + size_t(i) * T2;
                            const float* w = cam.local.weight.data() + (size_t(o) * Cfg::bottleneck + i) * 3;
                            for (uint32_t k = 0; k < 3; ++k)
                            {
                                const int shift = int(k * d) - int(d);
                                const uint32_t t0 = shift < 0 ? std::min(T2, uint32_t(-shift)) : 0;
                                const uint32_t t1 = shift > 0 ? (T2 > uint32_t(shift) ? T2 - uint32_t(shift) : 0) : T2;
                                for (uint32_t t = t0; t < t1; ++t)
                                    dst[t] += w[k] * src[int(t) + shift];
                            }
                        }
                    }
                });
                // the mask's context: each segment's mean + the whole clip's mean, per channel
                for (uint32_t c = 0; c < Cfg::bottleneck; ++c)
                {
                    const float* src = b.data() + size_t(c) * T2;
                    float whole = 0.0f;
                    for (uint32_t t = 0; t < T2; ++t)
                        whole += src[t];
                    whole /= float(T2);
                    for (uint32_t g = 0; g < nseg; ++g)
                    {
                        const uint32_t s0 = g * segment, s1 = std::min(T2, s0 + segment);
                        float sum = 0.0f;
                        for (uint32_t t = s0; t < s1; ++t)
                            sum += src[t];
                        ctx[size_t(c) * nseg + g] = sum / float(s1 - s0) + whole;
                    }
                }
                runDense(cam.mask1, ctx.data(), nseg, Act::Relu, m1.data());
                runDense(cam.mask2, m1.data(), nseg, Act::Sigmoid, m2.data());
                float* out = feat.data() + size_t(channels) * T2;
                for (uint32_t c = 0; c < Cfg::growth; ++c)
                    for (uint32_t g = 0; g < nseg; ++g)
                    {
                        const float m = m2[size_t(c) * nseg + g];
                        const uint32_t s0 = g * segment, s1 = std::min(T2, s0 + segment);
                        for (uint32_t t = s0; t < s1; ++t)
                            out[size_t(c) * T2 + t] = local[size_t(c) * T2 + t] * m;
                    }
                channels += Cfg::growth;
            }
            affineRelu(transitBn_[blk], feat.data(), channels, T2, h.data());
            runDense(transit_[blk], h.data(), T2, Act::None, feat.data());
            channels /= 2;
            if (stages)
            {
                std::vector<float>& dst = blk == 0 ? stages->block1 : blk == 1 ? stages->block2 : stages->block3;
                dst.assign(feat.begin(), feat.begin() + size_t(channels) * T2);
            }
        }

        // frames, statistics (mean, unbiased std), embedding
        affineRelu(outBn_, feat.data(), channels, T2, h.data());
        if (stages)
            stages->frames.assign(h.begin(), h.begin() + size_t(channels) * T2);
        std::vector<float> stats(2 * size_t(channels));
        for (uint32_t c = 0; c < channels; ++c)
        {
            const float* src = h.data() + size_t(c) * T2;
            double sum = 0.0;
            for (uint32_t t = 0; t < T2; ++t)
                sum += src[t];
            const double mean = sum / T2;
            double sq = 0.0;
            for (uint32_t t = 0; t < T2; ++t)
                sq += (src[t] - mean) * (src[t] - mean);
            stats[c] = float(mean);
            stats[channels + c] = float(std::sqrt(sq / double(T2 > 1 ? T2 - 1 : 1)));
        }
        if (stages)
            stages->stats = stats;
        std::vector<float> e(Cfg::embedding);
        runDense(dense_, stats.data(), 1, Act::None, e.data());
        return e;
    }
};


}   // namespace model::experimental::campplus

#endif   // EXPERIMENTAL_CAMPPLUS_CPU_NET_H
