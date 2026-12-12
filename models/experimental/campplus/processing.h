/*=============================================================================
  Written by   (contributor)
  Front-end    CAM++'s input features on the CPU: Kaldi's 80-bin log-mel
               filterbank as torchaudio.compliance.kaldi.fbank computes it with
               3D-Speaker's settings (16 kHz, dither 0, every other option at
               its default), then each bin's mean over the clip subtracted
               (3D-Speaker's FBank with mean_nor=True). In double, one pass.
=============================================================================*/

#ifndef EXPERIMENTAL_CAMPPLUS_PROCESSING_H
#define EXPERIMENTAL_CAMPPLUS_PROCESSING_H

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <vector>


namespace model::experimental::campplus {

struct FbankConfig
{
    static constexpr uint32_t sampleRate = 16000;
    static constexpr uint32_t frameLength = 400;   // 25 ms
    static constexpr uint32_t frameShift = 160;    // 10 ms
    static constexpr uint32_t fftSize = 512;       // frameLength rounded up to a power of two
    static constexpr uint32_t bins = 80;
    static constexpr double lowFreq = 20.0;
    static constexpr double highFreq = 8000.0;   // Nyquist (Kaldi's high_freq 0)
    static constexpr double preemphasis = 0.97;
    static constexpr double windowPower = 0.85;   // the "povey" window: Hann^0.85
    static constexpr float logFloor = 1.1920928955078125e-07f;   // FLT_EPSILON, torch.finfo(float).eps
};

// Frames of a clip (Kaldi's snip_edges: only frames that fit whole); 0 if shorter than one.
inline uint32_t fbankFrames(size_t samples)
{
    using C = FbankConfig;
    return samples < C::frameLength ? 0 : uint32_t((samples - C::frameLength) / C::frameShift + 1);
}

namespace detail {

struct FbankTables
{
    std::array<double, FbankConfig::frameLength> window;
    // bins x (fftSize / 2) triangle weights (the Nyquist bin weighs 0 everywhere)
    std::vector<double> mel;
    // each bin's nonzero FFT bins [melFrom, melTo): the triangles cover a few bins each
    std::array<uint32_t, FbankConfig::bins> melFrom, melTo;
    std::array<double, FbankConfig::fftSize / 2> twiddleRe, twiddleIm;

    FbankTables()
    {
        using C = FbankConfig;
        constexpr double pi = std::numbers::pi;
        // torch.hann_window(400, periodic=False) ** 0.85
        for (uint32_t n = 0; n < C::frameLength; ++n)
            window[n] = std::pow(0.5 - 0.5 * std::cos(2.0 * pi * n / (C::frameLength - 1)), C::windowPower);

        // torchaudio's get_mel_banks: triangles evenly spaced on 1127 ln(1 + f / 700)
        auto melOf = [](double f) { return 1127.0 * std::log(1.0 + f / 700.0); };
        const uint32_t half = C::fftSize / 2;
        const double binWidth = double(C::sampleRate) / C::fftSize;
        const double lo = melOf(C::lowFreq), hi = melOf(C::highFreq);
        const double delta = (hi - lo) / (C::bins + 1);
        mel.assign(size_t(C::bins) * half, 0.0);
        for (uint32_t b = 0; b < C::bins; ++b)
        {
            const double left = lo + b * delta, center = lo + (b + 1) * delta, right = lo + (b + 2) * delta;
            for (uint32_t k = 0; k < half; ++k)
            {
                const double m = melOf(binWidth * k);
                const double up = (m - left) / (center - left), down = (right - m) / (right - center);
                mel[size_t(b) * half + k] = std::max(0.0, std::min(up, down));
            }
            melFrom[b] = half;
            melTo[b] = 0;
            for (uint32_t k = 0; k < half; ++k)
                if (mel[size_t(b) * half + k] != 0.0)
                {
                    melFrom[b] = std::min(melFrom[b], k);
                    melTo[b] = k + 1;
                }
            if (melTo[b] == 0)
                melFrom[b] = 0;
        }
        for (uint32_t k = 0; k < half; ++k)
        {
            twiddleRe[k] = std::cos(-2.0 * pi * k / C::fftSize);
            twiddleIm[k] = std::sin(-2.0 * pi * k / C::fftSize);
        }
    }
};

inline const FbankTables& fbankTables()
{
    static const FbankTables tables;
    return tables;
}

// In-place radix-2 FFT of fftSize points, real and imaginary parts apart.
inline void fft(double* re, double* im)
{
    constexpr uint32_t n = FbankConfig::fftSize;
    const auto& t = fbankTables();
    for (uint32_t i = 1, j = 0; i < n; ++i)
    {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
        {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (uint32_t len = 2; len <= n; len <<= 1)
    {
        const uint32_t step = n / len;
        for (uint32_t i = 0; i < n; i += len)
            for (uint32_t k = 0; k < len / 2; ++k)
            {
                const size_t a = i + k, b = a + len / 2, w = size_t(k) * step;
                const double oRe = re[b] * t.twiddleRe[w] - im[b] * t.twiddleIm[w];
                const double oIm = re[b] * t.twiddleIm[w] + im[b] * t.twiddleRe[w];
                re[b] = re[a] - oRe;
                im[b] = im[a] - oIm;
                re[a] += oRe;
                im[a] += oIm;
            }
    }
}

}   // namespace detail

// samples: 16 kHz mono in [-1, 1]. Returns [80, F] (bin-major: each bin's F frames in a
// row, the layout CAM++'s first convolution takes), each bin's mean over F subtracted.
// F = fbankFrames(count); empty when the clip is shorter than one frame. meanNorm false leaves
// the means in (a known fault, for the conformance check's must-fail case).
inline std::vector<float> fbank(const float* samples, size_t count, bool meanNorm = true)
{
    using C = FbankConfig;
    const uint32_t frames = fbankFrames(count);
    if (frames == 0)
        return {};
    const auto& t = detail::fbankTables();
    constexpr uint32_t half = C::fftSize / 2;

    std::vector<double> feat(size_t(C::bins) * frames);
    std::array<double, C::frameLength> x;
    std::array<double, C::fftSize> re, im;
    std::array<double, half> power;
    for (uint32_t f = 0; f < frames; ++f)
    {
        const float* s = samples + size_t(f) * C::frameShift;
        double mean = 0.0;
        for (uint32_t i = 0; i < C::frameLength; ++i)
            mean += s[i];
        mean /= C::frameLength;
        for (uint32_t i = 0; i < C::frameLength; ++i)
            x[i] = s[i] - mean;
        // pre-emphasis, the first sample against itself (torchaudio's replicate pad)
        for (uint32_t i = C::frameLength - 1; i > 0; --i)
            x[i] -= C::preemphasis * x[i - 1];
        x[0] -= C::preemphasis * x[0];
        for (uint32_t i = 0; i < C::fftSize; ++i)
        {
            re[i] = i < C::frameLength ? x[i] * t.window[i] : 0.0;
            im[i] = 0.0;
        }
        detail::fft(re.data(), im.data());
        for (uint32_t k = 0; k < half; ++k)
            power[k] = re[k] * re[k] + im[k] * im[k];
        for (uint32_t b = 0; b < C::bins; ++b)
        {
            const double* w = t.mel.data() + size_t(b) * half;
            double e = 0.0;
            for (uint32_t k = t.melFrom[b]; k < t.melTo[b]; ++k)   // zero elsewhere: the same sum
                e += w[k] * power[k];
            feat[size_t(b) * frames + f] = std::log(std::max(e, double(C::logFloor)));
        }
    }

    std::vector<float> out(feat.size());
    for (uint32_t b = 0; b < C::bins; ++b)
    {
        double mean = 0.0;
        for (uint32_t f = 0; f < frames; ++f)
            mean += feat[size_t(b) * frames + f];
        mean = meanNorm ? mean / frames : 0.0;
        for (uint32_t f = 0; f < frames; ++f)
            out[size_t(b) * frames + f] = float(feat[size_t(b) * frames + f] - mean);
    }
    return out;
}

}   // namespace model::experimental::campplus

#endif   // EXPERIMENTAL_CAMPPLUS_PROCESSING_H
