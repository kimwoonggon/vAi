/*=============================================================================
  Written by   (contributor)
  Brief        Qwen3-ASR's audio front-end: 16 kHz samples -> log-mel -> the
               encoder's 1 s chunks and 8 s attention windows, matching Hugging
               Face's Qwen3ASRFeatureExtractor and Qwen3ASREncoder.

    const qwen3asr::Mel mel = qwen3asr::logMel(samples.data(), samples.size());
    for (const qwen3asr::Window& w : qwen3asr::windows(mel.frames))
        ... qwen3asr::windowChunks(mel, w) ...   // [w.chunks, 1, 128, 100]

  Differences from Whisper's front-end (whisper/processing.h, whose filters and
  FFT this reuses): no 30 s window, so the frames are the clip's own, n / 160;
  the clip is first zero-padded to 0.5 s; the 8-decade floor is set by the
  clip's own peak.
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN3ASR_PROCESSING_H
#define EXPERIMENTAL_QWEN3ASR_PROCESSING_H

#include "models/experimental/whisper/processing.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::qwen3asr {

inline constexpr uint32_t kSampleRate = 16000;
inline constexpr uint32_t kNumMels = 128;
inline constexpr uint32_t kHopLength = 160;           // 10 ms
inline constexpr uint32_t kMinSamples = 8000;         // shorter clips are zero-padded to 0.5 s
inline constexpr uint32_t kChunkFrames = 100;         // the conv stack's chunk, 1 s (2 * n_window)
inline constexpr uint32_t kTokensPerChunk = 13;       // a full chunk after three stride-2 convs
inline constexpr uint32_t kChunksPerWindow = 8;       // attention window, 8 s (n_window_infer / chunk)


// A length after one k=3, s=2, p=1 convolution
constexpr uint32_t halve(uint32_t n) { return n ? (n - 1) / 2 + 1 : 0; }

// Audio tokens a chunk of `frames` mel frames gives (13 for a full one)
constexpr uint32_t chunkTokens(uint32_t frames) { return halve(halve(halve(frames))); }

// Audio tokens of a clip of `frames` mel frames: one <|audio_pad|> each
constexpr uint32_t audioTokens(uint32_t frames)
{
    return frames / kChunkFrames * kTokensPerChunk + chunkTokens(frames % kChunkFrames);
}


struct Mel
{
    uint32_t frames = 0;
    std::vector<float> values;   // [kNumMels, frames]
};


// 16 kHz mono samples -> log-mel [128, n / 160], n the clip's length after padding to 0.5 s
inline Mel logMel(const float* samples, size_t count)
{
    using namespace model::experimental::whisper;
    static_assert(kFftSize == 400 && whisper::kHopLength == kHopLength);

    const size_t n = std::max<size_t>(count, kMinSamples);
    const uint32_t frames = uint32_t(n / kHopLength);

    // Reflect-pad by half a window on each side (torch.stft's center = True)
    const uint32_t pad = kFftSize / 2;
    std::vector<float> x(n + 2 * pad, 0.0f);
    std::copy_n(samples, count, x.begin() + pad);
    for (uint32_t i = 0; i < pad; ++i)
    {
        x[pad - 1 - i] = x[pad + 1 + i];
        x[pad + n + i] = x[pad + n - 2 - i];
    }

    std::vector<float> window(kFftSize);
    std::vector<std::complex<float>> twiddles(kFftSize);
    for (uint32_t k = 0; k < kFftSize; ++k)
    {
        const double a = 2.0 * std::numbers::pi * k / kFftSize;
        window[k] = float(0.5 - 0.5 * std::cos(a));   // periodic Hann
        twiddles[k] = std::polar(1.0f, float(-a));
    }

    static const std::vector<float> filters = melFilters(kNumMels);
    Mel mel{ frames, std::vector<float>(size_t(kNumMels) * frames) };
    std::vector<float> frame(kFftSize), power(kFreqBins);
    std::vector<std::complex<float>> spectrum(kFftSize);

    // The last STFT frame is dropped, as HF does: n / 160 frames in all.
    for (uint32_t f = 0; f < frames; ++f)
    {
        const float* src = x.data() + size_t(f) * kHopLength;
        for (uint32_t k = 0; k < kFftSize; ++k)
            frame[k] = src[k] * window[k];

        detail::fft(frame.data(), kFftSize, 1, twiddles.data(), spectrum.data());
        for (uint32_t k = 0; k < kFreqBins; ++k)
            power[k] = std::norm(spectrum[k]);

        for (uint32_t m = 0; m < kNumMels; ++m)
        {
            const float* fl = filters.data() + size_t(m) * kFreqBins;
            float e = 0.0f;
            for (uint32_t k = 0; k < kFreqBins; ++k)
                e += fl[k] * power[k];
            mel.values[size_t(m) * frames + f] = std::log10(std::max(e, 1e-10f));
        }
    }

    // Clamp to 8 decades below the clip's peak, then scale to roughly [-1, 1]
    const float peak = *std::max_element(mel.values.begin(), mel.values.end());
    for (float& v : mel.values)
        v = (std::max(v, peak - 8.0f) + 4.0f) / 4.0f;
    return mel;
}


// An attention window: up to 8 chunks, encoded on its own (the encoder's attention is
// block-diagonal over windows, and everything else in it is per chunk or per token).
struct Window
{
    uint32_t firstChunk;
    uint32_t chunks;   // the last one may be partial
    uint32_t tokens;   // its audio tokens
};

inline std::vector<Window> windows(uint32_t frames, uint32_t chunksPerWindow = kChunksPerWindow)
{
    std::vector<Window> out;
    const uint32_t chunks = (frames + kChunkFrames - 1) / kChunkFrames;
    for (uint32_t c = 0; c < chunks; c += chunksPerWindow)
    {
        const uint32_t n = std::min(chunksPerWindow, chunks - c);
        const uint32_t first = c * kChunkFrames;
        const uint32_t last = std::min(frames, (c + n) * kChunkFrames);
        out.push_back({ c, n, audioTokens(last - first) });
    }
    return out;
}

// A window's chunks [chunks, 1, 128, 100]: frame-major per chunk, zeros past the clip
inline std::vector<float> windowChunks(const Mel& mel, const Window& w)
{
    std::vector<float> out(size_t(w.chunks) * kNumMels * kChunkFrames, 0.0f);
    for (uint32_t c = 0; c < w.chunks; ++c)
    {
        const uint32_t f0 = (w.firstChunk + c) * kChunkFrames;
        const uint32_t n = std::min(kChunkFrames, mel.frames - f0);
        for (uint32_t m = 0; m < kNumMels; ++m)
            std::copy_n(
                mel.values.data() + size_t(m) * mel.frames + f0,
                n,
                out.data() + (size_t(c) * kNumMels + m) * kChunkFrames);
    }
    return out;
}


// The sinusoid table each chunk's 13 tokens add [13, dim] (Whisper's, max timescale 1e4)
inline std::vector<float> chunkPositions(uint32_t dim)
{
    std::vector<float> table(size_t(kTokensPerChunk) * dim);
    const uint32_t half = dim / 2;
    const double step = std::log(10000.0) / (half - 1);
    for (uint32_t t = 0; t < kTokensPerChunk; ++t)
        for (uint32_t i = 0; i < half; ++i)
        {
            // float32 throughout, as torch makes it
            const float inv = std::exp(float(-step) * float(i));
            const float a = float(t) * inv;
            table[size_t(t) * dim + i] = std::sin(a);
            table[size_t(t) * dim + half + i] = std::cos(a);
        }
    return table;
}


// PCM16 / PCM24 / float32 WAV -> mono floats, and its sample rate
inline std::vector<float> readWav(const std::string& path, uint32_t* sampleRate)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open " + path);
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)), {});
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) != 0 || std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
        throw std::runtime_error(path + " is not a RIFF/WAVE file");

    auto u16 = [&](size_t at) {
        uint16_t v;
        std::memcpy(&v, bytes.data() + at, 2);
        return v;
    };
    auto u32 = [&](size_t at) {
        uint32_t v;
        std::memcpy(&v, bytes.data() + at, 4);
        return v;
    };

    uint16_t format = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    const char* data = nullptr;
    size_t dataBytes = 0;
    for (size_t at = 12; at + 8 <= bytes.size();)
    {
        const uint32_t size = u32(at + 4);
        const size_t body = at + 8;
        if (!std::memcmp(bytes.data() + at, "fmt ", 4))
        {
            format = u16(body);
            channels = u16(body + 2);
            rate = u32(body + 4);
            bits = u16(body + 14);
            if (format == 0xFFFE && size >= 26)   // WAVE_FORMAT_EXTENSIBLE: the subformat's first word
                format = u16(body + 24);
        }
        else if (!std::memcmp(bytes.data() + at, "data", 4))
        {
            data = bytes.data() + body;
            dataBytes = std::min<size_t>(size, bytes.size() - body);
        }
        at = body + size + (size & 1);
    }

    const bool pcm = format == 1 && (bits == 16 || bits == 24);
    const bool f32 = format == 3 && bits == 32;
    if (!data || !channels || !(pcm || f32))
        throw std::runtime_error(path + ": only 16/24-bit PCM or 32-bit float WAV is supported");

    const size_t width = bits / 8;
    const size_t frames = dataBytes / width / channels;
    std::vector<float> mono(frames, 0.0f);
    for (size_t i = 0; i < frames; ++i)
    {
        for (uint16_t c = 0; c < channels; ++c)
        {
            const char* p = data + (i * channels + c) * width;
            float v;
            if (f32)
                std::memcpy(&v, p, 4);
            else if (bits == 16)
            {
                int16_t s;
                std::memcpy(&s, p, 2);
                v = s / 32768.0f;
            }
            else
            {
                const int32_t s = int32_t(uint32_t(uint8_t(p[0])) << 8 | uint32_t(uint8_t(p[1])) << 16 |
                                          uint32_t(uint8_t(p[2])) << 24) >> 8;
                v = s / 8388608.0f;
            }
            mono[i] += v;
        }
        mono[i] /= channels;
    }
    *sampleRate = rate;
    return mono;
}

// Linear resampling to 16 kHz: fine for a demo, a proper filter does better. The
// conformance goldens are 16 kHz already.
inline std::vector<float> resampleTo16k(const std::vector<float>& in, uint32_t rate)
{
    if (rate == kSampleRate || in.empty())
        return in;
    const double step = double(rate) / kSampleRate;
    std::vector<float> out(size_t(in.size() / step));
    for (size_t i = 0; i < out.size(); ++i)
    {
        const double pos = i * step;
        const size_t j = size_t(pos);
        const float frac = float(pos - j);
        out[i] = in[j] * (1.0f - frac) + in[std::min(j + 1, in.size() - 1)] * frac;
    }
    return out;
}

}   // namespace model::experimental::qwen3asr

#endif   // EXPERIMENTAL_QWEN3ASR_PROCESSING_H
