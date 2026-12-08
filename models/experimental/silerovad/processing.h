/*=============================================================================
  Written by   (contributor)
  Processing   The audio side: a 16 kHz mono PCM16 WAV in, the samples as
               floats (PCM16 / 32768, as the official read_audio gives them);
               and each frame's 576-sample window (64 context + 512 new, zeros
               before the first frame and after the last sample), for the
               offline batch path.
=============================================================================*/

#ifndef EXPERIMENTAL_SILEROVAD_PROCESSING_H
#define EXPERIMENTAL_SILEROVAD_PROCESSING_H

#include "net.h"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::silerovad {


inline std::vector<float> readWav(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open " + path);
    const std::vector<uint8_t> bytes{ std::istreambuf_iterator<char>(file), {} };
    auto u32 = [&](size_t at) {
        return uint32_t(bytes[at]) | uint32_t(bytes[at + 1]) << 8 | uint32_t(bytes[at + 2]) << 16 |
               uint32_t(bytes[at + 3]) << 24;
    };
    auto u16 = [&](size_t at) { return uint16_t(bytes[at] | bytes[at + 1] << 8); };
    if (bytes.size() < 12 || std::memcmp(bytes.data(), "RIFF", 4) || std::memcmp(bytes.data() + 8, "WAVE", 4))
        throw std::runtime_error(path + ": not a RIFF / WAVE file");

    bool formatOk = false;
    for (size_t at = 12; at + 8 <= bytes.size();)
    {
        const uint32_t size = u32(at + 4);
        const size_t body = at + 8;
        if (body + size > bytes.size())
            throw std::runtime_error(path + ": truncated chunk");
        if (!std::memcmp(bytes.data() + at, "fmt ", 4))
        {
            const uint16_t format = u16(body), channels = u16(body + 2), bits = u16(body + 14);
            const uint32_t rate = u32(body + 4);
            formatOk =
                (format == 1 || format == 0xFFFE) && channels == 1 && bits == 16 && rate == ModelConfig::sampleRate;
            if (!formatOk)
                throw std::runtime_error(path + ": not 16 kHz mono PCM16 (resample it first)");
        }
        else if (!std::memcmp(bytes.data() + at, "data", 4))
        {
            if (!formatOk)
                throw std::runtime_error(path + ": data before fmt");
            std::vector<float> samples(size / 2);
            for (size_t i = 0; i < samples.size(); ++i)
                samples[i] = float(int16_t(u16(body + 2 * i))) / 32768.0f;
            return samples;
        }
        at = body + size + (size & 1);
    }
    throw std::runtime_error(path + ": no data chunk");
}


// [frames * 576]: frame i's window, as StreamingVad builds them one by one.
inline std::vector<float> frameWindows(const std::vector<float>& audio)
{
    using Cfg = ModelConfig;
    const size_t frames = (audio.size() + Cfg::frameSamples - 1) / Cfg::frameSamples;
    std::vector<float> out(frames * Cfg::windowSamples, 0.0f);
    for (size_t f = 0; f < frames; ++f)
        for (size_t j = 0; j < Cfg::windowSamples; ++j)
        {
            const long s = long(f * Cfg::frameSamples + j) - long(Cfg::contextSamples);
            out[f * Cfg::windowSamples + j] = (s >= 0 && size_t(s) < audio.size()) ? audio[s] : 0.0f;
        }
    return out;
}


}   // namespace model::experimental::silerovad

#endif   // EXPERIMENTAL_SILEROVAD_PROCESSING_H
