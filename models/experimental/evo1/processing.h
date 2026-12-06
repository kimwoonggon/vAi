/*=============================================================================
  Written by   (contributor)
  Processing   What Evo-1's embedder and LIBERO server do around the network, on the
               host: the views, the prompt, the state in; the chunk out.
=============================================================================*/

#ifndef EXPERIMENTAL_EVO1_PROCESSING_H
#define EXPERIMENTAL_EVO1_PROCESSING_H

#include "net.h"
#include "vai/utils/image-processor.h"
#include "vai/utils/tiny-json.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace model::experimental::evo1 {


/////////////////////////////////////////////////////////////////////////////////////////
// Flow-matching noise - Uniform[-1, 1) as torch.rand * 2 - 1, from splitmix64. A chunk
// is only as reproducible as its noise, so the seed is the caller's.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> sampleNoise(size_t count, uint64_t seed)
{
    uint64_t state = seed;
    std::vector<float> noise(count);
    for (float& v : noise)
    {
        state += 0x9E3779B97F4A7C15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        v = float((z >> 40) * 0x1.0p-24) * 2.0f - 1.0f;   // 24 bits, as torch.rand's float
    }
    return noise;
}

// The action mask: the padded dims of every action start (and stay) at 0.
inline std::vector<float> maskActions(std::vector<float> chunk, const ModelConfig& cfg)
{
    for (size_t i = 0; i < chunk.size(); ++i)
        if (i % cfg.actionDim >= cfg.robotActionDim)
            chunk[i] = 0.0f;
    return chunk;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Views - Evo-1's InternVL3Embedder._preprocess_images, one tile per view (max_num 1):
//   to_tensor (uint8 / 255) -> torchvision's float bicubic resize with antialias to
//   448 x 448 (aspect ratio not kept; skipped when the view is 448 already), unclamped
//   -> (x - mean) / std with ImageNet's mean and std.
// An absent view is black: 0 before the normalization.
/////////////////////////////////////////////////////////////////////////////////////////
constexpr float imagenetMean[3] = { 0.485f, 0.456f, 0.406f };
constexpr float imagenetStd[3] = { 0.229f, 0.224f, 0.225f };

// torch's _upsample_bicubic2d_aa along one axis (PIL's kernel, a = -0.5, weights
// normalized over the taps inside the image): taps and weights per output index.
struct AaTaps
{
    std::vector<uint32_t> start, count;
    std::vector<std::vector<double>> weights;
};

inline AaTaps bicubicAaTaps(uint32_t in, uint32_t out)
{
    auto filter = [](double x) {
        constexpr double a = -0.5;
        x = std::abs(x);
        if (x < 1.0)
            return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0)
            return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };
    const double scale = double(in) / out;
    const double support = 2.0 * std::max(scale, 1.0);
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;

    AaTaps taps;
    for (uint32_t i = 0; i < out; ++i)
    {
        const double center = scale * (i + 0.5);
        const int64_t xmin = std::max<int64_t>(int64_t(center - support + 0.5), 0);
        const int64_t xsize = std::min<int64_t>(int64_t(center + support + 0.5), in) - xmin;
        std::vector<double> w(static_cast<size_t>(xsize));
        double total = 0.0;
        for (int64_t j = 0; j < xsize; ++j)
            total += w[size_t(j)] = filter((double(j + xmin) - center + 0.5) * invscale);
        for (double& v : w)
            v = total != 0.0 ? v / total : 0.0;
        taps.start.push_back(uint32_t(xmin));
        taps.count.push_back(uint32_t(xsize));
        taps.weights.push_back(std::move(w));
    }
    return taps;
}

// Width first, then height, as torch's separable pass runs.
inline std::vector<float> bicubicAaResize(
    const std::vector<float>& chw, uint32_t channels, uint32_t inH, uint32_t inW, uint32_t outH, uint32_t outW)
{
    const AaTaps tx = bicubicAaTaps(inW, outW), ty = bicubicAaTaps(inH, outH);
    std::vector<float> mid(size_t(channels) * inH * outW), out(size_t(channels) * outH * outW);
    for (uint32_t c = 0; c < channels; ++c)
        for (uint32_t y = 0; y < inH; ++y)
            for (uint32_t x = 0; x < outW; ++x)
            {
                const float* row = chw.data() + (size_t(c) * inH + y) * inW + tx.start[x];
                double acc = 0.0;
                for (uint32_t j = 0; j < tx.count[x]; ++j)
                    acc += tx.weights[x][j] * row[j];
                mid[(size_t(c) * inH + y) * outW + x] = float(acc);
            }
    for (uint32_t c = 0; c < channels; ++c)
        for (uint32_t y = 0; y < outH; ++y)
            for (uint32_t x = 0; x < outW; ++x)
            {
                double acc = 0.0;
                for (uint32_t j = 0; j < ty.count[y]; ++j)
                    acc += ty.weights[y][j] * mid[(size_t(c) * inH + ty.start[y] + j) * outW + x];
                out[(size_t(c) * outH + y) * outW + x] = float(acc);
            }
    return out;
}

inline void normalizeView(std::vector<float>& chw, uint32_t size)
{
    const size_t plane = size_t(size) * size;
    for (uint32_t c = 0; c < 3; ++c)
        for (size_t i = 0; i < plane; ++i)
            chw[c * plane + i] = (chw[c * plane + i] - imagenetMean[c]) / imagenetStd[c];
}

// [3, imageSize, imageSize], CHW, normalized.
inline std::vector<float> loadView(const std::string& path, const ModelConfig& cfg)
{
    const uint32_t size = cfg.imageSize;
    vai::utils::ImageProcessor image(path);
    const uint32_t w = image.outputWidth();
    const uint32_t h = image.outputHeight();
    std::vector<float> chw = image.chw();   // 0..255
    for (float& v : chw)
        v = v / 255.0f;
    if (w != size || h != size)
        chw = bicubicAaResize(chw, 3, h, w, size, size);
    normalizeView(chw, size);
    return chw;
}

inline std::vector<float> blackView(const ModelConfig& cfg)
{
    std::vector<float> chw(3 * size_t(cfg.imageSize) * cfg.imageSize, 0.0f);
    normalizeView(chw, cfg.imageSize);
    return chw;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Prompt - the embedder's template, no chat template:
//   "Image-1: <img><IMG_CONTEXT> x 256</img>\nImage-2: ...\nImage-3: ...\n{task.strip()}"
// tokenized and right-padded with <|endoftext|> to max_length 1024 (truncation would
// cut into the text; the prompt is refused instead).
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<int> promptTokens(
    const vai::utils::Tokenizer& tokenizer, const std::string& task, const ModelConfig& cfg)
{
    std::string text;
    for (uint32_t i = 0; i < cfg.views; ++i)
    {
        text += "Image-" + std::to_string(i + 1) + ": <img>";
        for (uint32_t k = 0; k < cfg.tokensPerImage(); ++k)
            text += "<IMG_CONTEXT>";
        text += "</img>\n";
    }
    const size_t first = task.find_first_not_of(" \t\n\r\f\v");
    const size_t last = task.find_last_not_of(" \t\n\r\f\v");
    text += first == std::string::npos ? std::string() : task.substr(first, last - first + 1);

    std::vector<int> ids = tokenizer.encode(text);
    if (ids.size() >= cfg.promptTokens)
        throw std::invalid_argument("evo1: the prompt does not fit max_text_length (1024 tokens)");
    ids.resize(cfg.promptTokens, int(cfg.padId));
    return ids;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Normalizer - norm_stats.json's min/max for one arm (the server's BOUNDS type):
//   state:  2 (x - min) / (max - min + 1e-8) - 1, clamped to [-1, 1], zero-padded to 24
//   action: (a + 1) / 2 (max - min + 1e-8) + min, the robot's first dims kept
/////////////////////////////////////////////////////////////////////////////////////////
struct Normalizer
{
    static constexpr float eps = 1e-8f;
    std::vector<float> stateMin, stateMax, actionMin, actionMax;

    static Normalizer load(const std::string& path, const std::string& armKey)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("cannot open " + path);
        std::string json{ std::istreambuf_iterator<char>(file), {} };

        using namespace tinyjson;
        auto equals = [](const sj_Value& v, const char* s) {
            return size_t(v.end - v.start) == std::strlen(s) && std::equal(v.start, v.end, s);
        };
        auto numbers = [](sj_Reader& r, sj_Value arr) {
            std::vector<float> out;
            sj_Value v;
            while (sj_iter_array(&r, arr, &v))
                out.push_back(std::strtof(std::string(v.start, v.end).c_str(), nullptr));
            return out;
        };

        Normalizer n;
        sj_Reader r = sj_reader(json.data(), json.size());
        sj_Value root = sj_read(&r), key, arm;
        while (sj_iter_object(&r, root, &key, &arm))
        {
            if (!equals(key, armKey.c_str()))
                continue;
            sj_Value field, stats;
            while (sj_iter_object(&r, arm, &field, &stats))
            {
                const bool state = equals(field, "observation.state");
                if (!state && !equals(field, "action"))
                    continue;
                sj_Value which, arr;
                while (sj_iter_object(&r, stats, &which, &arr))
                {
                    if (equals(which, "min"))
                        (state ? n.stateMin : n.actionMin) = numbers(r, arr);
                    else if (equals(which, "max"))
                        (state ? n.stateMax : n.actionMax) = numbers(r, arr);
                }
            }
        }
        if (n.stateMin.empty() || n.stateMax.empty() || n.actionMin.empty() || n.actionMax.empty())
            throw std::runtime_error(path + ": no min/max for " + armKey);
        return n;
    }

    std::vector<float> normalizeState(const std::vector<float>& raw, uint32_t padded) const
    {
        if (raw.size() > stateMin.size())
            throw std::invalid_argument("evo1: the state has more dims than norm_stats.json");
        std::vector<float> out(padded, 0.0f);
        for (size_t i = 0; i < raw.size(); ++i)
            out[i] = std::clamp(2.0f * (raw[i] - stateMin[i]) / (stateMax[i] - stateMin[i] + eps) - 1.0f, -1.0f, 1.0f);
        return out;
    }

    // normalized [horizon, padded] -> the robot's [horizon, actionMin.size()].
    std::vector<float> unnormalizeActions(const std::vector<float>& normalized, uint32_t padded) const
    {
        const size_t dims = actionMin.size(), horizon = normalized.size() / padded;
        std::vector<float> out(horizon * dims);
        for (size_t t = 0; t < horizon; ++t)
            for (size_t d = 0; d < dims; ++d)
                out[t * dims + d] =
                    (normalized[t * padded + d] + 1.0f) / 2.0f * (actionMax[d] - actionMin[d] + eps) + actionMin[d];
        return out;
    }
};


}   // namespace model::experimental::evo1

#endif   // EXPERIMENTAL_EVO1_PROCESSING_H
