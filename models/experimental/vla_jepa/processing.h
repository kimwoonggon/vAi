/*=============================================================================
  Written by   (contributor)
  Processing   VLA-JEPA's host side: the flow-matching noise, the camera views as
               Qwen3-VL sees them, the prompt, and LeRobot's normalizer.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_JEPA_PROCESSING_H
#define EXPERIMENTAL_VLA_JEPA_PROCESSING_H

#include "net.h"
#include "vai/engine/weights.h"
#include "vai/utils/image-processor.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

namespace model::experimental::vla_jepa {


/////////////////////////////////////////////////////////////////////////////////////////
// Flow-matching noise - splitmix64 through Box-Muller. A sampled chunk is only as
// reproducible as the noise it started from, so the seed is the caller's.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> sampleNoise(size_t count, uint64_t seed)
{
    auto next = [state = seed]() mutable {
        state += 0x9E3779B97F4A7C15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return (z >> 11) * 0x1.0p-53;   // [0, 1), 53 significant bits
    };

    std::vector<float> noise(count);
    for (size_t i = 0; i < count; i += 2)
    {
        const double u1 = std::max(next(), 1e-12);
        const double u2 = next();
        const double r = std::sqrt(-2.0 * std::log(u1));
        const double theta = 2.0 * std::numbers::pi_v<double> * u2;
        noise[i] = float(r * std::cos(theta));
        if (i + 1 < count)
            noise[i + 1] = float(r * std::sin(theta));
    }
    return noise;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Camera views - what VLA-JEPA hands Qwen3-VL, and what Qwen3-VL's processor does to it
//
// 1. The frame as float in [0, 1] (uint8 / 255), resized to resize_images_to (224 x 224)
//    by F.interpolate(mode="area"): adaptive average pooling, output pixel i averaging
//    input pixels floor(i * in / out) .. ceil((i + 1) * in / out) - 1 on each axis.
// 2. Qwen3-VL's smart_resize: sides rounded to multiples of 32, then scaled up while the
//    area is under min_pixels (shortest_edge 65536 = 256^2), so 224 x 224 becomes
//    256 x 256, by torchvision's float bicubic with antialias (PIL's kernel, a = -0.5,
//    weights normalized over the taps inside the image), unclamped.
// 3. (x - 0.5) / 0.5, to [-1, 1].
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> areaResize(const std::vector<float>& chw, uint32_t channels, uint32_t inH, uint32_t inW,
                                     uint32_t outH, uint32_t outW)
{
    std::vector<float> out(size_t(channels) * outH * outW);
    for (uint32_t c = 0; c < channels; ++c)
        for (uint32_t oy = 0; oy < outH; ++oy)
        {
            const uint32_t y0 = uint32_t(uint64_t(oy) * inH / outH);
            const uint32_t y1 = uint32_t((uint64_t(oy + 1) * inH + outH - 1) / outH);
            for (uint32_t ox = 0; ox < outW; ++ox)
            {
                const uint32_t x0 = uint32_t(uint64_t(ox) * inW / outW);
                const uint32_t x1 = uint32_t((uint64_t(ox + 1) * inW + outW - 1) / outW);
                float sum = 0.0f;
                for (uint32_t y = y0; y < y1; ++y)
                    for (uint32_t x = x0; x < x1; ++x)
                        sum += chw[(size_t(c) * inH + y) * inW + x];
                out[(size_t(c) * outH + oy) * outW + ox] = sum / float((y1 - y0) * (x1 - x0));
            }
        }
    return out;
}

// Qwen2-VL's smart_resize (factor = patch * merge), for one side of a square.
inline uint32_t smartResize(uint32_t side, uint32_t factor = 32, uint64_t minPixels = 65536,
                            uint64_t maxPixels = 16777216)
{
    uint32_t bar = uint32_t(std::nearbyint(double(side) / factor)) * factor;
    if (uint64_t(bar) * bar > maxPixels)
        bar = std::max(factor, uint32_t(std::floor(side / (side / std::sqrt(double(maxPixels))) / factor)) * factor);
    else if (uint64_t(bar) * bar < minPixels)
        bar = uint32_t(std::ceil(side * std::sqrt(double(minPixels) / (double(side) * side)) / factor)) * factor;
    return bar;
}

// torch's _upsample_bicubic2d_aa along one axis: taps and weights per output index.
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
inline std::vector<float> bicubicAaResize(const std::vector<float>& chw, uint32_t channels, uint32_t inH,
                                          uint32_t inW, uint32_t outH, uint32_t outW)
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

// [3, visionSize, visionSize] in [-1, 1], CHW.
inline std::vector<float> loadView(const std::string& path, const ModelConfig& cfg)
{
    const uint32_t size = cfg.imageSize;
    if (smartResize(size) != cfg.visionSize)
        throw std::logic_error("vla_jepa: ModelConfig::visionSize disagrees with Qwen3-VL's smart_resize");

    vai::utils::ImageProcessor image(path);
    const uint32_t w = image.outputWidth();
    const uint32_t h = image.outputHeight();
    std::vector<float> chw = image.chw();   // 0..255
    for (float& v : chw)
        v = v / 255.0f;
    if (w != size || h != size)
        chw = areaResize(chw, 3, h, w, size, size);
    if (cfg.visionSize != size)
        chw = bicubicAaResize(chw, 3, size, size, cfg.visionSize, cfg.visionSize);
    for (float& v : chw)
        v = (v - 0.5f) / 0.5f;
    return chw;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Prompt - LeRobot's template in one user turn of Qwen3-VL's chat template, the
// images ahead of the text and the reply opened (add_generation_prompt):
//
//   Your task is {instruction}. Infer the temporal dynamics from frames {actions} and
//   produce the corresponding policy actions {e_actions}.
//
// {actions}: <|action_0|> x 8, <|action_1|> x 8, <|action_2|> x 8 (num_video_frames /
// tubelet - 1 steps of num_action_tokens_per_timestep), and {e_actions}: 32 x
// <|embodied_action|>. LeRobot adds those 29 tokens to the stock tokenizer as special
// tokens (<|action_0..27|> then <|embodied_action|>, ids from 151669 on), so the text
// between them tokenizes on its own, as here, and each of them is its id.
/////////////////////////////////////////////////////////////////////////////////////////
struct PromptSpec
{
    uint32_t actionTokenBase = 151669;   // <|action_0|>; <|embodied_action|> follows <|action_27|>
    uint32_t actionSteps = 3;            // num_video_frames / jepa_tubelet_size - 1
    uint32_t tokensPerStep = 8;          // num_action_tokens_per_timestep
};

inline std::vector<int> promptTokens(
    const vai::utils::Tokenizer& tokenizer, const std::string& instruction, const ModelConfig& cfg,
    const PromptSpec& spec = {})
{
    std::vector<int> ids;
    auto text = [&](const std::string& s) {
        const std::vector<int> part = tokenizer.encode(s);
        ids.insert(ids.end(), part.begin(), part.end());
    };

    std::string head = "<|im_start|>user\n";
    for (uint32_t i = 0; i < cfg.cameras; ++i)
        head += "<|vision_start|><|image_pad|><|vision_end|>";
    text(head + "Your task is " + instruction + ". Infer the temporal dynamics from frames ");

    for (uint32_t k = 0; k < spec.actionSteps; ++k)
        ids.insert(ids.end(), spec.tokensPerStep, int(spec.actionTokenBase + k));
    text(" and produce the corresponding policy actions ");
    ids.insert(ids.end(), cfg.condTokens, int(cfg.embodiedTokenId));
    text(".<|im_end|>\n<|im_start|>assistant\n");

    // Each <|image_pad|> becomes tokensPerImage of them, one per token the merger hands an image.
    std::vector<int> expanded;
    expanded.reserve(ids.size() + cfg.cameras * cfg.tokensPerImage());
    for (int id : ids)
    {
        if (uint32_t(id) == cfg.imageTokenId)
            expanded.insert(expanded.end(), cfg.tokensPerImage(), id);
        else
            expanded.push_back(id);
    }
    return expanded;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Normalizer - LeRobot's statistics: the state in mean/std, the action in min/max, and
// the LIBERO post-processing (policy_postprocessor.json):
//   clip to [-1, 1]; gripper (dim 6) snapped to {0, 1} at 0.5; min/max unnormalize
//   (a + 1) / 2 * (max - min) + min; gripper binarized to 1 - 2 * (a > 0.5), +1 open, -1 close.
/////////////////////////////////////////////////////////////////////////////////////////
struct Normalizer
{
    static constexpr float eps = 1e-8f;
    static constexpr uint32_t gripperDim = 6;
    static constexpr float gripperThreshold = 0.5f;

    std::vector<float> stateMean, stateStd, actionMin, actionMax;

    static Normalizer load(const vai::Checkpoint& ckpt)
    {
        auto values = [&](const char* key) {
            const vai::Tensor t(ckpt[key], vai::Dtype::Fp32);
            const float* v = static_cast<const float*>(t.hostData());
            return std::vector<float>(v, v + t.numElements());
        };
        return {
            .stateMean = values("observation.state.mean"),
            .stateStd = values("observation.state.std"),
            .actionMin = values("action.min"),
            .actionMax = values("action.max"),
        };
    }

    std::vector<float> normalizeState(const std::vector<float>& raw) const
    {
        std::vector<float> out(raw.size());
        for (size_t i = 0; i < raw.size(); ++i)
            out[i] = (raw[i] - stateMean[i]) / (stateStd[i] + eps);
        return out;
    }

    // normalized [chunk, actionDim] -> the robot's actions, same shape.
    std::vector<float> postprocess(const std::vector<float>& normalized) const
    {
        const size_t dims = actionMin.size();
        std::vector<float> out(normalized.size());
        for (size_t i = 0; i < normalized.size(); ++i)
        {
            const size_t d = i % dims;
            float a = std::clamp(normalized[i], -1.0f, 1.0f);
            if (d == gripperDim)
                a = a >= gripperThreshold ? 1.0f : 0.0f;
            float denom = actionMax[d] - actionMin[d];
            if (denom == 0.0f)
                denom = eps;
            a = (a + 1.0f) / 2.0f * denom + actionMin[d];
            if (d == gripperDim)
                a = 1.0f - 2.0f * (a > gripperThreshold ? 1.0f : 0.0f);
            out[i] = a;
        }
        return out;
    }
};


}   // namespace model::experimental::vla_jepa

#endif   // EXPERIMENTAL_VLA_JEPA_PROCESSING_H
