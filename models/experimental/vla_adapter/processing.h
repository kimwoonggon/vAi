/*=============================================================================
  Written by   (contributor)
  Processing   What VLA-Adapter's LIBERO policy step does around the network, on
               the host (experiments/robot/openvla_utils.py:get_vla_action and
               run_libero_eval.process_action): two views, the task and the robot
               state in; the 8 x 7 action chunk out.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_ADAPTER_PROCESSING_H
#define EXPERIMENTAL_VLA_ADAPTER_PROCESSING_H

#include "net.h"
#include "vai/utils/image-processor.h"
#include "vai/utils/tiny-json.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace model::experimental::vla_adapter {


/////////////////////////////////////////////////////////////////////////////////////////
// Views - prepare_images_for_vla, then PrismaticProcessor, per view:
//   [the robot's client: resize_image_for_policy to 224 (a JPEG round trip and TF
//    lanczos3); a view that is 224 x 224 already skips it, as the official one does]
//   center_crop_image: uint8 -> float * (1 / 255) -> tf.image.crop_and_resize of the
//     central sqrt(0.9) x sqrt(0.9) box back to 224 x 224 (bilinear) -> clip [0, 1]
//     -> uint8 by saturate_cast(x * 255.5) (convert_image_dtype, truncating)
//   the processor: TVF.resize to 224 (a no-op on a 224 PIL image), center crop 224
//     (a no-op), to_tensor (/ 255), then two normalizations, stacked as 6 channels:
//     DINOv2's and SigLIP's. The DINOv2 mean / std are the values the checkpoint's
//     preprocessor_config.json saved (ImageNet's, rounded as BF16: 0.484375 ...),
//     which the processor's attributes take over from the TIMM transform.
// A view of another size is resized to 224 with Pillow's LANCZOS here, which is close
// to, but not, the client's TF resize (outside --verify, which feeds 224 views).
/////////////////////////////////////////////////////////////////////////////////////////
constexpr float dinoMean[3] = { 0.484375f, 0.455078125f, 0.40625f };
constexpr float dinoStd[3] = { 0.228515625f, 0.2236328125f, 0.224609375f };
constexpr float siglipMean[3] = { 0.5f, 0.5f, 0.5f };
constexpr float siglipStd[3] = { 0.5f, 0.5f, 0.5f };

// TF's crop_and_resize: separate float multiplies and adds, no fused multiply-add.
// GCC has no scoped form; its targets build with -ffp-contract=off (CMakeLists.txt).
#if defined(__clang__)
    #pragma clang fp contract(off)
#elif defined(_MSC_VER)
    #pragma fp_contract(off)
#endif

// tf.image.crop_and_resize, one image [H, W, 3] in [0, 1], one box (y1, x1, y2, x2) in
// normalized coordinates, bilinear, to [size, size, 3].
inline std::vector<float> cropAndResize(
    const std::vector<float>& hwc, uint32_t H, uint32_t W, float y1, float x1, float y2, float x2, uint32_t size)
{
    std::vector<float> out(size_t(size) * size * 3, 0.0f);
    const float heightScale = size > 1 ? (y2 - y1) * float(H - 1) / float(size - 1) : 0.0f;
    const float widthScale = size > 1 ? (x2 - x1) * float(W - 1) / float(size - 1) : 0.0f;
    for (uint32_t y = 0; y < size; ++y)
    {
        const float inY = size > 1 ? y1 * float(H - 1) + float(y) * heightScale : 0.5f * (y1 + y2) * float(H - 1);
        if (inY < 0 || inY > float(H - 1))
            continue;   // extrapolation_value 0
        const int top = int(std::floor(inY)), bottom = int(std::ceil(inY));
        const float yLerp = inY - float(top);
        for (uint32_t x = 0; x < size; ++x)
        {
            const float inX = size > 1 ? x1 * float(W - 1) + float(x) * widthScale : 0.5f * (x1 + x2) * float(W - 1);
            if (inX < 0 || inX > float(W - 1))
                continue;
            const int left = int(std::floor(inX)), right = int(std::ceil(inX));
            const float xLerp = inX - float(left);
            for (uint32_t c = 0; c < 3; ++c)
            {
                auto at = [&](int yy, int xx) { return hwc[(size_t(yy) * W + xx) * 3 + c]; };
                const float tl = at(top, left), tr = at(top, right), bl = at(bottom, left), br = at(bottom, right);
                const float t = tl + (tr - tl) * xLerp;
                const float b = bl + (br - bl) * xLerp;
                out[(size_t(y) * size + x) * 3 + c] = t + (b - t) * yLerp;
            }
        }
    }
    return out;
}

// center_crop_image (crop_scale 0.9): uint8 HWC in, uint8 HWC out (224 x 224).
inline std::vector<uint8_t> centerCrop(const std::vector<uint8_t>& hwc, uint32_t H, uint32_t W, uint32_t size)
{
    const float scale = float(1.0 / 255.0);   // convert_image_dtype: a multiply by 1 / max
    std::vector<float> f(hwc.size());
    for (size_t i = 0; i < hwc.size(); ++i)
        f[i] = float(hwc[i]) * scale;
    const float side = std::clamp(std::sqrt(0.9f), 0.0f, 1.0f);
    const float offset = (1.0f - side) / 2.0f;
    const std::vector<float> crop = cropAndResize(f, H, W, offset, offset, offset + side, offset + side, size);
    std::vector<uint8_t> out(crop.size());
    for (size_t i = 0; i < crop.size(); ++i)
    {
        const float v = std::clamp(crop[i], 0.0f, 1.0f) * 255.5f;   // float -> uint8: * (max + 0.5), saturate, truncate
        out[i] = uint8_t(std::clamp(v, 0.0f, 255.0f));
    }
    return out;
}

#if defined(__clang__)
    #pragma clang fp contract(on)   // clang's default for C++ (MSVC's /fp:precise is off already)
#endif

// The view as the policy reads it: [6, S, S], DINOv2-normalized RGB then SigLIP-normalized RGB.
inline std::vector<float> viewPixels(const std::vector<uint8_t>& hwc224, const ModelConfig& cfg)
{
    const uint32_t S = cfg.imageSize;
    const std::vector<uint8_t> crop = centerCrop(hwc224, S, S, S);
    const size_t plane = size_t(S) * S;
    std::vector<float> out(6 * plane);
    for (size_t i = 0; i < plane; ++i)
        for (uint32_t c = 0; c < 3; ++c)
        {
            const float v = float(crop[i * 3 + c]) / 255.0f;   // to_tensor
            out[c * plane + i] = (v - dinoMean[c]) / dinoStd[c];
            out[(3 + c) * plane + i] = (v - siglipMean[c]) / siglipStd[c];
        }
    return out;
}

// A view from a file: 224 x 224 as it is; any other size resized first (see above).
inline std::vector<uint8_t> loadView(const std::string& path, const ModelConfig& cfg)
{
    vai::utils::ImageProcessor image(path);
    if (image.outputWidth() != cfg.imageSize || image.outputHeight() != cfg.imageSize)
        image.resize(cfg.imageSize, vai::utils::Resize::LanczosAntialias);
    const std::vector<float>& hwc = image;   // HWC, 0..255
    std::vector<uint8_t> out(hwc.size());
    for (size_t i = 0; i < hwc.size(); ++i)
        out[i] = uint8_t(std::clamp(std::lround(hwc[i]), 0l, 255l));
    return out;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Prompt - get_vla_action's use_minivlm prompt, Qwen's chat template written out:
//   "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful
//    assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to
//    {task.lower()}?<|im_end|>\n<|im_start|>assistant\n"
// tokenized with no BOS (Qwen2.5 adds none). predict_action appends 64 placeholders
// (id 1, their embeddings replaced by the action queries) and the stop id 2.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<int> promptTokens(const vai::utils::Tokenizer& tokenizer, const std::string& task)
{
    std::string lower = task;
    for (char& ch : lower)
        ch = char(std::tolower(static_cast<unsigned char>(ch)));
    const std::string text =
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
        "assistant.<|im_end|>\n<|im_start|>user\nWhat action should the robot take to " +
        lower + "?<|im_end|>\n<|im_start|>assistant\n";
    return tokenizer.encode(text);
}


/////////////////////////////////////////////////////////////////////////////////////////
// Normalizer - dataset_statistics.json's q01 / q99 of the suite (BOUNDS_Q99):
//   proprio: clip(2 (x - q01) / (q99 - q01 + 1e-8) - 1, -1, 1)   (no mask: every dim)
//   action:  0.5 (a + 1) (q99 - q01 + 1e-8) + q01 where mask, else a as it is
//            (LIBERO: the gripper, the 7th dim, is not normalized)
// In double, as numpy computes it, then float.
/////////////////////////////////////////////////////////////////////////////////////////
struct Normalizer
{
    std::vector<double> proprioLow, proprioHigh, actionLow, actionHigh;
    std::vector<bool> actionMask;

    static Normalizer load(const std::string& path, const std::string& suiteKey)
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
            std::vector<double> out;
            sj_Value v;
            while (sj_iter_array(&r, arr, &v))
                out.push_back(std::strtod(std::string(v.start, v.end).c_str(), nullptr));
            return out;
        };

        Normalizer n;
        sj_Reader r = sj_reader(json.data(), json.size());
        sj_Value root = sj_read(&r), key, suite;
        while (sj_iter_object(&r, root, &key, &suite))
        {
            if (!equals(key, suiteKey.c_str()))
                continue;
            sj_Value field, stats;
            while (sj_iter_object(&r, suite, &field, &stats))
            {
                const bool proprio = equals(field, "proprio");
                if (!proprio && !equals(field, "action"))
                    continue;
                sj_Value which, arr;
                while (sj_iter_object(&r, stats, &which, &arr))
                {
                    if (equals(which, "q01"))
                        (proprio ? n.proprioLow : n.actionLow) = numbers(r, arr);
                    else if (equals(which, "q99"))
                        (proprio ? n.proprioHigh : n.actionHigh) = numbers(r, arr);
                    else if (!proprio && equals(which, "mask"))
                    {
                        sj_Value v;
                        while (sj_iter_array(&r, arr, &v))
                            n.actionMask.push_back(equals(v, "true"));
                    }
                }
            }
        }
        if (n.proprioLow.empty() || n.proprioHigh.empty() || n.actionLow.empty() || n.actionHigh.empty())
            throw std::runtime_error(path + ": no q01 / q99 for " + suiteKey);
        if (n.actionMask.empty())
            n.actionMask.assign(n.actionLow.size(), true);
        return n;
    }

    std::vector<float> normalizeProprio(const std::vector<float>& raw) const
    {
        if (raw.size() != proprioLow.size())
            throw std::invalid_argument("vla_adapter: the state does not have the statistics' dims");
        std::vector<float> out(raw.size());
        for (size_t i = 0; i < raw.size(); ++i)
            out[i] = float(std::clamp(
                2.0 * (double(raw[i]) - proprioLow[i]) / (proprioHigh[i] - proprioLow[i] + 1e-8) - 1.0, -1.0, 1.0));
        return out;
    }

    // normalized [chunk, dims] -> the robot's [chunk, dims]
    std::vector<float> unnormalizeActions(const std::vector<float>& normalized) const
    {
        const size_t dims = actionLow.size();
        std::vector<float> out(normalized.size());
        for (size_t i = 0; i < normalized.size(); ++i)
        {
            const size_t d = i % dims;
            const double a = normalized[i];
            out[i] =
                actionMask[d]
                    ? float(0.5 * (a + 1.0) * (actionHigh[d] - actionLow[d] + 1e-8) + actionLow[d])
                    : float(a);
        }
        return out;
    }
};

// run_libero_eval.process_action: the gripper (last dim) 2x - 1, binarized by its sign,
// then flipped (the dataset's 0 = close / 1 = open back to LIBERO's -1 = open / +1 = close).
inline std::vector<float> envActions(std::vector<float> actions, uint32_t dims)
{
    for (size_t i = dims - 1; i < actions.size(); i += dims)
    {
        const double g = 2.0 * (double(actions[i]) - 0.0) / (1.0 - 0.0) - 1.0;
        actions[i] = -float((g > 0) - (g < 0));
    }
    return actions;
}


}   // namespace model::experimental::vla_adapter

#endif   // EXPERIMENTAL_VLA_ADAPTER_PROCESSING_H
