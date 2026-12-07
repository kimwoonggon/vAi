/*=============================================================================
  Written by   (contributor)
  Verification The comparison with HuggingFace's outputs, which
               huggingface-reference.py saves.

               What has to hold                     FP32        FP16
                 pixels, max |diff|                 1e-6        1e-6
                 prompt ids                         equal       equal
                 image features, relative L2        2e-5        1e-2
                 logits of every step, relative L2  2e-5        2e-2
                 generated ids                      equal       reported only

               Logits are compared up to the first generated id that differs:
               past it the two sides have read different text. Bit equality is not
               asked for, as the two sum in different orders.

               The limits are set without looking at vAi, from HF's own error, 2x
               and rounded up to a 1-2-5 step, measured with
               huggingface-reference.py --floor (teacher-forced on the golden's
               ids) on the calibration goldens cal-a and cal-b of both sizes only
               (conformance.py; no conformance case shares them).
               FP32: the FP32 golden against the same model in FP64. That floor,
               max over the four: features 5.7e-6, logits 7.2e-6.
               FP16 (weights cast at load time, FP16 activations): PyTorch's model
               in float16 on MPS against the FP32 golden. That floor: features
               3.1e-3, logits 7.6e-3. The pixels' limit is a priori; both sides
               decode the same PNG.
=============================================================================*/

#ifndef EXPERIMENTAL_SMOLVLM2_VERIFY_H
#define EXPERIMENTAL_SMOLVLM2_VERIFY_H

#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::smolvlm2 {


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


class Verifier
{
    vai::Checkpoint ckpt_;
    bool fp16_;
    bool passed_ = true;

    std::vector<float> logits_;
    size_t step_ = 0;   // logits compared so far
    double worstLogits_ = 0.0;

public:
    std::vector<uint32_t> viewShape;   // [V, 3, S, S]
    std::vector<uint32_t> promptIds;
    std::vector<uint32_t> tokens;

    Verifier(const std::string& dir, bool fp16)
    : ckpt_(dir)
    , fp16_(fp16)
    , logits_(load("logits"))
    , viewShape(vai::Tensor(ckpt_["pixels"], vai::Dtype::Fp32).shape())
    , promptIds(loadIds("prompt_ids"))
    , tokens(loadIds("tokens"))
    {
        if (tokens.empty())
            throw std::runtime_error("the reference in " + dir + " has no generated tokens");
    }

    void checkPixels(const std::vector<std::vector<float>>& views)
    {
        const std::vector<float> expected = load("pixels");
        std::vector<float> actual;
        for (const auto& view : views)
            actual.insert(actual.end(), view.begin(), view.end());

        double worst = actual.size() == expected.size() ? 0.0 : INFINITY;
        for (size_t i = 0; i < expected.size() && std::isfinite(worst); ++i)
            worst = std::max(worst, std::abs(double(actual[i]) - expected[i]));
        report("pixels", "max |diff|", worst, 1e-6);
    }

    void checkPrompt(const std::vector<int>& ids) { reportEqual("prompt ids", ids, promptIds, true); }

    void checkImageFeatures(const std::vector<float>& actual)
    {
        const std::vector<float> expected = load("image_features");
        const double error =
            actual.size() == expected.size() ? relativeL2(actual.data(), expected.data(), expected.size()) : INFINITY;
        report("image features", "relative L2", error, fp16_ ? 1e-2 : 2e-5);
    }

    // The logits a generated token was picked from, in order from the first. `tokensSoFar`
    // are the ids generated ahead of it.
    void addLogits(const std::vector<float>& actual, const std::vector<int>& tokensSoFar)
    {
        const size_t vocab = logits_.size() / tokens.size();
        if (tokensSoFar.size() != step_ || step_ >= tokens.size())
            return;
        if (!std::equal(tokensSoFar.begin(), tokensSoFar.end(), tokens.begin(), [](int a, uint32_t b) {
                return uint32_t(a) == b;
            }))
            return;
        const double error =
            actual.size() == vocab ? relativeL2(actual.data(), logits_.data() + step_ * vocab, vocab) : INFINITY;
        worstLogits_ = std::max(worstLogits_, error);
        ++step_;
    }

    // Prints the last rows and the verdict. True when everything required held.
    bool finish(const std::vector<int>& generated)
    {
        const std::string name = "logits, " + std::to_string(step_) + " steps";
        report(name.c_str(), "worst relative L2", step_ ? worstLogits_ : INFINITY, fp16_ ? 2e-2 : 2e-5);
        reportEqual("generated ids", generated, tokens, !fp16_);
        printf("Verification %s\n", passed_ ? "PASSED" : "FAILED");
        return passed_;
    }

private:
    std::vector<float> load(const char* key)
    {
        const vai::Tensor tensor(ckpt_[key], vai::Dtype::Fp32);   // on the host only
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }

    std::vector<uint32_t> loadIds(const char* key)
    {
        const std::vector<float> values = load(key);
        return { values.begin(), values.end() };
    }

    // NaN anywhere comes out as infinity, so it can not pass.
    static double relativeL2(const float* actual, const float* expected, size_t n)
    {
        double error = 0.0, norm = 0.0;
        for (size_t i = 0; i < n; ++i)
        {
            const double diff = double(actual[i]) - expected[i];
            error += diff * diff;
            norm += double(expected[i]) * expected[i];
        }
        const double result = std::sqrt(error / norm);
        return std::isfinite(result) ? result : INFINITY;
    }

    void report(const char* name, const char* metric, double value, double limit)
    {
        const bool ok = value <= limit;
        passed_ = passed_ && ok;
        printf("  [%s] %-18s %s %.2e (limit %.0e)\n", ok ? " ok " : "FAIL", name, metric, value, limit);
    }

    void reportEqual(
        const char* name, const std::vector<int>& actual, const std::vector<uint32_t>& expected, bool required)
    {
        size_t same = 0;
        while (same < actual.size() && same < expected.size() && uint32_t(actual[same]) == expected[same])
            ++same;
        const bool ok = same == expected.size() && actual.size() == expected.size();
        if (required)
            passed_ = passed_ && ok;
        printf(
            "  [%s] %-18s %zu of %zu equal from the start, vAi has %zu\n",
            ok         ? " ok "
            : required ? "FAIL"
                       : "diff",
            name,
            same,
            expected.size(),
            actual.size());
    }
};


}   // namespace model::experimental::smolvlm2

#endif   // EXPERIMENTAL_SMOLVLM2_VERIFY_H
