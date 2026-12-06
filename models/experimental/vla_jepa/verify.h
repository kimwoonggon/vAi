/*=============================================================================
  Written by   (contributor)
  Verification The comparison with LeRobot's outputs, which lerobot-reference.py
               saves (FP32 PyTorch on the CPU, BF16 autocast off).

               What has to hold (relative L2 unless noted)     FP32    FP16
                 pixels, max |diff|                            1e-5    1e-5
                 prompt ids                                    equal   equal
                 image tokens, DeepStack taps                  1e-4    2e-2
                 decoder block 0 and block 13 outputs          1e-4    5e-2
                 conditioning tokens (block 27, 32 rows)       1e-4    5e-2
                 DiT prefix (state token, 32 queries)          1e-5    5e-3
                 actions after every Euler step                1e-4    5e-2
                 normalized actions, max |diff|                5e-4    5e-2
                 robot actions, max |diff|                     5e-4    5e-2

               FP32 limits sit ~20x above the worst error seen over five input sets
               (<= 6e-6 rel L2): FP32 sums in another order differ by ~1e-6 after 28
               blocks, a wrong timestep bucket (t + 1) already moves the chunk by ~5e-3.
               The DiT prefix gets its own row: the policy hardly reacts to the state,
               so a state-path bug moves the FP16 actions less than FP16 noise does.

               Every row also prints max |diff| and the cosine similarity. Bit
               equality is not asked for, as the two sum in different orders. The
               robot's gripper is binarized, so a normalized gripper value near the
               0.5 threshold could flip it; the report names such a flip.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_JEPA_VERIFY_H
#define EXPERIMENTAL_VLA_JEPA_VERIFY_H

#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::vla_jepa {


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

public:
    std::vector<float> stateRaw;   // [stateDim], as the robot gives it
    std::vector<float> noise;      // [actionChunk, actionDim]

    Verifier(const std::string& dir, bool fp16)
    : ckpt_(dir)
    , fp16_(fp16)
    , stateRaw(load("state_raw"))
    , noise(load("noise"))
    {
    }

    std::vector<float> load(const char* key) const
    {
        const vai::Tensor tensor(ckpt_[key], vai::Dtype::Fp32);   // on the host only
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }

    bool has(const char* key) const { return ckpt_.contains(key); }

    void checkPixels(const std::vector<float>& actual) { reportMax("pixels", actual, load("pixels"), 1e-5); }

    void checkState(const std::vector<float>& actual) { reportMax("normalized state", actual, load("state"), 1e-5); }

    void checkPrompt(const std::vector<int>& ids)
    {
        const std::vector<float> expected = load("prompt_ids");
        size_t firstDiff = 0;
        while (firstDiff < ids.size() && firstDiff < expected.size() && float(ids[firstDiff]) == expected[firstDiff])
            ++firstDiff;
        const bool ok = ids.size() == expected.size() && firstDiff == ids.size();
        passed_ = passed_ && ok;
        printf("  [%s] %-22s %zu tokens, reference %zu", ok ? " ok " : "FAIL", "prompt ids", ids.size(),
               expected.size());
        if (!ok)
            printf(" (first difference at %zu)", firstDiff);
        printf("\n");
    }

    // A stage's tensor; rel L2 limit for FP32 and FP16.
    void check(const char* name, const char* key, const std::vector<float>& actual, double fp32, double fp16)
    {
        report(name, actual, load(key), fp16_ ? fp16 : fp32);
    }

    // Block 0's output as the decoder holds it: DeepStack's first tap is added in place
    // at the image rows (IndexCopy accumulate into the block's own buffer), so the
    // reference's block-0 hook output gets the same add before the comparison.
    void checkBlock0(const std::vector<float>& actual, const std::vector<int>& ids, uint32_t imageTokenId)
    {
        std::vector<float> expected = load("hidden_layer0");
        const std::vector<float> deep = load("deepstack0");
        const size_t D = expected.size() / ids.size();
        size_t k = 0;
        for (size_t n = 0; n < ids.size(); ++n)
            if (uint32_t(ids[n]) == imageTokenId)
            {
                for (size_t j = 0; j < D; ++j)
                    expected[n * D + j] += deep[k * D + j];
                ++k;
            }
        report("decoder block 0 (+deep)", actual, expected, fp16_ ? 5e-2 : 1e-4);
    }

    // steps: the actions after every Euler step, each [actionChunk, actionDim].
    void checkSteps(const std::vector<std::vector<float>>& steps)
    {
        const std::vector<float> expected = load("steps");
        const size_t size = noise.size();
        for (size_t k = 0; k < steps.size(); ++k)
        {
            const std::string name = "actions after step " + std::to_string(k);
            report(name.c_str(), steps[k], { expected.begin() + k * size, expected.begin() + (k + 1) * size },
                   fp16_ ? 5e-2 : 1e-4);
        }
    }

    void checkActions(const std::vector<float>& normalized, const std::vector<float>& robot)
    {
        reportMax("normalized actions", normalized, load("actions_norm"), fp16_ ? 5e-2 : 5e-4);
        const std::vector<float> expected = load("actions");
        reportMax("robot actions", robot, expected, fp16_ ? 5e-2 : 5e-4);

        const std::vector<float> norm = load("actions_norm");
        const size_t dims = 7;
        for (size_t t = 0; t * dims < norm.size(); ++t)
        {
            const size_t g = t * dims + 6;
            if (std::abs(norm[g] - 0.5f) < 0.05f)
                printf("         note: step %zu's gripper (%.4f) sits near the 0.5 threshold\n", t, norm[g]);
        }
    }

    // Prints the verdict. True when everything held.
    bool finish() const
    {
        printf("Verification %s\n", passed_ ? "PASSED" : "FAILED");
        return passed_;
    }

private:
    struct Stats
    {
        double maxDiff = INFINITY, relL2 = INFINITY, cosine = 0.0;
    };

    static Stats compare(const std::vector<float>& actual, const std::vector<float>& expected)
    {
        Stats s;
        if (actual.size() != expected.size())
            return s;
        double maxDiff = 0.0, err = 0.0, norm = 0.0, dot = 0.0, aa = 0.0;
        for (size_t i = 0; i < expected.size(); ++i)
        {
            const double a = actual[i], e = expected[i], d = a - e;
            if (!std::isfinite(d))
                return s;
            maxDiff = std::max(maxDiff, std::abs(d));
            err += d * d;
            norm += e * e;
            dot += a * e;
            aa += a * a;
        }
        s.maxDiff = maxDiff;
        s.relL2 = norm > 0 ? std::sqrt(err / norm) : std::sqrt(err);
        s.cosine = (norm > 0 && aa > 0) ? dot / std::sqrt(norm * aa) : (err == 0 ? 1.0 : 0.0);
        return s;
    }

    void report(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double limit)
    {
        const Stats s = compare(actual, expected);
        const bool ok = s.relL2 <= limit;
        passed_ = passed_ && ok;
        printf("  [%s] %-22s rel L2 %.2e (limit %.0e)  max |diff| %.3e  cos %.7f\n", ok ? " ok " : "FAIL", name,
               s.relL2, limit, s.maxDiff, s.cosine);
    }

    void reportMax(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double limit)
    {
        const Stats s = compare(actual, expected);
        const bool ok = s.maxDiff <= limit;
        passed_ = passed_ && ok;
        printf("  [%s] %-22s max |diff| %.3e (limit %.0e)  rel L2 %.2e  cos %.7f\n", ok ? " ok " : "FAIL", name,
               s.maxDiff, limit, s.relL2, s.cosine);
    }
};


}   // namespace model::experimental::vla_jepa

#endif   // EXPERIMENTAL_VLA_JEPA_VERIFY_H
