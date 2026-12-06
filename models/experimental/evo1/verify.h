/*=============================================================================
  Written by   (contributor)
  Verification The comparison with the official Evo-1 code's outputs, which
               mint-reference.py saves (FP32 PyTorch on the CPU, flash-attn's
               masking reproduced, BF16 off). Stage by stage, in forward order, so
               the first stage that goes red names the part that is wrong.

               Tier   what it guards                       FP32        FP16
               EXACT  prompt ids, attention layout,        equal       equal
                      the time row of every Euler step
               HOST   pixels (state: 1e-5) (CPU math,      max 3e-4    max 3e-4
                      the same formulas in another order)
               NET    a tensor out of a GPU stack:         relL2       relL2
                        InternViT output, vision tokens    1e-3        1e-2
                        decoder blocks 0 / 6, the context  2e-3        1e-2
                        state token                        1e-3        1e-2
                        the chunk after every Euler step   1e-3        1e-2
               ACT    the chunk the robot reads            max 5e-3    max 2e-2

               Why: HOST work is a handful of float ops per value, so only rounding
               order differs (the 448 bicubic resample sums its taps in double here,
               in float in torch). NET stacks sum thousands of products in another
               order through 24 + 14 + 8 blocks. Measured on the LIBERO reference
               (M3 Pro, KosmicKrisp): FP32 2e-6 (ViT) .. 8e-4 (context: the attended
               rows' RoPE angles, p * theta in float for p up to ~800, round apart
               from torch's; the masked rows, which skip attention, sit at 1e-6), so
               2e-3 there and 1e-3 elsewhere; FP16 1e-3 .. 2.3e-3, so 1e-2 (~5x).
               The limits were tightened from the first draft (FP16 2e-2 / 5e-2)
               after deliberate faults slipped under them (report: sensitivity).
               Each row also prints max |diff| and the cosine; bits are not asked for.
=============================================================================*/

#ifndef EXPERIMENTAL_EVO1_VERIFY_H
#define EXPERIMENTAL_EVO1_VERIFY_H

#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::evo1 {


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

inline bool allFinite(const std::vector<float>& v)
{
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}


class Verifier
{
    vai::Checkpoint ckpt_;
    bool fp16_;
    bool passed_ = true;

public:
    std::vector<float> stateRaw;   // [robotStateDim]
    std::vector<float> noise;      // [horizon, actionDim], before the mask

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

    uint32_t steps() const { return uint32_t(load("steps").size() / noise.size()); }

    // EXACT ------------------------------------------------------------------------
    void checkPrompt(const std::vector<int>& ids)
    {
        const std::vector<float> expected = load("input_ids");
        size_t firstDiff = 0;
        while (firstDiff < ids.size() && firstDiff < expected.size() && float(ids[firstDiff]) == expected[firstDiff])
            ++firstDiff;
        const bool ok = ids.size() == expected.size() && firstDiff == ids.size();
        verdict(ok, "prompt ids");
        printf("%zu tokens, reference %zu", ids.size(), expected.size());
        if (!ok)
            printf(" (first difference at %zu)", firstDiff);
        printf("\n");
    }

    // order[r]: the prompt index of decoder row r; valid: rows attention reads.
    void checkLayout(const std::vector<uint32_t>& order, uint32_t valid)
    {
        const std::vector<float> mask = load("attention_mask");
        bool ok = order.size() == mask.size();
        for (size_t r = 0; ok && r < order.size(); ++r)
            ok = (mask[order[r]] != 0.0f) == (r < valid);
        verdict(ok, "attention layout");
        printf("%u valid rows of %zu, the masked %zu after them\n", valid, order.size(), order.size() - valid);
    }

    // The time row every Euler step reads.
    void checkTimeRows(const std::vector<uint32_t>& rows)
    {
        const std::vector<float> expected = load("time_rows");
        size_t firstDiff = 0;
        while (firstDiff < rows.size() && firstDiff < expected.size() && float(rows[firstDiff]) == expected[firstDiff])
            ++firstDiff;
        const bool ok = rows.size() == expected.size() && firstDiff == rows.size();
        verdict(ok, "time rows");
        printf("%zu steps, reference %zu", rows.size(), expected.size());
        if (!ok && firstDiff < rows.size() && firstDiff < expected.size())
            printf(" (step %zu: %u, reference %.0f)", firstDiff, rows[firstDiff], expected[firstDiff]);
        printf("\n");
    }

    // HOST -------------------------------------------------------------------------
    // 3e-4 (normalized units): torch's FP32 bicubic-AA itself misses its own FP64 result by up to
    // 2.9e-5 in [0, 1] units (1.3e-4 normalized) on a 1004 x 1020 -> 448 downscale, while this
    // host resize matches the FP64 result to 1e-15 (tests/resize_check, independent review);
    // 1e-4 failed there. One uint8 level is 1.7e-2 normalized, 60x the limit.
    void checkPixels(const std::vector<float>& actual) { reportMax("pixels", actual, load("pixels"), 3e-4); }
    void checkState(const std::vector<float>& actual) { reportMax("normalized state", actual, load("state"), 1e-5); }

    // NET --------------------------------------------------------------------------
    // InternViT's output, ours in tile order: patch m = ((a * G + b) * 4 + dr * 2 + dc)
    // sits at raster (2a + dr) * 2G + 2b + dc of the reference; the class row first.
    void checkVit(const std::vector<float>& actual, uint32_t views, uint32_t side, uint32_t dim)
    {
        const std::vector<float> ref = load("vit_out");
        const uint32_t G = side / 2, rows = 1 + side * side;
        std::vector<float> expected(ref.size());
        for (uint32_t v = 0; v < views; ++v)
        {
            auto copyRow = [&](uint32_t dst, uint32_t src) {
                std::copy_n(
                    ref.data() + (size_t(v) * rows + src) * dim, dim, expected.data() + (size_t(v) * rows + dst) * dim);
            };
            copyRow(0, 0);
            for (uint32_t a = 0; a < G; ++a)
                for (uint32_t b = 0; b < G; ++b)
                    for (uint32_t t = 0; t < 4; ++t)
                        copyRow(1 + (a * G + b) * 4 + t, 1 + (2 * a + t / 2) * side + 2 * b + t % 2);
        }
        report("InternViT output", actual, expected, fp16_ ? 1e-2 : 1e-3);
    }

    // A [rows, dim] tensor in decoder order against the reference's prompt order.
    void checkRows(
        const char* name, const char* key, const std::vector<float>& actual, const std::vector<uint32_t>& order,
        double fp16Limit, size_t valid = 0)
    {
        const std::vector<float> ref = load(key);
        const size_t dim = ref.size() / order.size();
        std::vector<float> expected(ref.size());
        for (size_t r = 0; r < order.size(); ++r)
            std::copy_n(ref.data() + order[r] * dim, dim, expected.data() + r * dim);
        report(name, actual, expected, fp16_ ? fp16Limit : 2e-3);
        if (valid > 0 && valid < order.size() && actual.size() == expected.size())
        {
            const size_t split = valid * dim;
            const Stats a =
                compare({ actual.begin(), actual.begin() + split }, { expected.begin(), expected.begin() + split });
            const Stats m =
                compare({ actual.begin() + split, actual.end() }, { expected.begin() + split, expected.end() });
            printf(
                "         attended rows rel L2 %.2e (max %.3e), masked rows %.2e (max %.3e)\n",
                a.relL2,
                a.maxDiff,
                m.relL2,
                m.maxDiff);
        }
    }

    void check(const char* name, const char* key, const std::vector<float>& actual, double fp16Limit)
    {
        report(name, actual, load(key), fp16_ ? fp16Limit : 1e-3);
    }

    // The head's context must end with the state token. The official LIBERO head barely reads
    // it (dropping the token moves the chunk by rel 1.8e-4, under the FP16 tier; independent
    // review, tests/state_sensitivity.py), so the chunk cannot show it is missing. Checked
    // here directly: block 0's keys have promptTokens + 1 rows, and the last row is
    // in_proj's K part applied (on the host, FP64) to the reference state token.
    // k0: [heads, rows, headDim] as KvProjection writes it.
    void checkStateKey(
        const std::vector<float>& k0, uint32_t heads, uint32_t headDim, uint32_t promptTokens,
        const vai::Checkpoint& weights)
    {
        const uint32_t D = heads * headDim;
        const uint32_t rows = uint32_t(k0.size() / D);
        const vai::Tensor wT(weights["action_head.transformer_blocks.0.attn.in_proj_weight"], vai::Dtype::Fp32);
        const vai::Tensor bT(weights["action_head.transformer_blocks.0.attn.in_proj_bias"], vai::Dtype::Fp32);
        const float* w = static_cast<const float*>(wT.hostData());
        const float* b = static_cast<const float*>(bT.hostData());
        const std::vector<float> s = load("state_token");
        std::vector<float> expected(D), actual(D);
        for (uint32_t o = 0; o < D; ++o)
        {
            double acc = b[D + o];
            for (uint32_t i = 0; i < D; ++i)
                acc += double(w[size_t(D + o) * D + i]) * s[i];
            expected[o] = float(acc);
        }
        if (rows != promptTokens + 1)
        {
            verdict(false, "context rows (+ state)");
            printf("%u rows, expected %u (the prompt and the state token)\n", rows, promptTokens + 1);
            return;
        }
        for (uint32_t h = 0; h < heads; ++h)
            for (uint32_t d = 0; d < headDim; ++d)
                actual[h * headDim + d] = k0[(size_t(h) * rows + rows - 1) * headDim + d];
        report("state key (block 0)", actual, expected, fp16_ ? 1e-2 : 1e-3);
    }

    // steps[k]: the chunk after Euler step k, masked. Every step is checked; the
    // table prints the first, the last and every tenth.
    void checkSteps(const std::vector<std::vector<float>>& steps)
    {
        const std::vector<float> expected = load("steps");
        const size_t size = noise.size();
        if (steps.size() * size != expected.size())
        {
            verdict(false, "Euler steps");
            printf("%zu steps, reference %zu\n", steps.size(), expected.size() / size);
            return;
        }
        double worst = 0.0;
        size_t worstStep = 0;
        bool finite = true;
        for (size_t k = 0; k < steps.size(); ++k)
        {
            const std::vector<float> ref(expected.begin() + k * size, expected.begin() + (k + 1) * size);
            const Stats s = compare(steps[k], ref);
            finite = finite && allFinite(steps[k]);
            if (s.relL2 > worst)
                worst = s.relL2, worstStep = k;
            if (k == 0 || k + 1 == steps.size() || k % 10 == 9)
            {
                const std::string name = "actions after step " + std::to_string(k);
                report(name.c_str(), steps[k], ref, fp16_ ? 1e-2 : 1e-3);
            }
        }
        const double limit = fp16_ ? 1e-2 : 1e-3;
        verdict(worst <= limit && finite, "every Euler step");
        printf(
            "worst rel L2 %.2e at step %zu (limit %.0e), all finite: %s\n",
            worst,
            worstStep,
            limit,
            finite ? "yes" : "NO");
    }

    // ACT --------------------------------------------------------------------------
    void checkActions(const std::vector<float>& normalized, const std::vector<float>& robot)
    {
        reportMax("normalized chunk", normalized, load("actions_norm"), fp16_ ? 2e-2 : 5e-3);
        reportMax("robot actions", robot, load("actions"), fp16_ ? 2e-2 : 5e-3);
    }

    // Same inputs twice -> the same bits.
    void checkDeterminism(const char* name, const std::vector<float>& a, const std::vector<float>& b)
    {
        const bool ok = a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
        verdict(ok, name);
        printf("%s\n", ok ? "bit-identical" : "DIFFERS");
    }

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

    void verdict(bool ok, const char* name)
    {
        passed_ = passed_ && ok;
        printf("  [%s] %-24s ", ok ? " ok " : "FAIL", name);
    }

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
        verdict(s.relL2 <= limit, name);
        printf("rel L2 %.2e (limit %.0e)  max |diff| %.3e  cos %.7f\n", s.relL2, limit, s.maxDiff, s.cosine);
    }

    void reportMax(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double limit)
    {
        const Stats s = compare(actual, expected);
        verdict(s.maxDiff <= limit, name);
        printf("max |diff| %.3e (limit %.0e)  rel L2 %.2e  cos %.7f\n", s.maxDiff, limit, s.relL2, s.cosine);
    }
};


}   // namespace model::experimental::evo1

#endif   // EXPERIMENTAL_EVO1_VERIFY_H
