/*=============================================================================
  Written by   (contributor)
  Verification The comparison with the official VLA-Adapter code's outputs, which
               openhelix-reference.py saves (FP32 PyTorch on the CPU, the BF16
               casts of the policy step off). Stage by stage, in forward order, so
               the first stage that goes red names the part that is wrong.

               Tier   what it guards                        FP32        FP16
               EXACT  prompt ids, the LLM's id list, the    equal       equal
                      head's row layout (P, 512, 512+P-1, N)
               HOST   pixels (center crop, 6-ch norm)       max 1e-5    max 1e-5
                      normalized proprio, unnormalized and  max 1e-6    max 1e-6
                      env actions (from the reference chunk)
               NET    rel L2 of a tensor out of a GPU stack (limit / measured):
                        head block, random weights          3e-6 / 5.7e-7   2.5e-3 / 4.6e-4
                        DINOv2 / SigLIP features            5e-5 / 1.0e-5   2e-2 / 3.4e-3
                        projector                           3e-5 / 5.1e-6   1.5e-2 / 2.5e-3
                        LLM embeds, hidden_states 1/12/23/24 3e-5 / 6.5e-6   1.5e-2 / 2.7e-3
                        proprio token                       5e-7 / 9.7e-8   1.5e-3 / 2.3e-4
                        head x0, blocks 0 / 1 / 22          1e-5 / 1.9e-6   2.5e-3 / 4.6e-4
                        head block 11                       2e-5 / 3.8e-6   2e-2 / 3.4e-3
               ACT    max |diff| of the normalized chunk    5e-5 / 1.4e-5   2e-2 / 1.05e-2
                      (measured: the worst of the sample and three 224-px held-out dumps,
                      h1 = OOD views + clipped proprio; the FP16 limit stays under
                      what the official BF16 deployment itself moves the chunk,
                      max 2.5e-2 / 2.7e-2 on the sample / h1)

               Why: HOST work is the official formulas in the same float order
               (TF's crop_and_resize with contraction off), so the pixels come out
               bit-equal; the proprio / actions are numpy's float64 math, done in
               double here. NET stacks sum thousands of products in another order;
               the limits are ~5x what the LIBERO-Spatial sample measures (M3 Pro,
               KosmicKrisp). Block 11 of the head amplifies rounding ~5x in both
               precisions, so it has its own limit; the other head limits stay tight
               enough that a missing tanh gate is red from head block 1 on. Every
               --perturb fault goes red at the stage that holds it (report:
               sensitivity). Each row also prints max |diff| and the cosine.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_ADAPTER_VERIFY_H
#define EXPERIMENTAL_VLA_ADAPTER_VERIFY_H

#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::vla_adapter {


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


// The NET limits (rel L2), FP32 and FP16, per stage.
struct Limit
{
    double fp32, fp16;
};
struct Limits
{
    Limit block = { 3e-6, 2.5e-3 };   // one head block, random weights
    Limit vision = { 5e-5, 2e-2 };    // DINOv2 / SigLIP features
    Limit projector = { 3e-5, 1.5e-2 };
    Limit hidden = { 3e-5, 1.5e-2 };    // LLM inputs and hidden states
    Limit proprio = { 5e-7, 1.5e-3 };   // proprio token
    Limit head = { 1e-5, 2.5e-3 };      // head x0 and blocks 0, 1, 22
    Limit headMid = { 2e-5, 2e-2 };     // head block 11
    // max |diff| of the normalized chunk. Was 1e-5 / 3.5e-3, fitted to the one sample; a
    // held-out input (h1) measured 1.4e-5 / 1.05e-2 with every stage before it in limits.
    double actions32 = 5e-5, actions16 = 2e-2;
};
inline constexpr Limits kLimits{};


class Verifier
{
    vai::Checkpoint ckpt_;
    bool fp16_;
    bool passed_ = true;

public:
    std::vector<float> proprioRaw;   // [8]

    Verifier(const std::string& dir, bool fp16)
    : ckpt_(dir)
    , fp16_(fp16)
    , proprioRaw(load("proprio_raw"))
    {
    }

    bool fp16() const { return fp16_; }

    static std::vector<float> loadFrom(const vai::Checkpoint& ckpt, const std::string& key)
    {
        const vai::Tensor tensor(ckpt[key], vai::Dtype::Fp32);   // on the host only
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }
    std::vector<float> load(const std::string& key) const { return loadFrom(ckpt_, key); }

    // EXACT ------------------------------------------------------------------------
    void checkIds(const char* name, const char* key, const std::vector<uint32_t>& ids)
    {
        const std::vector<float> expected = load(key);
        size_t firstDiff = 0;
        while (firstDiff < ids.size() && firstDiff < expected.size() && float(ids[firstDiff]) == expected[firstDiff])
            ++firstDiff;
        const bool ok = ids.size() == expected.size() && firstDiff == ids.size();
        verdict(ok, name);
        printf("%zu ids, reference %zu", ids.size(), expected.size());
        if (!ok)
            printf(" (first difference at %zu)", firstDiff);
        printf("\n");
    }

    // [P, NUM_PATCHES, the head's first action row, N]
    void checkLayout(uint32_t P, uint32_t patches, uint32_t firstActionRow, uint32_t N)
    {
        const std::vector<float> ref = load("layout");
        const bool ok =
            ref.size() == 4 && ref[0] == float(P) && ref[1] == float(patches) && ref[2] == float(firstActionRow) &&
            ref[3] == float(N);
        verdict(ok, "head row layout");
        printf(
            "P %u, patches %u, action rows from %u, N %u (reference %.0f, %.0f, %.0f, %.0f)\n",
            P,
            patches,
            firstActionRow,
            N,
            ref[0],
            ref[1],
            ref[2],
            ref[3]);
    }

    // HOST -------------------------------------------------------------------------
    void checkPixels(const std::vector<float>& actual)
    {
        reportMax("pixels (6 ch x 2 views)", actual, load("pixels"), 1e-5);
    }
    void checkProprio(const std::vector<float>& actual)
    {
        reportMax("normalized proprio", actual, load("proprio"), 1e-6);
    }

    // The robot's actions from our own normalized chunk, against the reference's from its.
    void checkPost(const char* name, const std::vector<float>& actual, const std::vector<float>& refFromOurs)
    {
        reportMax(name, actual, refFromOurs, 1e-6);
    }

    // NET --------------------------------------------------------------------------
    void check(const char* name, const std::string& key, const std::vector<float>& actual, const Limit& limit)
    {
        report(name, actual, load(key), fp16_ ? limit.fp16 : limit.fp32);
    }

    // Rows [first, first + count) of a reference tensor [*, dim].
    void checkRows(
        const char* name, const std::string& key, const std::vector<float>& actual, size_t first, size_t dim,
        const Limit& limit)
    {
        const std::vector<float> ref = load(key);
        const size_t count = actual.size() / dim;
        if ((first + count) * dim > ref.size())
        {
            verdict(false, name);
            printf("reference too short\n");
            return;
        }
        report(
            name,
            actual,
            { ref.begin() + first * dim, ref.begin() + (first + count) * dim },
            fp16_ ? limit.fp16 : limit.fp32);
    }

    // One head block (k of head_blocks [24, 8, 896]).
    void checkHeadBlock(uint32_t k, const std::vector<float>& actual)
    {
        const std::string name = "head block " + std::to_string(k);
        checkRows(name.c_str(), "head_blocks", actual, size_t(k) * 8, 896, k == 11 ? kLimits.headMid : kLimits.head);
    }

    // ACT --------------------------------------------------------------------------
    void checkActions(const std::vector<float>& normalized)
    {
        reportMax("normalized chunk", normalized, load("actions_norm"), fp16_ ? kLimits.actions16 : kLimits.actions32);
    }

    // The random-weight head block (block/block_test.safetensors): ours against the
    // official block, and how far a standard RoPE would sit from it.
    void checkBlockTest(const std::vector<float>& actual, const vai::Checkpoint& block)
    {
        const double limit = fp16_ ? kLimits.block.fp16 : kLimits.block.fp32;
        report("head block, random weights", actual, loadFrom(block, "out"), limit);
        const Stats s = compare(loadFrom(block, "out_std_rope"), loadFrom(block, "out"));
        printf("         (a standard half-split RoPE would sit at rel L2 %.2e)\n", s.relL2);
    }

    void checkFinite(const char* name, const std::vector<float>& v)
    {
        const bool ok = allFinite(v);
        verdict(ok, name);
        printf("%s\n", ok ? "all finite" : "NOT FINITE");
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
        printf("  [%s] %-28s ", ok ? " ok " : "FAIL", name);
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
        printf("rel L2 %.2e (limit %.1e)  max |diff| %.3e  cos %.7f", s.relL2, limit, s.maxDiff, s.cosine);
        if (actual.size() != expected.size())
            printf("  SIZE %zu vs %zu", actual.size(), expected.size());
        printf("\n");
    }

    void reportMax(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double limit)
    {
        const Stats s = compare(actual, expected);
        verdict(s.maxDiff <= limit, name);
        printf("max |diff| %.3e (limit %.1e)  rel L2 %.2e  cos %.7f", s.maxDiff, limit, s.relL2, s.cosine);
        if (actual.size() != expected.size())
            printf("  SIZE %zu vs %zu", actual.size(), expected.size());
        printf("\n");
    }
};


}   // namespace model::experimental::vla_adapter

#endif   // EXPERIMENTAL_VLA_ADAPTER_VERIFY_H
