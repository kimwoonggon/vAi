/*=============================================================================
  Written by   (contributor)
  Verification The comparison with 3D-Speaker's CAMPPlus in PyTorch FP32, which
               campplus-reference.py saves (reference.safetensors).

               What has to hold, per clip                     FP32      FP16
                 fbank (processing.h, CPU), relative L2       Limits::fbank
                 FCM output, relative L2                      Limits::stage
                 TDNN output, relative L2                       "
                 each dense block's transit output             "
                 frames before pooling, relative L2             "
                 statistics (mean, std), relative L2            "
                 embedding, relative L2                       Limits::embedding
                 embedding, 1 - cosine to the reference       Limits::cosineGap

               The limits are 2x the reference's own error, rounded up to a
               1-2-5 step, measured with campplus-reference.py --floor on the
               calibration goldens only (conformance.py; no case reads them):
               FP32 the network in FP32 against the same network in FP64, FP16
               the network in float16 against FP32. limitsFor() below lists the
               measured floors.

               Per clip, a limit is raised to 2x that clip's own reference error
               (own_error in the golden: FP64 for FP32, FP16 for FP16, rounded up
               to a 1-2-5 step) where that is larger. Two calibration clips do not
               bound the reference's own error everywhere: a 1 s cut has the
               FCM output 2.9x further from FP64 than cal-ko. A port must not fail
               for the reference's own error; the rule reads the reference alone,
               never the port (Silero VAD's verify.h has the same rule).

               1 - cosine is reported, not checked: the embedding's relative L2
               bounds it (1 - cosine <= relL2^2 / 2) and is the stricter measure.
=============================================================================*/

#ifndef EXPERIMENTAL_CAMPPLUS_VERIFY_H
#define EXPERIMENTAL_CAMPPLUS_VERIFY_H

#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>


namespace model::experimental::campplus {


struct Limits
{
    double fbank, stage, embedding;
};

// 2x the reference's own error, max over cal-ko and cal-zh, rounded up to a 1-2-5 step.
// campplus-reference.py --floor (the golden against the same network in FP64, or in FP16):
//                    fbank     stages (max)   embedding
//   FP64 vs golden   2.7e-6    4.9e-6         2.1e-6
//   FP16 vs golden   (FP32)    2.3e-3         2.8e-3
// The filterbank is computed on the CPU in double in both modes, so FP16 keeps FP32's limit.
inline Limits limitsFor(bool fp16)
{
    if (fp16)
        return { 1e-5, 5e-3, 1e-2 };
    return { 1e-5, 1e-5, 5e-6 };
}


// x rounded up to the next 1-2-5 step (1e-5, 2e-5, 5e-5, 1e-4, ...).
inline double roundUp125(double x)
{
    if (!(x > 0.0))
        return 0.0;
    const double decade = std::pow(10.0, std::floor(std::log10(x)));
    for (double step : { 1.0, 2.0, 5.0, 10.0 })
        if (x <= step * decade * (1.0 + 1e-9))
            return step * decade;
    return 10.0 * decade;
}


class Verifier
{
    vai::Checkpoint ckpt_;
    Limits limits_;
    std::vector<float> own_;   // the reference's own error on this clip, OWN_ERROR_KEYS order
    bool passed_ = true;

public:
    // the columns of own_error, the stages' names in the golden
    static constexpr const char* ownKeys[] = { "fbank",  "head",   "tdnn",   "block1",   "block2",
                                               "block3", "frames", "stats", "embedding" };

    Verifier(const std::string& dir, bool fp16)
    : ckpt_(dir)
    , limits_(limitsFor(fp16))
    {
        const std::vector<float> own = load("own_error");   // [2, 9]
        own_.assign(own.begin() + (fp16 ? 9 : 0), own.begin() + (fp16 ? 18 : 9));
    }

    // key's limit: the fixed one, or 2x the clip's own error where that is larger.
    double limit(const std::string& key) const
    {
        const double fixed = key == "fbank" ? limits_.fbank : key == "embedding" ? limits_.embedding : limits_.stage;
        for (size_t i = 0; i < own_.size(); ++i)
            if (key == ownKeys[i])
                return std::max(fixed, roundUp125(2.0 * own_[i]));
        return fixed;
    }

    std::vector<float> load(const char* key, std::vector<uint32_t>* shape = nullptr) const
    {
        const vai::Tensor tensor(ckpt_[key], vai::Dtype::Fp32);   // on the host only
        if (shape)
            *shape = tensor.shape();
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }

    static double relL2(const std::vector<float>& got, const std::vector<float>& ref)
    {
        if (got.size() != ref.size())
            return INFINITY;
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < got.size(); ++i)
        {
            const double d = double(got[i]) - ref[i];
            if (!std::isfinite(got[i]))
                return INFINITY;
            num += d * d;
            den += double(ref[i]) * ref[i];
        }
        return std::sqrt(num / std::max(den, 1e-30));
    }

    static double cosine(const std::vector<float>& a, const std::vector<float>& b)
    {
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        {
            ab += double(a[i]) * b[i];
            aa += double(a[i]) * a[i];
            bb += double(b[i]) * b[i];
        }
        return ab / std::sqrt(std::max(aa * bb, 1e-30));
    }

    // [rows, cols] -> [cols, rows]
    static std::vector<float> transpose(const std::vector<float>& v, size_t rows, size_t cols)
    {
        std::vector<float> out(v.size());
        for (size_t r = 0; r < rows; ++r)
            for (size_t c = 0; c < cols; ++c)
                out[c * rows + r] = v[r * cols + c];
        return out;
    }

    void checkRel(const char* what, const std::vector<float>& got, const std::vector<float>& ref, double limit)
    {
        const double e = relL2(got, ref);
        const bool ok = e <= limit;
        passed_ &= ok;
        std::printf("  [%s] %-22s relative L2 %.2e (limit %.0e)%s\n", ok ? " ok " : "FAIL", what, e, limit,
                    got.size() == ref.size() ? "" : "  (size differs)");
    }

    void reportCosine(const std::vector<float>& got, const std::vector<float>& ref)
    {
        std::printf("         %-22s 1 - cosine %.2e (reported only)\n", "embedding", 1.0 - cosine(got, ref));
    }

    bool passed() const { return passed_; }
};


}   // namespace model::experimental::campplus

#endif   // EXPERIMENTAL_CAMPPLUS_VERIFY_H
