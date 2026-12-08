/*=============================================================================
  Written by   (contributor)
  Verification The comparison with Hugging Face's outputs, which
               huggingface-reference.py saves.

               What has to hold                     FP32        FP16
                 mel, max |diff|                    1e-4        1e-4
                 prompt ids                         equal       equal
                 encoder states, relative L2        1e-5 *      1e-2
                 audio features, relative L2        1e-5 *      5e-3
                 logits of every step, relative L2  5e-5 *      2e-2
                 generated ids                      equal       equal
               * or 2x the golden's own FP32 noise, where that is more (below)

               Logits are compared up to the first generated id that differs:
               past it the two sides have read different text. Bit equality is not
               asked for, as the two sum in different orders.

               The limits are set without looking at vAi, from HF's own error, 2x
               and rounded up to a 1-2-5 step, measured with
               huggingface-reference.py --floor (teacher-forced on the golden's
               ids) on the calibration goldens cal-en, cal-ko and cal-zh only
               (conformance.py; no conformance case shares them).
               FP32: the FP32 golden against the whole pipeline in FP64, log-mel
               included. That floor, max over the three: encoder states 4.2e-6,
               audio features 2.9e-6, logits 2.3e-5.
               FP16 (weights cast at load time, FP16 activations): PyTorch's model
               in float16 on MPS against the FP32 golden. That floor: encoder
               states 3.0e-3, audio features 2.2e-3, logits 9.2e-3.
               The mel is FP32 on the CPU in either precision: its floor is the
               FP32 extractor against its own steps in float64, 2.7e-5.

               FP32's own noise depends on the clip: on JFK's recording it is 1.2e-5
               for the encoder states, 3x the calibration clips'. So an FP32 limit is
               2x the larger of the two floors, the calibration clips' and the
               golden's own (its floor64, made by huggingface-reference.py with the
               golden, from PyTorch alone), rounded up the same way.
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN3ASR_VERIFY_H
#define EXPERIMENTAL_QWEN3ASR_VERIFY_H

#include "net.h"
#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::qwen3asr {


struct Limits
{
    double mel, encoderStates, audioFeatures, logits;
};

// The smallest 1, 2 or 5 times a power of ten that is >= x
inline double roundUp125(double x)
{
    if (!(x > 0.0))
        return x;
    const double decade = std::pow(10.0, std::floor(std::log10(x)));
    for (double step : { 1.0, 2.0, 5.0, 10.0 })
        if (step * decade >= x * (1.0 - 1e-12))
            return step * decade;
    return 10.0 * decade;
}

inline constexpr Limits kLimitsFp32 = { .mel = 1e-4, .encoderStates = 1e-5, .audioFeatures = 1e-5, .logits = 5e-5 };
inline constexpr Limits kLimitsFp16 = { .mel = 1e-4, .encoderStates = 1e-2, .audioFeatures = 5e-3, .logits = 2e-2 };


class Verifier
{
    vai::Checkpoint ckpt_;
    bool fp16_;
    Limits limits_;
    bool passed_ = true;

    std::vector<float> logits_;
    size_t step_ = 0;   // logits compared so far
    double worstLogits_ = 0.0;

public:
    std::vector<uint32_t> promptIds;
    std::vector<uint32_t> tokens;

    Verifier(const std::string& dir, bool fp16)
    : ckpt_(dir)
    , fp16_(fp16)
    , limits_(fp16 ? kLimitsFp16 : kLimitsFp32)
    , logits_(load("logits"))
    , promptIds(loadIds("prompt_ids"))
    , tokens(loadIds("tokens"))
    {
        if (tokens.empty())
            throw std::runtime_error("the reference in " + dir + " has no generated tokens");

        // FP32: 2x this golden's own noise where it is above the calibration clips'
        if (!fp16_ && ckpt_.contains("floor64"))
        {
            const std::vector<float> own = load("floor64");
            if (own.size() != 3)
                throw std::runtime_error("the reference in " + dir + " has a floor64 of the wrong size");
            limits_.encoderStates = std::max(limits_.encoderStates, roundUp125(2.0 * own[0]));
            limits_.audioFeatures = std::max(limits_.audioFeatures, roundUp125(2.0 * own[1]));
            limits_.logits = std::max(limits_.logits, roundUp125(2.0 * own[2]));
        }
    }

    void checkMel(const std::vector<float>& actual)
    {
        const std::vector<float> expected = load("mel");
        double worst = actual.size() == expected.size() ? 0.0 : INFINITY;
        for (size_t i = 0; i < expected.size() && std::isfinite(worst); ++i)
        {
            const double d = std::abs(double(actual[i]) - expected[i]);
            worst = std::isfinite(d) ? std::max(worst, d) : INFINITY;
        }
        report("mel", "max |diff|", worst, limits_.mel);
    }

    void checkPrompt(const std::vector<int>& ids) { reportEqual("prompt ids", ids, promptIds, true); }

    void checkEncoderStates(const std::vector<float>& actual)
    {
        compare("encoder states", "encoder_states", actual, limits_.encoderStates);
    }

    void checkAudioFeatures(const std::vector<float>& actual)
    {
        compare("audio features", "audio_features", actual, limits_.audioFeatures);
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
        report(name.c_str(), "worst relative L2", step_ ? worstLogits_ : INFINITY, limits_.logits);
        reportEqual("generated ids", generated, tokens, true);
        printf("Verification %s\n", passed_ ? "PASSED" : "FAILED");
        return passed_;
    }

    // Streamed against offline, both vAi's: the same windows from the same input, so the
    // same values (max |diff| 0 required).
    void checkSame(const char* name, const std::vector<float>& actual, const std::vector<float>& expected)
    {
        double worst = actual.size() == expected.size() ? 0.0 : INFINITY;
        for (size_t i = 0; i < expected.size() && std::isfinite(worst); ++i)
            worst = std::max(worst, double(std::abs(actual[i] - expected[i])));
        report(name, "max |diff|", worst, 0.0);
    }

    void checkSameIds(const char* name, const std::vector<int>& actual, const std::vector<int>& expected)
    {
        reportEqual(name, actual, std::vector<uint32_t>(expected.begin(), expected.end()), true);
    }

    // finish() for a StreamingSession's result, which has no per-step logits
    bool finishStreamed(const std::vector<int>& generated)
    {
        printf("  [skip] %-18s a session picks greedy ids on the GPU; logits are --verify's\n", "logits");
        reportEqual("generated ids", generated, tokens, true);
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

    void compare(const char* name, const char* key, const std::vector<float>& actual, double limit)
    {
        const std::vector<float> expected = load(key);
        const double error =
            actual.size() == expected.size() ? relativeL2(actual.data(), expected.data(), expected.size()) : INFINITY;
        report(name, "relative L2", error, limit);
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


}   // namespace model::experimental::qwen3asr

#endif   // EXPERIMENTAL_QWEN3ASR_VERIFY_H
