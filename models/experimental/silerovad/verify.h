/*=============================================================================
  Written by   (contributor)
  Verification The comparison with onnxruntime running the official
               silero_vad.onnx in FP32, which silero-reference.py saves.

               What has to hold, every frame of the clip    FP32      FP16
                 audio (WAV decode), max |diff|             0         0
                 STFT magnitude, relative L2                5e-7      1e-3
                 encoder output, relative L2                5e-6      2e-2
                 LSTM state h, c, relative L2               1e-5      2e-2
                 speech probability, max |diff|             5e-6      2e-2
                 segments (start, end, reason, voiced)      equal     reported only

               The limits are set without looking at vAi, from the reference's
               own error, 2x and rounded up to a 1-2-5 step, measured with
               silero-reference.py --floor on the calibration clips cal-en and
               cal-ko only (conformance.py; no conformance case reads them).
               FP32: onnxruntime against the same network in numpy FP64. That
               floor, max over the two: magnitude 2.4e-7, encoder 2.0e-6, state
               2.7e-6, probability 2.3e-6.
               FP16: the network with float16 weights and every op's output
               rounded to float16 (sums in FP32) against onnxruntime FP32: 3.4e-4,
               8.0e-3, 6.3e-3, 7.4e-3. That FP16 twin itself moves a segment of
               cal-ko (a frame 4.6e-4 from a threshold), so FP16 cannot be asked
               for equal segments. The audio's limit is a priori: both sides read
               the same PCM16 samples and divide by 32768.

               Per clip, an FP32 limit is raised to 2x that clip's own reference
               error (own_error: onnxruntime against numpy FP64 on the clip, rounded
               up to a 1-2-5 step) where that is larger. Two calibration clips do
               not bound onnxruntime's own error everywhere: on heldout-ko its
               probability is 8.0e-6 from FP64, on heldout-silence (relative
               metrics over near-zero activations) its encoder 1.1e-5 and state
               1.4e-5. A port must not fail for the reference's own error. This rule
               came after the CPU fallback tripped on those two clips; it reads the
               reference alone, never the port. vAi FP32 passes the fixed limits on
               every clip.
=============================================================================*/

#ifndef EXPERIMENTAL_SILEROVAD_VERIFY_H
#define EXPERIMENTAL_SILEROVAD_VERIFY_H

#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>


namespace model::experimental::silerovad {


class Verifier
{
    vai::Checkpoint ckpt_;
    bool fp16_;
    bool passed_ = true;
    std::vector<float> own_;   // the reference's own error on this clip: magnitude, encoder, state, probability

public:
    std::vector<float> audio;

    Verifier(const std::string& dir, bool fp16)
    : ckpt_(dir)
    , fp16_(fp16)
    , own_(load("own_error"))
    , audio(load("audio"))
    {
    }

    std::vector<float> load(const char* key) const
    {
        const vai::Tensor tensor(ckpt_[key], vai::Dtype::Fp32);   // on the host only
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }

    void checkAudio(const std::vector<float>& actual)
    {
        report("audio (WAV decode)", "max |diff|", maxAbs(actual, audio), 0.0);
    }

    void checkStages(
        const std::vector<float>& magnitude, const std::vector<float>& encoder, const std::vector<float>& state)
    {
        report("STFT magnitude", "relative L2", relativeL2(magnitude, load("magnitude")), limit(0, 5e-7, 1e-3));
        report("encoder output", "relative L2", relativeL2(encoder, load("encoder")), limit(1, 5e-6, 2e-2));
        report("LSTM state h, c", "relative L2", relativeL2(state, load("state")), limit(2, 1e-5, 2e-2));
    }

    void checkProbabilities(const std::vector<float>& prob)
    {
        report("speech probability", "max |diff|", maxAbs(prob, load("prob")), limit(3, 5e-6, 2e-2));
    }

    // segments: rows of (start, end, reason, voiced); reason 0 silence, 1 max length, 2 end of input
    void checkSegments(const std::vector<std::array<double, 4>>& segments)
    {
        const size_t count = size_t(load("segment_count")[0]);
        const std::vector<float> want = load("segments");
        bool same = segments.size() == count;
        for (size_t i = 0; same && i < count; ++i)
            for (size_t j = 0; j < 4; ++j)
                same = same && segments[i][j] == double(want[i * 4 + j]);
        if (!fp16_)
            passed_ = passed_ && same;
        printf(
            "  [%s] %-22s %zu, reference %zu%s\n",
            same ? " ok " : (fp16_ ? "diff" : "FAIL"),
            "segments",
            segments.size(),
            count,
            same ? ", every boundary equal" : "");
        for (size_t i = 0; !same && i < std::max(count, segments.size()); ++i)
        {
            auto row = [](const double* s) {
                char buf[96];
                snprintf(buf, sizeof buf, "%8.3f - %8.3f s  reason %d", s[0] / 16000, s[1] / 16000, int(s[2]));
                return std::string(buf);
            };
            const double ref[4] = { want[i * 4], want[i * 4 + 1], want[i * 4 + 2], want[i * 4 + 3] };
            printf(
                "         ours %-35s reference %s\n",
                i < segments.size() ? row(segments[i].data()).c_str() : "-",
                i < count ? row(ref).c_str() : "-");
        }
    }

    bool finish()
    {
        printf("Verification %s\n", passed_ ? "PASSED" : "FAILED");
        return passed_;
    }

private:
    // The FP32 limit, or 2x the clip's own reference error rounded up to 1-2-5 when larger.
    double limit(size_t metric, double fp32, double fp16) const
    {
        if (fp16_)
            return fp16;
        const double own = 2.0 * own_[metric];
        double step = std::pow(10.0, std::floor(std::log10(own)));
        for (double m : { 1.0, 2.0, 5.0, 10.0 })
            if (m * step >= own * (1 - 1e-9))
            {
                step *= m;
                break;
            }
        return std::max(fp32, step);
    }

    // NaN anywhere, or a length mismatch, comes out as infinity, so it can not pass.
    static double maxAbs(const std::vector<float>& a, const std::vector<float>& b)
    {
        if (a.size() != b.size())
            return INFINITY;
        double worst = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            const double d = std::abs(double(a[i]) - b[i]);
            if (!std::isfinite(d))
                return INFINITY;
            worst = std::max(worst, d);
        }
        return worst;
    }

    static double relativeL2(const std::vector<float>& a, const std::vector<float>& b)
    {
        if (a.size() != b.size())
            return INFINITY;
        double error = 0.0, norm = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
        {
            const double d = double(a[i]) - b[i];
            error += d * d;
            norm += double(b[i]) * b[i];
        }
        const double r = std::sqrt(error / norm);
        return std::isfinite(r) ? r : INFINITY;
    }

    void report(const char* name, const char* metric, double value, double limit)
    {
        const bool ok = value <= limit;
        passed_ = passed_ && ok;
        printf("  [%s] %-22s %s %.2e (limit %.0e)\n", ok ? " ok " : "FAIL", name, metric, value, limit);
    }
};


}   // namespace model::experimental::silerovad

#endif   // EXPERIMENTAL_SILEROVAD_VERIFY_H
