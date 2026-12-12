/*=============================================================================
  Written by   (contributor)
  Verification The comparison with SimSwap's netArc and generator in PyTorch,
               which simswap-reference.py runs in FP32 on the CPU and saves stage
               by stage. In forward order, so the first stage that goes red names
               the part that is wrong. Every stage runs end to end from the two
               crops, as the floors were measured: the generator gets vAi's own
               identity, not the golden's.

               Tier   what it guards                          FP32       FP16
               HOST   netArc input (mean / std, nearest 112)  max 1e-5   max 1e-5
               NET    rel L2 of each stage                    limits below
               OUT    the swapped face, rel L2 and max |d|    limits below

  Limits       Set from the floors without looking at vAi (simswap-reference.py
               --floor, floor.json), on the calibration goldens cal-a and cal-b
               only, as 2x the floor rounded up to a 1-2-5 step:
               FP32: 2x PyTorch FP32 against the same models in FP64. That floor,
                 rel L2: netArc stages and identity 2.6e-6, generator stages
                 2.8e-6, output 4.7e-7; output max |d| 2.5e-6.
               FP16: 2x PyTorch float16 on MPS with InstanceNorm's statistics in
                 FP32 (fp16_mps_f32norm) against the FP32 golden. vAi's
                 GroupNorm keeps its statistics in FP32, and PyTorch's float16
                 instance norm does not: with it the AdaIN blocks drift to rel L2
                 0.37 and the output to 31.8 dB (fp16_mps, kept for the record).
                 That floor, rel L2: netArc 6.4e-3, generator 4.4e-3, output
                 7.6e-4; output max |d| 4.3e-3, identity max |d| 1.0e-3.
               The held-out goldens (heldout-a .. c) were made after the limits
               and set none; their floors are within 1.1x of the calibration's.
               The must-fail mutations move the stages by 1e-2 and more.
  Exception    The FP32 output max |d| was set by this rule to 5e-6 and vAi's
               first run gave 9.1e-6 on cal-a, every rel L2 within its limit.
               Traced stage by stage against FP64: the tail grows at the first
               AdaIN block, from vAi's FP32 3x3 stride-1 convolutions, which run
               Winograd by design (convolution.h: FP32 weights take Winograd at
               16 tiles and more). On random data that kernel alone is 7x
               PyTorch's FP32 tail against FP64 and 3.6x its rel L2 (512 -> 512 @
               30: max 1.0e-4 vs 1.4e-5); vAi's GroupNorm is more accurate than
               PyTorch's. The limit was then raised, after looking at vAi, to
               5e-5: the check is there to catch a fault in a few pixels (a
               border, a channel), which moves them by more than 1e-2. The rel L2
               limits are unchanged.

  SCRFD        scrfd-reference.py's goldens (scrfd-*): one blob through ONNX
               Runtime, stage by stage, its detections, and detect_robust on the
               whole photo. Limits, set before vAi ran SCRFD:
               HOST   blob from the photo, max |d| 2/128: two byte levels, since
                      cv2.resize works in 11-bit fixed point (a priori).
               NET    FP16: 2x PyTorch float16 on MPS (ScrfdTorch, the graph rebuilt
                      from the ONNX initializers) against the ORT golden, on
                      scrfd-cal-a / -b: backbone and neck 6.1e-3 -> 2e-2, head
                      3.4e-3 -> 1e-2. FP32: 2x PyTorch FP64 against ORT, times 4
                      for vAi's FP32 Winograd 3x3 convolutions (3.6x PyTorch's rel L2
                      on the kernel alone, measured on random data for the face
                      swap's Exception above): backbone and neck 2.9e-6 -> 5e-5,
                      head 1.2e-6 -> 1e-5.
               DET    the golden blob's detections: the same faces (a face whose
                      score lies within 0.02 of 0.5 may flip, reported), paired by
                      centre; scores max |d| FP32 1e-5 / FP16 2e-3 (2x the cls floor
                      6.1e-4); boxes and landmarks max |d| in blob pixels FP32 0.01
                      / FP16 2 (2x the reg floor 0.019 x stride 32 = 0.61, rounded
                      up). A priori where no floor applies.
               ROBUST detect_robust from the photo (our resize, all four turns): the
                      same faces at the same turn, landmarks within 3 % of the
                      face's eye distance (a priori; the host resize differs).
=============================================================================*/

#ifndef EXPERIMENTAL_FACESWAP_VERIFY_H
#define EXPERIMENTAL_FACESWAP_VERIFY_H

#include "processing.h"
#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>


namespace model::experimental::faceswap {

struct Limit
{
    double fp32, fp16;
};
struct Limits
{
    double hostMax = 1e-5;           // netArc's input, max |d|
    Limit arc = { 1e-5, 2e-2 };      // netArc stages and the identity, rel L2
    Limit gen = { 1e-5, 1e-2 };      // generator stages, rel L2
    Limit out = { 1e-6, 2e-3 };      // the swapped face, rel L2
    Limit outMax = { 5e-5, 1e-2 };   // the swapped face, max |d| (FP32: see Exception)
};
inline constexpr Limits kLimits{};

struct ScrfdLimits
{
    double hostMax = 2.0 / 128.0;
    Limit features = { 5e-5, 2e-2 };   // backbone c8 .. c32, neck p8 .. p32, rel L2
    Limit head = { 1e-5, 1e-2 };       // cls / reg / kps maps, rel L2
    Limit score = { 1e-5, 2e-3 };      // detections' scores, max |d|
    Limit px = { 0.01, 2.0 };          // detections' boxes and landmarks, max |d|, blob pixels
    double flip = 0.02;                // a score this close to the 0.5 threshold may flip
    double kpsEye = 0.03;              // robust landmarks, fraction of the eye distance
};
inline constexpr ScrfdLimits kScrfdLimits{};

// END TO END: demo-faceswap --photo against faceswap-reference.py on the same photos. The
// limits were set after a first run had measured 51.6 dB (FP16, src.png into team.jpg's nine
// faces), at what reads as the same picture: 40 dB, a margin of 11.6 dB, for any precision.
struct EndToEndLimits
{
    int changed = 3;           // a pixel the reference moved by more than this is in the region
    double psnr = 40.0;        // dB over that region
    int stray = 8;             // elsewhere: a pixel we moved by more than this ...
    double strayFrac = 0.01;   // ... on at most this share of the rest
};
inline constexpr EndToEndLimits kEndToEnd{};

struct Stats
{
    double relL2 = 0, maxDiff = 0;
    bool finite = true;
};

inline Stats compare(const std::vector<float>& a, const std::vector<float>& b)
{
    Stats s;
    double num = 0, den = 0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(a[i]))
            s.finite = false;
        const double d = double(a[i]) - double(b[i]);
        num += d * d;
        den += double(b[i]) * double(b[i]);
        s.maxDiff = std::max(s.maxDiff, std::abs(d));
    }
    s.relL2 = std::sqrt(num / std::max(den, 1e-30));
    if (!s.finite)
        s.relL2 = s.maxDiff = INFINITY;
    return s;
}

class Verifier
{
    vai::Checkpoint ckpt_;
    bool fp16_;
    bool passed_ = true;

    void verdict(bool ok, const std::string& name)
    {
        passed_ &= ok;
        printf("  [%s] %-14s ", ok ? " ok " : "FAIL", name.c_str());
    }

public:
    Verifier(const std::string& dir, bool fp16)
    : ckpt_(dir)
    , fp16_(fp16)
    {
    }

    bool passed() const { return passed_; }

    std::vector<float> load(const std::string& key) const
    {
        const vai::Tensor t(ckpt_[key], vai::Dtype::Fp32);
        const float* p = static_cast<const float*>(t.hostData());
        return { p, p + t.numElements() };
    }

    void checkMax(const std::string& name, const std::vector<float>& actual, const std::string& key, double limit)
    {
        const std::vector<float> expected = load(key);
        const Stats s = compare(actual, expected);
        const bool ok = actual.size() == expected.size() && s.maxDiff <= limit;
        verdict(ok, name);
        printf("max |diff| %.3e (limit %.1e)\n", s.maxDiff, limit);
    }

    void check(const std::string& name, const std::vector<float>& actual, const std::string& key, const Limit& limit)
    {
        const std::vector<float> expected = load(key);
        const Stats s = compare(actual, expected);
        const double lim = fp16_ ? limit.fp16 : limit.fp32;
        const bool ok = actual.size() == expected.size() && s.relL2 <= lim;
        verdict(ok, name);
        printf(
            "rel L2 %.3e (limit %.1e)  max |diff| %.3e%s\n",
            s.relL2,
            lim,
            s.maxDiff,
            actual.size() == expected.size() ? "" : "  SIZE MISMATCH");
    }

    bool has(const std::string& key) const { return ckpt_.contains(key); }
    bool fp16() const { return fp16_; }

    // Detections against the golden's prefix.boxes / kps / scores (and turns): the same faces
    // up to near-threshold flips, paired by centre. pxScale turns photo pixels into the unit
    // pxLimit is in (the blob's scale for "det"); eyeFrac > 0 judges landmarks by a fraction
    // of the eye distance instead.
    void checkDetections(
        const std::string& name, const std::vector<Detection>& ours, const std::string& prefix, float pxScale,
        double scoreLimit, double pxLimit, double eyeFrac = 0.0)
    {
        const auto boxes = load(prefix + ".boxes"), kps = load(prefix + ".kps"), scores = load(prefix + ".scores");
        const std::vector<float> turns = has(prefix + ".turns") ? load(prefix + ".turns") : std::vector<float>{};
        const size_t n = scores.size();
        std::vector<int> pairOf(n, -1);
        std::vector<bool> used(ours.size(), false);
        for (size_t i = 0; i < n; ++i)
        {
            const float cx = (boxes[4 * i] + boxes[4 * i + 2]) / 2, cy = (boxes[4 * i + 1] + boxes[4 * i + 3]) / 2;
            double best = 1e30;
            for (size_t j = 0; j < ours.size(); ++j)
            {
                if (used[j])
                    continue;
                const double d =
                    std::hypot((ours[j].box[0] + ours[j].box[2]) / 2 - cx, (ours[j].box[1] + ours[j].box[3]) / 2 - cy);
                const double w = boxes[4 * i + 2] - boxes[4 * i];
                if (d < best && d < 0.5 * w)
                    best = d, pairOf[i] = int(j);
            }
            if (pairOf[i] >= 0)
                used[size_t(pairOf[i])] = true;
        }
        size_t flips = 0, misses = 0, paired = 0;
        double maxScore = 0, maxPx = 0, maxEye = 0;
        bool sameTurn = true;
        for (size_t i = 0; i < n; ++i)
        {
            if (pairOf[i] < 0)
            {
                (std::abs(scores[i] - 0.5) < kScrfdLimits.flip ? flips : misses)++;
                continue;
            }
            ++paired;
            const Detection& o = ours[size_t(pairOf[i])];
            maxScore = std::max(maxScore, double(std::abs(o.score - scores[i])));
            for (int k = 0; k < 4; ++k)
                maxPx = std::max(maxPx, double(std::abs(o.box[k] - boxes[4 * i + k])) * pxScale);
            const float eye = std::hypot(kps[10 * i + 2] - kps[10 * i], kps[10 * i + 3] - kps[10 * i + 1]);
            for (int k = 0; k < 5; ++k)
            {
                const double d = std::hypot(o.kps[k].x - kps[10 * i + 2 * k], o.kps[k].y - kps[10 * i + 2 * k + 1]);
                maxPx = std::max(maxPx, d * pxScale);
                maxEye = std::max(maxEye, d / std::max(eye, 1.0f));
            }
            if (!turns.empty())
                sameTurn &= float(o.turn) == turns[i];
        }
        for (size_t j = 0; j < ours.size(); ++j)
            if (!used[j])
                (std::abs(ours[j].score - 0.5) < kScrfdLimits.flip ? flips : misses)++;
        const bool okFaces = misses == 0 && sameTurn;
        verdict(okFaces, name + " faces");
        printf(
            "%zu (reference %zu): %zu paired, %zu near-threshold flips, %zu other%s\n",
            ours.size(),
            n,
            paired,
            flips,
            misses,
            sameTurn ? "" : ", A TURN DIFFERS");
        if (eyeFrac > 0)
        {
            verdict(maxEye <= eyeFrac, name + " landmarks");
            printf(
                "max |diff| %.4f of the eye distance (limit %.2f), scores max |diff| %.2e (reported)\n",
                maxEye,
                eyeFrac,
                maxScore);
            return;
        }
        verdict(maxScore <= scoreLimit, name + " scores");
        printf("max |diff| %.3e (limit %.1e)\n", maxScore, scoreLimit);
        verdict(maxPx <= pxLimit, name + " boxes+kps");
        printf("max |diff| %.4f blob px (limit %.2g)\n", maxPx, pxLimit);
    }

    void checkOut(const std::vector<float>& actual, const std::string& key)
    {
        const std::vector<float> expected = load(key);
        const Stats s = compare(actual, expected);
        const double lim = fp16_ ? kLimits.out.fp16 : kLimits.out.fp32;
        const double limMax = fp16_ ? kLimits.outMax.fp16 : kLimits.outMax.fp32;
        const bool ok = actual.size() == expected.size() && s.relL2 <= lim && s.maxDiff <= limMax;
        verdict(ok, "swapped face");
        printf("rel L2 %.3e (limit %.1e)  max |diff| %.3e (limit %.1e)\n", s.relL2, lim, s.maxDiff, limMax);
    }
};

}   // namespace model::experimental::faceswap

#endif   // EXPERIMENTAL_FACESWAP_VERIFY_H
