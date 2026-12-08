/*=============================================================================
  Written by   (contributor)
  Verification The comparison with Hugging Face transformers' Sam3Model, which
               sam3-reference.py runs in FP32 on the CPU (eager attention) and
               saves stage by stage. In forward order, so the first stage that
               goes red names the part that is wrong.

               Tier   what it guards                          FP32       FP16
               EXACT  prompt ids, kept-instance count         equal      equal
               HOST   pixels (antialiased resize, norm)       max 1e-5   max 1e-5
                      FPN sine encoding                       max 1e-5   max 1e-5
               NET    rel L2 of a tensor out of a GPU stack   limits below
               OUT    pred_logits / presence / boxes max |d|,
                      pred_masks / semantic rel L2
               POST   scores max |d|, boxes max px, mask IoU per instance

               Bit-identical to PyTorch is not reachable: the GPU sums in another
               order (tiled GEMMs, flash attention's online softmax) and its sin /
               cos / exp are not libm's. FP32 limits are therefore rel L2 ~1e-5 ..
               1e-4 per stage; FP16 limits reflect FP16 storage through 32 ViT
               blocks. An instance whose reference score lies within 0.02 of the
               threshold may flip; it is reported, not failed. Duplicate queries
               (two queries the reference puts on one object, boxes within the box
               limit) may trade places: which of them the decoder keeps is a near
               tie that rounding can break either way, so outputs are compared
               through the best one-to-one matching within each such group.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3_VERIFY_H
#define EXPERIMENTAL_SAM3_VERIFY_H

#include "processing.h"
#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::sam3 {

inline bool allFinite(const std::vector<float>& v)
{
    return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

// [n * W * W, D] in window order -> [G * G, D] raster (window_unpartition).
inline std::vector<float> unwindow(const std::vector<float>& t, uint32_t G, uint32_t W, uint32_t D)
{
    std::vector<float> out(t.size());
    const uint32_t tiles = G / W;
    for (uint32_t r = 0; r < G; ++r)
        for (uint32_t c = 0; c < G; ++c)
        {
            const size_t src = (size_t((r / W) * tiles + c / W) * W * W + (r % W) * W + c % W) * D;
            std::copy_n(t.begin() + src, D, out.begin() + (size_t(r) * G + c) * D);
        }
    return out;
}

// [R, C] -> [C, R]
inline std::vector<float> transpose(const std::vector<float>& t, size_t R, size_t C)
{
    std::vector<float> out(t.size());
    for (size_t r = 0; r < R; ++r)
        for (size_t c = 0; c < C; ++c)
            out[c * R + r] = t[r * C + c];
    return out;
}


// The NET / OUT limits, FP32 and FP16.
//
// FP32 is set from FP32's own noise floor, without looking at vAi: 2x HF's FP32 run against
// the same model in FP64 (sam3-reference.py --dtype float64; fp16-floor.py --test fp32 --ref
// fp64), rounded up to a 1-2-5 step, on the four calibration cases named below. That floor: rel L2
// ViT 2.7e-5, FPN 2.0e-5, CLIP 3.1e-6, encoder 1.9e-5, decoder 1.6e-4, pred_masks 9.4e-5;
// max |diff| logits 2.2e-3, boxes 6.3e-4. The floor is case-dependent past the encoder: the
// decoder amplifies rounding on scenes of many alike instances (heldout-d's golden is 1.8e-3
// off FP64 at the last decoder layer), so where a golden carries its own FP64 run (fp64/,
// --with-fp64) a stage's FP32 limit is also at least 2x that golden's measured noise
// (Verifier::noise). The all-query max |diff| of logits and boxes is a tail statistic, set by
// one low-score query the decoder amplified (heldout-c: query 186, score 0.07, grows from
// 4e-4 at layer 3 to 2.6e-3 at layer 5), so its FP32 limit is 2x the largest golden-vs-FP64
// tail of any FP64 run (heldout-d: logits 8.4e-3, boxes 9.2e-3). The post-processed FP32 limits (scores, pixels, IoU) were set a priori
// and sit far above the floor (scores 4.5e-6, boxes 1.2e-4 px, IoU 1.0). The must-fail
// mutations move the stages by 1e-2 .. 1e-1.
//
// FP16 (weights cast at load time, FP16 activations) is set without looking at vAi: the
// limits are 2x PyTorch's own FP16 error (Sam3Model in float16 on MPS against the FP32
// golden, fp16-floor.py), rounded up to a 1-2-5 step, measured on four calibration cases
// that no conformance case shares (the two wrist-camera images, two prompts on a seeded
// small-object scene). That floor, max over the cases: rel L2 ViT 2.3e-2, FPN 1.7e-2,
// CLIP 2.2e-3, encoder 1.6e-2, decoder 6.9e-2, pred_masks 4.3e-2; all-query max |diff|
// logits 0.51, normalized boxes 0.17; post-processed scores 1.8e-3, boxes 0.49 px, mask
// IoU >= 0.994 (25 and 12 small instances). The all-query logits and boxes are moved by
// queries far under any threshold, so what FP16 is judged on first is the post-processed
// kept count, scores, pixel boxes and mask IoU, which users see.
//
// Exemplar boxes (the geometry encoder) are set the same way, on three calibration cases that no
// conformance case shares (sam3-reference.py --exemplar, fp32 / fp16 on MPS / fp64 each):
// cam_right_wrist.jpg, no text, a positive box on the blue bar; the seeded small-object scene
// (seed 5), "red circles" + a positive and a negative disc; cam_left_wrist.jpg, "black object" +
// a negative box on the gripper. Floor (roi_align samples, geometry encoder output, the joined
// prompt): FP16 rel L2 1.5e-2, FP32 against FP64 6.4e-6. Every other stage keeps its limit from
// the text cases. On those exemplar cases PyTorch's own FP16 sits above some of them (all-query
// pred_masks 0.10, logits 1.5, boxes 0.38; scores 2.6e-3, 0.69 px): the port is held to the
// text cases' tighter limits there, and passes them on every exemplar conformance case.
struct Limit
{
    double fp32, fp16;
};
struct Limits
{
    Limit vit = { 1e-4, 5e-2 };       // ViT ln_pre .. blocks .. output
    Limit fpn = { 5e-5, 5e-2 };
    Limit text = { 1e-5, 5e-3 };      // CLIP hidden, text features
    Limit encoder = { 5e-5, 5e-2 };   // DETR encoder, mask decoder, pixel / instance embeds
    Limit geometry = { 2e-5, 5e-2 };  // exemplar boxes: roi_align, geometry encoder, joined prompt
    Limit decoder = { 5e-4, 2e-1 };   // decoder hidden states, query pos
    Limit masks = { 2e-4, 1e-1 };     // pred_masks, semantic_seg (rel L2)
    Limit logits = { 2e-2, 2.0 };     // pred_logits, presence (max |diff|, all queries)
    Limit boxes = { 2e-2, 0.5 };      // pred_boxes normalized (max |diff|, all queries)
    Limit scores = { 5e-4, 5e-3 };    // post-processed scores (max |diff|)
    double boxPx32 = 0.5, boxPx16 = 1.0;   // post-processed boxes, pixels
    double iou32 = 0.995, iou16 = 0.98;    // post-processed masks, per instance
};
inline constexpr Limits kLimits{};


// The click head's limits (sam3-tracker-reference.py goldens), FP32 and FP16, set as the
// detector's are and without looking at vAi, on the two calibration goldens click-sample and
// click-cal-b only (click-floor.py; the held-out click goldens set none):
// FP32: 2x HF FP32 against HF FP64, rounded up to a 1-2-5 step. That floor: rel L2 neck
// 1.5e-5, mask prompt 2.5e-6, two-way 1.0e-5, upscaled / hypernetworks 7.4e-6, masks 1.0e-5;
// max |diff| IoU 8.3e-6, object score 5.0e-5; mask IoU 1.0 (the post-processed IoU limit is
// a priori, as the detector's). Each golden's own fp64/ noise widens a stage as for the detector.
// FP16: 2x PyTorch's own FP16 error (Sam3TrackerModel in float16 on MPS against the FP32
// golden), rounded up to a 1-2-5 step. That floor: rel L2 neck 1.3e-2, mask prompt 2.9e-3,
// two-way 9.7e-3, upscaled / hypernetworks 6.6e-3, masks 4.4e-3; max |diff| IoU 1.2e-2,
// object score 2.1e-2; post-processed mask IoU >= 0.988 (error 0.012, x 2 -> 0.05).
// Post-processed: the shown mask (highest predicted IoU) is gated, every mask reported.
// Token choice: the single-mask answer is token 0 unless its stability is under 0.98; a
// reference stability within 0.005 of 0.98 may pick the other way (a priori, reported).
struct ClickLimits
{
    double hostMax = 2e-5;               // image-wide PE, sparse prompt embeddings (host, max |d|)
    Limit neck = { 5e-5, 5e-2 };         // tracker neck: conv_s0, conv_s1, the 72 level
    Limit dense = { 5e-6, 1e-2 };        // the mask prompt's embedding (refinement)
    Limit twoWay = { 5e-5, 2e-2 };       // transformer queries / keys
    Limit head = { 2e-5, 2e-2 };         // upscaled embedding, hypernetwork outputs
    Limit masks = { 5e-5, 1e-2 };        // the 4 tokens' mask logits (rel L2)
    Limit iou = { 2e-5, 5e-2 };          // predicted IoU (max |d|)
    Limit obj = { 1e-4, 5e-2 };          // object-score logit (max |d|)
    double maskIou32 = 0.995, maskIou16 = 0.95;   // post-processed masks, per mask
    double stabilityMargin = 0.005;
};
inline constexpr ClickLimits kClickLimits{};


class Verifier
{
    vai::Checkpoint ckpt_;
    std::optional<vai::Checkpoint> fp64_;   // dir/fp64: the same case in float64, if dumped
    bool fp16_;
    bool passed_ = true;
    std::vector<size_t> match_;   // our query -> the reference query it is compared with (matchDuplicates)

    std::vector<float> load64(const std::string& key) const
    {
        const vai::Tensor tensor((*fp64_)[key], vai::Dtype::Fp32);
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }

    // The FP32 limit on this case: the static limit, or twice the golden's own FP32 rounding
    // noise (HF FP32 against HF FP64, same measure) where that is larger. The decoder amplifies
    // rounding on scenes of many alike instances: heldout-d's golden sits 1.8e-3 (decoder) and
    // 9e-3 (boxes) off FP64, 10x the calibration cases. 0 if no fp64 dump or in FP16.
    double noise(const std::string& key, bool maxAbs, size_t from = 0, size_t count = 0) const
    {
        if (fp16_ || !fp64_ || !fp64_->contains(key))
            return 0.0;
        std::vector<float> a = load(key), b = load64(key);
        if (count)
        {
            a = { a.begin() + from, a.begin() + from + count };
            b = { b.begin() + from, b.begin() + from + count };
        }
        const Stats s = compare(a, b);
        return 2.0 * (maxAbs ? s.maxDiff : s.relL2);
    }

public:
    Verifier(const std::string& dir, bool fp16)
    : ckpt_(dir)
    , fp16_(fp16)
    {
        if (std::filesystem::exists(dir + "/fp64/reference.safetensors"))
            fp64_.emplace(dir + "/fp64");
    }

    bool fp16() const { return fp16_; }
    bool has(const std::string& key) const { return ckpt_.contains(key); }

    std::vector<float> load(const std::string& key) const
    {
        const vai::Tensor tensor(ckpt_[key], vai::Dtype::Fp32);
        const float* values = static_cast<const float*>(tensor.hostData());
        return { values, values + tensor.numElements() };
    }

    // EXACT ------------------------------------------------------------------------
    void checkIds(const char* name, const std::vector<uint32_t>& ids)
    {
        const std::vector<float> expected = load("input_ids");
        bool ok = ids.size() == expected.size();
        for (size_t i = 0; ok && i < ids.size(); ++i)
            ok = float(ids[i]) == expected[i];
        verdict(ok, name);
        printf("%zu ids (reference %zu):", ids.size(), expected.size());
        for (uint32_t id : ids)
            printf(" %u", id);
        printf("\n");
    }

    // HOST -------------------------------------------------------------------------
    void checkMax(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, double limit)
    {
        reportMax(name, actual, expected, limit);
    }

    // NET / OUT ----------------------------------------------------------------------
    void check(const char* name, const std::vector<float>& actual, const std::vector<float>& expected, const Limit& limit)
    {
        report(name, actual, expected, fp16_ ? limit.fp16 : limit.fp32);
    }
    // per > 0: key holds per-query rows of per values, compared through matchDuplicates' matching.
    void check(const char* name, const std::vector<float>& actual, const std::string& key, const Limit& limit,
               size_t per = 0)
    {
        const std::vector<float> expected = per ? matched(load(key), per) : load(key);
        report(name, actual, expected, std::max(fp16_ ? limit.fp16 : limit.fp32, noise(key, false)));
    }
    // floorKey [from, from + count): the golden values expected comes from, for the FP32 noise.
    void checkMaxAbs(const char* name, const std::vector<float>& actual, const std::vector<float>& expected,
                     const Limit& limit, const std::string& floorKey = "", size_t from = 0, size_t count = 0)
    {
        const double n = floorKey.empty() ? 0.0 : noise(floorKey, true, from, count);
        reportMax(name, actual, expected, std::max(fp16_ ? limit.fp16 : limit.fp32, n));
    }

    // Duplicate queries -----------------------------------------------------------------
    // The decoder sometimes puts two queries on one object, keeps one and suppresses the other
    // (heldout-c: queries 84 and 171, boxes within 0.8 px, scores 0.837 and 0.056). Which one
    // wins is a near tie that FP16 rounding can break the other way; the detection is the same.
    // Two queries are duplicates when the reference puts them on one object, their reference
    // boxes within the post-processed pixel limit, and either side keeps one of them (score within
    // eps of the threshold or above). Only the golden's boxes decide who is a duplicate, so our
    // output cannot make two objects interchangeable. Within each group of duplicates, our queries
    // are matched one to one with the reference's by the least sum of |logit diff| (the identity
    // on a tie), and every later check (the all-query outputs, the kept instances, scores, boxes, masks)
    // compares through that matching, on the usual limits. Queries that are not duplicates are
    // never re-matched: a swap of two distinct objects fails however close their scores are
    // (--perturb swap-queries).
    void matchDuplicates(const std::vector<float>& logits, float presenceLogit, uint32_t width, uint32_t height,
                         float threshold)
    {
        const std::vector<float> refLogits = load("pred_logits"), refBoxes = load("pred_boxes");
        const size_t Q = refLogits.size();
        match_.resize(Q);
        for (size_t q = 0; q < Q; ++q)
            match_[q] = q;
        if (logits.size() != Q)
            return;   // the all-query checks report the size mismatch
        const float presence = sigmoid(presenceLogit), refPresence = sigmoid(load("presence_logits")[0]);
        const double eps = 0.02, limit = fp16_ ? kLimits.boxPx16 : kLimits.boxPx32;
        const double scale[4] = { double(width), double(height), double(width), double(height) };
        auto px = [&](const std::vector<float>& b, size_t i, size_t j) {
            double d = 0;
            for (int k = 0; k < 4; ++k)
                d = std::max(d, std::abs(double(b[i * 4 + k]) - double(b[j * 4 + k])) * scale[k]);
            return d;
        };
        auto kept = [&](size_t q) {
            return sigmoid(logits[q]) * presence > threshold - eps ||
                   sigmoid(refLogits[q]) * refPresence > threshold - eps;
        };
        std::vector<size_t> group(Q);   // union-find over the duplicate pairs
        for (size_t q = 0; q < Q; ++q)
            group[q] = q;
        auto root = [&](size_t q) {
            while (group[q] != q)
                q = group[q] = group[group[q]];
            return q;
        };
        for (size_t a = 0; a < Q; ++a)
            for (size_t b = a + 1; b < Q; ++b)
                if ((kept(a) || kept(b)) && px(refBoxes, a, b) <= limit)
                    group[root(b)] = root(a);

        size_t groups = 0, moved = 0;
        for (size_t r = 0; r < Q; ++r)
        {
            if (root(r) != r)
                continue;
            std::vector<size_t> g;   // ascending: the identity is the first order tried
            for (size_t q = 0; q < Q; ++q)
                if (root(q) == r)
                    g.push_back(q);
            if (g.size() < 2)
                continue;
            ++groups;
            printf("         duplicate queries");
            for (size_t q : g)
                printf(" %zu", q);
            if (g.size() > 8)   // 8! orders at most; the identity past that
            {
                printf(": %zu, too many to match, compared by query\n", g.size());
                continue;
            }
            auto cost = [&](const std::vector<size_t>& to) {
                double c = 0;
                for (size_t i = 0; i < g.size(); ++i)
                    c += std::abs(double(logits[g[i]]) - double(refLogits[to[i]]));
                return c;
            };
            std::vector<size_t> to = g, best = g;
            double bestCost = cost(g);
            while (std::next_permutation(to.begin(), to.end()))
                if (const double c = cost(to); c < bestCost)
                    bestCost = c, best = to;
            for (size_t i = 0; i < g.size(); ++i)
            {
                match_[g[i]] = best[i];
                moved += best[i] != g[i];
                if (best[i] != g[i])
                    printf(", ours %zu -> reference %zu", g[i], best[i]);
            }
            printf("%s\n", best == g ? ": matched by query" : "");
        }
        if (groups)
            printf("         %zu duplicate group(s), %zu queries matched across a duplicate\n", groups, moved);
    }

    // The reference's per-query rows [Q, per] in our query order (the identity without matchDuplicates).
    std::vector<float> matched(const std::vector<float>& ref, size_t per) const
    {
        if (match_.empty() || ref.size() != match_.size() * per)
            return ref;
        std::vector<float> out(ref.size());
        for (size_t q = 0; q < match_.size(); ++q)
            std::copy_n(ref.begin() + match_[q] * per, per, out.begin() + q * per);
        return out;
    }

    // POST ---------------------------------------------------------------------------
    // Our detections against the reference's post_process_instance_segmentation, paired by
    // query (through matchDuplicates' matching): the reference keeps, in query order, the
    // queries whose sigmoid(logit) x sigmoid(presence) passes the threshold, so its kept
    // queries follow from its own pred_logits. An instance only one side keeps must lie within
    // eps of the threshold (a near-threshold flip, reported); the paired ones are compared.
    void checkDetections(const Detections& det, float threshold)
    {
        const std::vector<float> scores = load("post_scores"), boxes = load("post_boxes"), masks = load("post_masks");
        const std::vector<float> logits = load("pred_logits");
        const float presence = sigmoid(load("presence_logits")[0]);
        const size_t plane = size_t(det.width) * det.height;
        const size_t K = scores.size();
        const double eps = 0.02;

        std::vector<size_t> refQuery;   // reference instance k -> its query
        for (size_t q = 0; q < logits.size(); ++q)
            if (sigmoid(logits[q]) * presence > threshold)
                refQuery.push_back(q);
        if (refQuery.size() != K)
            throw std::runtime_error("reference post_scores do not follow from its pred_logits");

        auto ref = [&](uint32_t q) { return q < match_.size() ? match_[q] : size_t(q); };
        size_t paired = 0, flips = 0, misses = 0, across = 0;
        std::vector<std::pair<size_t, size_t>> pairs;   // (ours, reference)
        for (size_t i = 0; i < det.instances.size(); ++i)
        {
            const auto at = std::find(refQuery.begin(), refQuery.end(), ref(det.instances[i].query));
            across += at != refQuery.end() && *at != det.instances[i].query;
            if (at != refQuery.end())
                pairs.emplace_back(i, size_t(at - refQuery.begin())), ++paired;
            else if (std::abs(det.instances[i].score - threshold) < eps)
                ++flips;   // ours only, at the threshold
            else
                ++misses;
        }
        for (size_t k = 0; k < K; ++k)
        {
            const bool ours = std::any_of(det.instances.begin(), det.instances.end(),
                                          [&](const Instance& in) { return ref(in.query) == refQuery[k]; });
            if (!ours)
                (std::abs(scores[k] - threshold) < eps ? flips : misses)++;
        }
        verdict(misses == 0, "kept instances");
        printf("%zu (reference %zu): %zu paired by query (%zu across duplicates), %zu near-threshold flips "
               "(within %.2f), %zu other\n",
               det.instances.size(), K, paired, across, flips, eps, misses);

        double maxScore = 0, maxPx = 0, minIou = 1.0;
        for (auto [i, k] : pairs)
        {
            const Instance& in = det.instances[i];
            maxScore = std::max(maxScore, double(std::abs(in.score - scores[k])));
            for (int j = 0; j < 4; ++j)
                maxPx = std::max(maxPx, double(std::abs(in.box[j] - boxes[k * 4 + j])));
            size_t inter = 0, uni = 0;
            for (size_t p = 0; p < plane; ++p)
            {
                const bool a = in.mask[p] != 0, b = masks[k * plane + p] > 0.5f;
                inter += a && b;
                uni += a || b;
            }
            minIou = std::min(minIou, uni ? double(inter) / double(uni) : 1.0);
        }
        const auto& L = kLimits;
        bool okS = maxScore <= (fp16_ ? L.scores.fp16 : L.scores.fp32);
        verdict(okS, "scores");
        printf("max |diff| %.3e (limit %.1e)\n", maxScore, fp16_ ? L.scores.fp16 : L.scores.fp32);
        bool okB = maxPx <= (fp16_ ? L.boxPx16 : L.boxPx32);
        verdict(okB, "boxes (pixels)");
        printf("max |diff| %.3f px (limit %.1f)\n", maxPx, fp16_ ? L.boxPx16 : L.boxPx32);
        bool okM = minIou >= (fp16_ ? L.iou16 : L.iou32);
        verdict(okM, "masks (IoU)");
        printf("min IoU %.5f (limit %.3f) over %zu paired instances\n", minIou, fp16_ ? L.iou16 : L.iou32, pairs.size());
    }

    // One click's answer: the tokens chosen (a flip allowed when token 0's stability sits within
    // the margin of the threshold), and per mask the binary IoU at the image's size.
    void checkClick(const std::string& p, const std::vector<uint32_t>& tokens, const std::vector<std::vector<uint8_t>>& masks,
                    float refStability)
    {
        const auto& L = kClickLimits;
        const std::vector<float> chosen = load(p + "chosen"), post = load(p + "post_masks");
        bool same = chosen.size() == tokens.size();
        for (size_t k = 0; same && k < tokens.size(); ++k)
            same = float(tokens[k]) == chosen[k];
        const bool nearFlip = std::abs(refStability - 0.98f) < L.stabilityMargin;
        verdict(same || nearFlip, (p + "tokens").c_str());
        printf("ours");
        for (uint32_t t : tokens)
            printf(" %u", t);
        printf(", reference");
        for (float t : chosen)
            printf(" %.0f", t);
        printf(" (stability %.4f)%s\n", refStability, same ? "" : " near-threshold flip");
        if (!same)
            return;
        // Gated: the mask an app shows (the reference's highest predicted IoU; the only one
        // without multimask). Reported: every mask. A multimask output the model itself rates
        // low (predicted IoU ~0.5, a few thousand pixels of soft edge) moves by more than its
        // logits' rel L2 suggests; those logits are judged by "masks (4 tokens)".
        const std::vector<float> refIou = load(p + "iou");
        const size_t shown = size_t(std::max_element(refIou.begin(), refIou.end()) - refIou.begin());
        const size_t plane = masks.empty() ? 0 : masks[0].size();
        std::vector<double> ious(masks.size(), 1.0);
        for (size_t k = 0; k < masks.size(); ++k)
        {
            size_t inter = 0, uni = 0;
            for (size_t i = 0; i < plane; ++i)
            {
                const bool a = masks[k][i] != 0, b = post[k * plane + i] > 0.5f;
                inter += a && b;
                uni += a || b;
            }
            ious[k] = uni ? double(inter) / double(uni) : 1.0;
        }
        const double lim = fp16_ ? L.maskIou16 : L.maskIou32;
        verdict(ious[shown] >= lim, (p + "shown mask (IoU)").c_str());
        printf("IoU %.5f (limit %.3f), mask %zu of %zu; every mask: min %.5f\n", ious[shown], lim, shown, masks.size(),
               *std::min_element(ious.begin(), ious.end()));
    }

    void checkFinite(const char* name, const std::vector<float>& v)
    {
        const bool ok = allFinite(v);
        verdict(ok, name);
        printf("%s\n", ok ? "all finite" : "NOT FINITE");
    }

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

private:
    void verdict(bool ok, const char* name)
    {
        passed_ = passed_ && ok;
        printf("  [%s] %-30s ", ok ? " ok " : "FAIL", name);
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

}   // namespace model::experimental::sam3

#endif   // EXPERIMENTAL_SAM3_VERIFY_H
