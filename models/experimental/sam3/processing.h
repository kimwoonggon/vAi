/*=============================================================================
  Written by   (contributor)
  Processing   SAM 3's host-side work, as Hugging Face transformers' Sam3Processor,
               Sam3ImageProcessor and Sam3Model (Apache-2.0) do it:
                 image   squashed to 1008 x 1008 (torchvision's uint8 antialiased
                         bilinear), x / 255, (x - 0.5) / 0.5, CHW
                 prompt  CLIP BPE ids with BOS / EOS, the valid tokens only (the model
                         is causal over them, so the 32-token padding changes nothing)
                 FPN     the 72 x 72 level's sine position encoding (normalize=True)
                 decoder per layer: the boxes' sine embedding (encode_boxes), the
                         BoxRPB log-scaled deltas (_get_rpb_matrix) and the box
                         refinement sigmoid(delta + inverse_sigmoid(ref, 1e-3))
                 scores  the prompt's mean-pooled text_proj, the query dot product
                         x 1/sqrt(256), clamp +-12; presence clamp +-10
                 output  post_process_instance_segmentation: sigmoid(logit) x
                         sigmoid(presence) > threshold, boxes xyxy x (W, H, W, H),
                         masks sigmoid -> bilinear (align_corners False) to the
                         image -> > mask_threshold. No NMS.
               exemplars Sam3Processor's input_boxes (pixels xyxy / (W, H, W, H), then
                         cxcywh) and Sam3GeometryEncoder's host part: the box rows
                         (cx cy w h, the centre's sine encoding, h w, the label) and
                         torchvision's roi_align (aligned=False, adaptive sampling) as
                         bilinear weights over the 72 x 72 level; a box-only prompt's
                         text is "visual", as Sam3Processor sets it.
               clicks  Sam3TrackerProcessor / Sam3TrackerPromptEncoder: points and
                         box corners scaled to the 1008 frame, + 0.5, / 1008, the
                         random Fourier encoding sin / cos(2 pi (2c - 1) G), the
                         label embeddings (point_embed: 0 negative, 1 positive,
                         2 / 3 box corners; not_a_point for the pad point); the
                         image-wide encoding of the 72 x 72 cell centres; the
                         single-mask stability fallback; masks bilinear to the
                         image, > 0.
               All float32 in torch's operation order, so the constants agree with
               the reference to a few ulps (libm against torch's vectorized sin /
               cos / log2 / pow).
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3_PROCESSING_H
#define EXPERIMENTAL_SAM3_PROCESSING_H

#include "vai/utils/image-processor.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::sam3 {

inline constexpr float kTwoPi = float(2.0 * std::numbers::pi);


// [3, S, S] pixels in [-1, 1].
inline std::vector<float> imagePixels(vai::utils::ImageProcessor& image, uint32_t S)
{
    return image.resize({ S, S }, vai::utils::Resize::BilinearAntialiasInt16).normalize(-1.0f, 1.0f).chw();
}

// BOS, the prompt's BPE ids, EOS; cut at maxTokens as CLIP's tokenizer truncates (EOS kept).
inline std::vector<uint32_t> promptIds(
    const vai::utils::Tokenizer& tokenizer, const std::string& prompt, uint32_t maxTokens = 32, uint32_t bos = 49406,
    uint32_t eos = 49407)
{
    std::vector<int> body = tokenizer.encode(prompt);
    std::vector<uint32_t> ids = { bos };
    for (int id : body)
        if (ids.size() + 1 < maxTokens)
            ids.push_back(uint32_t(id));
    ids.push_back(eos);
    return ids;
}

// torch: temperature ** (2 * (i // 2) / features), float32.
inline std::vector<float> sineDimT(uint32_t features, float temperature = 10000.0f)
{
    std::vector<float> dimT(features);
    for (uint32_t i = 0; i < features; ++i)
        dimT[i] = std::pow(temperature, float(2 * (i / 2)) / float(features));
    return dimT;
}

// Sam3SinePositionEmbedding.build_sine_position_embedding (normalize=True, scale 2 pi) for an
// H x W map of 2 * features channels, channels last: [H * W, 2 * features] (pos_y, then pos_x,
// each sin / cos interleaved).
inline std::vector<float> fpnPositionHwc(uint32_t H, uint32_t W, uint32_t features)
{
    const std::vector<float> dimT = sineDimT(features);
    std::vector<float> pos(size_t(H) * W * 2 * features);
    const float yLast = float(H) + 1e-6f, xLast = float(W) + 1e-6f;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x)
        {
            const float ye = float(y + 1) / yLast * kTwoPi, xe = float(x + 1) / xLast * kTwoPi;
            float* p = pos.data() + (size_t(y) * W + x) * 2 * features;
            for (uint32_t i = 0; i < features; ++i)
            {
                const float vy = ye / dimT[i], vx = xe / dimT[i];
                p[i] = (i % 2 == 0) ? std::sin(vy) : std::cos(vy);
                p[features + i] = (i % 2 == 0) ? std::sin(vx) : std::cos(vx);
            }
        }
    return pos;
}

// Sam3SinePositionEmbedding.encode_boxes: boxes [Q, 4] (cx, cy, w, h) -> [Q, 4 * features],
// the order (y, x, w, h), each sin / cos interleaved.
inline std::vector<float> boxSine(const std::vector<float>& boxes, uint32_t features)
{
    const std::vector<float> dimT = sineDimT(features);
    const size_t Q = boxes.size() / 4;
    std::vector<float> out(Q * 4 * features);
    static constexpr uint32_t order[4] = { 1, 0, 2, 3 };   // y, x, w, h
    for (size_t q = 0; q < Q; ++q)
        for (uint32_t part = 0; part < 4; ++part)
        {
            const float e = boxes[q * 4 + order[part]] * kTwoPi;
            float* o = out.data() + (q * 4 + part) * features;
            for (uint32_t i = 0; i < features; ++i)
            {
                const float v = e / dimT[i];
                o[i] = (i % 2 == 0) ? std::sin(v) : std::cos(v);
            }
        }
    return out;
}

// _get_rpb_matrix's log-scaled deltas: for boxes [Q, 4] (cx, cy, w, h) on an S x S grid,
// dy [Q, S, 2] = coord_h - (y0, y1), dx [Q, S, 2] = coord_w - (x0, x1), each
// sign(8 d) log2(|8 d| + 1) / 3.
inline void rpbDeltas(const std::vector<float>& boxes, uint32_t S, std::vector<float>& dy, std::vector<float>& dx)
{
    const size_t Q = boxes.size() / 4;
    dy.resize(Q * S * 2);
    dx.resize(Q * S * 2);
    auto encode = [](float d) {
        const float d8 = d * 8.0f;
        const float sign = d8 > 0.0f ? 1.0f : (d8 < 0.0f ? -1.0f : 0.0f);
        return sign * std::log2(std::abs(d8) + 1.0f) / 3.0f;
    };
    for (size_t q = 0; q < Q; ++q)
    {
        const float cx = boxes[q * 4], cy = boxes[q * 4 + 1], w = boxes[q * 4 + 2], h = boxes[q * 4 + 3];
        const float x0 = cx - 0.5f * w, y0 = cy - 0.5f * h, x1 = cx + 0.5f * w, y1 = cy + 0.5f * h;
        for (uint32_t s = 0; s < S; ++s)
        {
            const float c = float(s) / float(S);
            dy[(q * S + s) * 2 + 0] = encode(c - y0);
            dy[(q * S + s) * 2 + 1] = encode(c - y1);
            dx[(q * S + s) * 2 + 0] = encode(c - x0);
            dx[(q * S + s) * 2 + 1] = encode(c - x1);
        }
    }
}

inline float sigmoid(float x)
{
    return 1.0f / (1.0f + std::exp(-x));
}

inline float inverseSigmoid(float x, float eps = 1e-3f)
{
    x = std::clamp(x, 0.0f, 1.0f);
    const float x1 = std::max(x, eps), x2 = std::max(1.0f - x, eps);
    return std::log(x1 / x2);
}

// One decoder layer's refinement: sigmoid(delta + inverse_sigmoid(ref)), in place.
inline void refineBoxes(std::vector<float>& boxes, const std::vector<float>& delta)
{
    for (size_t i = 0; i < boxes.size(); ++i)
        boxes[i] = sigmoid(delta[i] + inverseSigmoid(boxes[i]));
}

// Exemplar boxes (PCS) ---------------------------------------------------------------

// Sam3Processor: pixel boxes x1, y1, x2, y2 [N, 4] -> normalized cxcywh [N, 4] (float32,
// _normalize_coordinates then box_xyxy_to_cxcywh).
inline std::vector<float> exemplarCxcywh(const std::vector<float>& pixels, uint32_t width, uint32_t height)
{
    std::vector<float> out(pixels.size());
    for (size_t n = 0; n < pixels.size() / 4; ++n)
    {
        const float x0 = pixels[n * 4] / float(width), y0 = pixels[n * 4 + 1] / float(height);
        const float x1 = pixels[n * 4 + 2] / float(width), y1 = pixels[n * 4 + 3] / float(height);
        out[n * 4 + 0] = (x0 + x1) / 2;
        out[n * 4 + 1] = (y0 + y1) / 2;
        out[n * 4 + 2] = x1 - x0;
        out[n * 4 + 3] = y1 - y0;
    }
    return out;
}

// GeometryNet's inBoxRows [N, 4 + D + 4]: per box cx cy w h (boxes_direct_project's input),
// _encode_box_coordinates' pos_y | pos_x (sine of the centre, D / 2 each) then h, w
// (boxes_pos_enc_project's input), then the label one-hot (0 negative, 1 positive: the
// label_embed row). The loader lays the three projections' columns out in the same order.
inline std::vector<float> exemplarRows(const std::vector<float>& cxcywh, const std::vector<int>& labels, uint32_t D)
{
    const uint32_t F = D / 2, K = 4 + D + 4;
    const std::vector<float> dimT = sineDimT(F);
    const size_t N = cxcywh.size() / 4;
    std::vector<float> rows(N * K, 0.0f);
    for (size_t n = 0; n < N; ++n)
    {
        const float* b = cxcywh.data() + n * 4;
        float* r = rows.data() + n * K;
        std::copy_n(b, 4, r);
        for (uint32_t part = 0; part < 2; ++part)   // y, then x
        {
            const float e = b[1 - part] * kTwoPi;
            for (uint32_t i = 0; i < F; ++i)
            {
                const float v = e / dimT[i];
                r[4 + part * F + i] = (i % 2 == 0) ? std::sin(v) : std::cos(v);
            }
        }
        r[4 + D] = b[3];
        r[4 + D + 1] = b[2];
        r[4 + D + 2 + (labels[n] ? 1 : 0)] = 1.0f;
    }
    return rows;
}

// torchvision.ops.roi_align(features [C, S, S], boxes, R) with spatial_scale 1, sampling_ratio
// -1 (ceil(roi side / R) samples per bin side) and aligned=False, as a matrix: row (n, ph, pw)
// [N * R * R, S * S] holds the bilinear weights of the bin's samples / their count, so
// roi = weights x features^T. Boxes normalized cxcywh, scaled to the S x S grid as
// Sam3GeometryEncoder does (cxcywh -> xyxy, x S).
inline std::vector<float> roiAlignWeights(const std::vector<float>& cxcywh, uint32_t S, uint32_t R)
{
    const size_t N = cxcywh.size() / 4, T = size_t(S) * S;
    std::vector<float> w(N * R * R * T, 0.0f);
    const float side = float(S);
    for (size_t n = 0; n < N; ++n)
    {
        const float cx = cxcywh[n * 4], cy = cxcywh[n * 4 + 1], bw = cxcywh[n * 4 + 2], bh = cxcywh[n * 4 + 3];
        const float x0 = (cx - 0.5f * bw) * side, y0 = (cy - 0.5f * bh) * side;
        const float x1 = (cx + 0.5f * bw) * side, y1 = (cy + 0.5f * bh) * side;
        const float roiW = std::max(x1 - x0, 1.0f), roiH = std::max(y1 - y0, 1.0f);
        const float binW = roiW / float(R), binH = roiH / float(R);
        const int gridW = int(std::ceil(roiW / float(R))), gridH = int(std::ceil(roiH / float(R)));
        const float count = float(std::max(gridW * gridH, 1));
        for (uint32_t ph = 0; ph < R; ++ph)
            for (uint32_t pw = 0; pw < R; ++pw)
            {
                float* row = w.data() + ((n * R + ph) * R + pw) * T;
                for (int iy = 0; iy < gridH; ++iy)
                {
                    float y = y0 + float(ph) * binH + float(iy + 0.5f) * binH / float(gridH);
                    for (int ix = 0; ix < gridW; ++ix)
                    {
                        float x = x0 + float(pw) * binW + float(ix + 0.5f) * binW / float(gridW);
                        if (y < -1.0f || y > side || x < -1.0f || x > side)
                            continue;   // outside: a zero sample, still counted
                        float yy = std::max(y, 0.0f), xx = std::max(x, 0.0f);
                        int yLo = int(yy), xLo = int(xx), yHi, xHi;
                        if (yLo >= int(S) - 1)
                            yHi = yLo = int(S) - 1, yy = float(yLo);
                        else
                            yHi = yLo + 1;
                        if (xLo >= int(S) - 1)
                            xHi = xLo = int(S) - 1, xx = float(xLo);
                        else
                            xHi = xLo + 1;
                        const float ly = yy - float(yLo), lx = xx - float(xLo), hy = 1.0f - ly, hx = 1.0f - lx;
                        row[size_t(yLo) * S + xLo] += hy * hx / count;
                        row[size_t(yLo) * S + xHi] += hy * lx / count;
                        row[size_t(yHi) * S + xLo] += ly * hx / count;
                        row[size_t(yHi) * S + xHi] += ly * lx / count;
                    }
                }
            }
    }
    return w;
}

inline std::vector<float> cxcywhToXyxy(const std::vector<float>& boxes)
{
    std::vector<float> out(boxes.size());
    for (size_t q = 0; q < boxes.size() / 4; ++q)
    {
        const float cx = boxes[q * 4], cy = boxes[q * 4 + 1], w = boxes[q * 4 + 2], h = boxes[q * 4 + 3];
        out[q * 4 + 0] = cx - 0.5f * w;
        out[q * 4 + 1] = cy - 0.5f * h;
        out[q * 4 + 2] = cx + 0.5f * w;
        out[q * 4 + 3] = cy + 0.5f * h;
    }
    return out;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Sam3DotProductScoring's text side and score, on the host: the valid rows of
// text_mlp_out_norm's output [n, D] mean-pooled, then text_proj (W [D, D], b [D]).
/////////////////////////////////////////////////////////////////////////////////////////
struct TextScorer
{
    std::vector<float> weight, bias;   // text_proj
    std::vector<float> projText;       // [D], the current prompt's

    void setPrompt(const std::vector<float>& normed, uint32_t D)
    {
        const size_t n = normed.size() / D;
        std::vector<float> pooled(D, 0.0f);
        for (size_t t = 0; t < n; ++t)
            for (uint32_t c = 0; c < D; ++c)
                pooled[c] += normed[t * D + c];
        for (float& v : pooled)
            v /= float(n);
        projText.assign(D, 0.0f);
        for (uint32_t o = 0; o < D; ++o)
        {
            float acc = 0.0f;
            for (uint32_t c = 0; c < D; ++c)
                acc += weight[size_t(o) * D + c] * pooled[c];
            projText[o] = acc + bias[o];
        }
    }

    // proj_queries [Q, D] -> logits [Q], scaled by 1 / sqrt(D) and clamped to +-12.
    std::vector<float> logits(const std::vector<float>& projQueries) const
    {
        const size_t D = projText.size(), Q = projQueries.size() / D;
        const float scale = float(1.0 / std::sqrt(double(D)));
        std::vector<float> out(Q);
        for (size_t q = 0; q < Q; ++q)
        {
            float acc = 0.0f;
            for (size_t c = 0; c < D; ++c)
                acc += projQueries[q * D + c] * projText[c];
            out[q] = std::clamp(acc * scale, -12.0f, 12.0f);
        }
        return out;
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// post_process_instance_segmentation
/////////////////////////////////////////////////////////////////////////////////////////
struct Instance
{
    uint32_t query;
    float score;
    float box[4];                 // x0, y0, x1, y1 in image pixels
    std::vector<uint8_t> mask;    // [H, W], 0 / 1
};

struct Detections
{
    uint32_t width = 0, height = 0;
    float presence = 0.0f;   // sigmoid(presence logit)
    std::vector<Instance> instances;
};

// torch's upsample_bilinear2d (align_corners False) of one [h, w] plane to [H, W].
inline std::vector<float> resizeBilinear(const float* src, uint32_t h, uint32_t w, uint32_t H, uint32_t W)
{
    std::vector<float> dst(size_t(H) * W);
    auto axis = [](uint32_t in, uint32_t out, std::vector<uint32_t>& i0, std::vector<uint32_t>& i1,
                   std::vector<float>& l0, std::vector<float>& l1) {
        const float scale = float(in) / float(out);
        i0.resize(out), i1.resize(out), l0.resize(out), l1.resize(out);
        for (uint32_t o = 0; o < out; ++o)
        {
            float real = scale * (float(o) + 0.5f) - 0.5f;
            real = real < 0.0f ? 0.0f : real;
            const uint32_t a = std::min(uint32_t(real), in - 1);
            i0[o] = a;
            i1[o] = a < in - 1 ? a + 1 : a;
            l1[o] = real - float(a);
            l0[o] = 1.0f - l1[o];
        }
    };
    std::vector<uint32_t> y0, y1, x0, x1;
    std::vector<float> ly0, ly1, lx0, lx1;
    axis(h, H, y0, y1, ly0, ly1);
    axis(w, W, x0, x1, lx0, lx1);
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x)
        {
            const float* r0 = src + size_t(y0[y]) * w;
            const float* r1 = src + size_t(y1[y]) * w;
            dst[size_t(y) * W + x] = ly0[y] * (lx0[x] * r0[x0[x]] + lx1[x] * r0[x1[x]]) +
                                     ly1[y] * (lx0[x] * r1[x0[x]] + lx1[x] * r1[x1[x]]);
        }
    return dst;
}

// logits [Q], presence logit, boxes [Q, 4] xyxy normalized, masks [Q, mh, mw] logits.
inline Detections postProcess(
    const std::vector<float>& logits, float presenceLogit, const std::vector<float>& boxesXyxy,
    const std::vector<float>& masks, uint32_t mh, uint32_t mw, uint32_t width, uint32_t height, float threshold,
    float maskThreshold)
{
    Detections det{ .width = width, .height = height, .presence = sigmoid(presenceLogit) };
    const size_t plane = size_t(mh) * mw;
    std::vector<float> prob(plane);
    for (uint32_t q = 0; q < logits.size(); ++q)
    {
        const float score = sigmoid(logits[q]) * det.presence;
        if (!(score > threshold))
            continue;
        Instance inst{ .query = q, .score = score };
        const float scale[4] = { float(width), float(height), float(width), float(height) };
        for (int k = 0; k < 4; ++k)
            inst.box[k] = boxesXyxy[size_t(q) * 4 + k] * scale[k];
        for (size_t i = 0; i < plane; ++i)
            prob[i] = sigmoid(masks[q * plane + i]);
        const std::vector<float> up = resizeBilinear(prob.data(), mh, mw, height, width);
        inst.mask.resize(up.size());
        for (size_t i = 0; i < up.size(); ++i)
            inst.mask[i] = up[i] > maskThreshold ? 1 : 0;
        det.instances.push_back(std::move(inst));
    }
    return det;
}



/////////////////////////////////////////////////////////////////////////////////////////
// The click (point / box) prompt, on the host
/////////////////////////////////////////////////////////////////////////////////////////

// Sam3TrackerPositionalEmbedding of one point in [0, 1]^2 (x, y): G [2, F] -> out [2F],
// sin then cos of 2 pi ((2x - 1) G[0] + (2y - 1) G[1]).
inline void fourierEncode(const std::vector<float>& G, uint32_t F, float x, float y, float* out)
{
    const float cx = 2.0f * x - 1.0f, cy = 2.0f * y - 1.0f;
    for (uint32_t j = 0; j < F; ++j)
    {
        const float v = (cx * G[j] + cy * G[F + j]) * kTwoPi;
        out[j] = std::sin(v);
        out[F + j] = std::cos(v);
    }
}

// get_image_wide_positional_embeddings: the cell centres of an S x S grid, channels last [S * S, 2F].
inline std::vector<float> imageWidePe(const std::vector<float>& G, uint32_t F, uint32_t S)
{
    std::vector<float> pe(size_t(S) * S * 2 * F);
    for (uint32_t i = 0; i < S; ++i)
        for (uint32_t j = 0; j < S; ++j)
            fourierEncode(G, F, (float(j) + 1.0f - 0.5f) / float(S), (float(i) + 1.0f - 0.5f) / float(S),
                          pe.data() + (size_t(i) * S + j) * 2 * F);
    return pe;
}

// The prompt encoder's embedding tables (tracker_model.prompt_encoder).
struct PromptTables
{
    std::vector<float> gaussian;     // shared_embedding.positional_embedding [2, F]
    std::vector<float> pointEmbed;   // [4, D]: negative, positive, box corner 1, box corner 2
    std::vector<float> notAPoint;    // [D]
    uint32_t F = 0, D = 0;
};

// Sam3TrackerPromptEncoder's sparse embeddings [n, D] for points (image pixels x, y and a
// label: 1 positive, 0 negative) and an optional box (x1, y1, x2, y2 pixels) of a width x
// height image, as Sam3TrackerProcessor scales them to the S-pixel input: points (and the
// pad point, label -1, when there is no box), then the box's two corners and its pad point.
// No points and no box: HF's empty prompt, one point (0, 0) of label -1 and its pad.
// swapXY: a deliberate fault (coordinates read as y, x).
inline std::vector<float> sparseEmbeddings(const PromptTables& t, const std::vector<float>& points,
                                           const std::vector<int>& labels, const float* box, uint32_t width,
                                           uint32_t height, uint32_t S, bool swapXY = false)
{
    if (points.size() != 2 * labels.size())
        throw std::invalid_argument("sam3: points [n, 2] and labels [n]");
    const uint32_t D = t.D;
    const float sx = float(double(S) / double(width)), sy = float(double(S) / double(height));
    std::vector<float> out;
    auto embed = [&](float x, float y, int label) {   // x, y already in the S frame
        out.resize(out.size() + D);
        float* row = out.data() + out.size() - D;
        if (label == -1)
        {
            std::copy(t.notAPoint.begin(), t.notAPoint.end(), row);
            return;
        }
        const float px = (swapXY ? y : x) + 0.5f, py = (swapXY ? x : y) + 0.5f;
        fourierEncode(t.gaussian, t.F, px / float(S), py / float(S), row);
        for (uint32_t d = 0; d < D; ++d)
            row[d] += t.pointEmbed[size_t(label) * D + d];
    };
    for (size_t i = 0; i < labels.size(); ++i)
    {
        if (labels[i] != 0 && labels[i] != 1)
            throw std::invalid_argument("sam3: point labels are 1 (positive) or 0 (negative)");
        embed(points[2 * i] * sx, points[2 * i + 1] * sy, labels[i]);
    }
    if (labels.empty() && !box)
        embed(0.0f, 0.0f, -1);
    if (!box)
        embed(0.0f, 0.0f, -1);   // the pad point
    else
    {
        embed(box[0] * sx, box[1] * sy, 2);
        embed(box[2] * sx, box[3] * sy, 3);
        embed(0.0f, 0.0f, -1);
    }
    return out;
}

// The mask decoder's single-mask stability: |logits > delta| / |logits > -delta| (1 if empty).
inline float stabilityScore(const float* logits, size_t n, float delta = 0.05f)
{
    size_t inter = 0, uni = 0;
    for (size_t i = 0; i < n; ++i)
    {
        inter += logits[i] > delta;
        uni += logits[i] > -delta;
    }
    return uni > 0 ? float(inter) / float(uni) : 1.0f;
}

// post_process_masks: one [m, m] plane of logits to the image, > 0.
inline std::vector<uint8_t> maskToImage(const float* logits, uint32_t m, uint32_t width, uint32_t height)
{
    const std::vector<float> up = resizeBilinear(logits, m, m, height, width);
    std::vector<uint8_t> mask(up.size());
    for (size_t i = 0; i < up.size(); ++i)
        mask[i] = up[i] > 0.0f ? 1 : 0;
    return mask;
}

}   // namespace model::experimental::sam3

#endif   // EXPERIMENTAL_SAM3_PROCESSING_H
