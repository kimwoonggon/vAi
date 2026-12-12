/*=============================================================================
  Written by   (contributor)
  API          sam3::Detector - SAM 3's image detector behind four calls, for the
               demo and for an app (JNI) alike:
                 Detector det(ModelConfig::sam3(), vai::Dtype::Fp16);
                 det.load(vai::Checkpoint(dir));
                 det.setImage("photo.jpg");          // ViT + FPN, kept for prompts
                                                     // (or setImage(rgba, w, h, 4))
                 det.setPrompt(tokenizer, "red cup"); // CLIP, kept for images
                 det.run();                          // fusion, decoder, masks
                 Detections d = det.results(0.5f);   // threshold on the host
               or, every query unfiltered (scores, pixel boxes, 288 x 288 mask logits):
                 Segmentation s = det.segment(tokenizer, "red cup");
               or with exemplar boxes (pixels x1, y1, x2, y2; label 1 positive: "more like
               this", 0 negative: "not this"), with the text or alone (text "" reads
               "visual", as Sam3Processor sets it):
                 Segmentation s = det.segment(tokenizer, "red cup", { x1, y1, x2, y2 }, { 0 });
                 Segmentation s = det.segment(tokenizer, "", { x1, y1, x2, y2 }, { 1 });
               (or det.setExemplars(boxes, labels) before run(); setExemplars({}, {})
               clears them). Points are not a concept prompt: they go to click().
               or a click (point / box prompt, the interactive head) on the same image:
                 Click c = det.click({ x, y }, { 1 }, nullptr, true);   // 3 masks + IoU
                 Click r = det.click({ x, y, x2, y2 }, { 1, 0 }, box, false,
                                     &c.logits(c.best()));             // refine
                 std::vector<uint8_t> m = c.mask(c.best());              // image-sized
               Detector(cfg, Fp16, Fp32) is the mixed mode (FP16 weights, FP32 activations).
               setImage and setPrompt each cache their half, so another prompt on
               the same image (or another image for the same prompt) reruns only
               what depends on it. results() re-filters without a forward.

               The nets and what runs where:
                 VisionNet   pixels -> ViT -> FPN levels (GPU)
                 TextNet     ids -> CLIP -> text features, scoring text side (GPU)
                 EncoderNet  DETR encoder, mask decoder's prompt attention, pixel
                             decoder, instance / semantic projections (GPU)
                 6 x DecoderLayerNet  one decoder layer each (GPU); between them the
                             host refines the 200 boxes and turns them into the
                             next layer's sine embedding and BoxRPB deltas
                 MaskNet     pred_masks, the mask embeddings against the instance
                             map (GPU)
               With exemplar boxes, ahead of the encoder:
                 GeometryImageNet  the 72 level normed (channels first) and + pos (GPU,
                             once per image, at the first exemplar prompt)
                 GeometryNet the geometry encoder: ROI-aligned features (the host's
                             bilinear weights x the normed level), box rows, labels,
                             CLS, 3 layers; joined to the text's tokens (GPU)
               The click head (Sam3TrackerModel's prompt encoder and mask decoder):
                 TrackerNeckNet  its own FPN on the cached ViT output, conv_s0 /
                             conv_s1 (GPU, once per image, at the first click)
                 ClickNet    the two-way transformer, upscaling, hypernetwork MLPs,
                             IoU and object-score heads (GPU, per click)
                 MaskEmbedNet  a previous mask's logits as the dense prompt (GPU)
                 MaskNet     the 4 mask tokens against the upscaled embedding (GPU)
               The host encodes the points and box (random Fourier features) and
               picks the masks (multimask: tokens 1..3; single: token 0, or the best
               of 1..3 by IoU when token 0's stability is under 0.98).
               The host keeps the scores (a 256-wide dot product per query), the
               clamps and the post-processing (processing.h).
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3_SAM3_H
#define EXPERIMENTAL_SAM3_SAM3_H

#include "hf-weights.h"
#include "net.h"
#include "processing.h"
#include "vai/engine/tensor.h"
#include "vai/engine/weights.h"
#include "vai/utils/image-processor.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::sam3 {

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
        const uint32_t exponent = (halves[i] >> 10) & 31, mantissa = halves[i] & 1023;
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


// The raw outputs of one forward, as Sam3Model returns them.
struct Outputs
{
    std::vector<float> logits;      // [Q] pred_logits (clamped +-12)
    float presence = 0.0f;          // presence logit (clamped +-10)
    std::vector<float> boxes;       // [Q, 4] pred_boxes, xyxy normalized
    std::vector<float> masks;       // [Q, M, M] pred_masks, logits
    uint32_t maskSize = 0;          // M
};

// segment()'s answer for every query, before any threshold: what an app filters and draws.
struct Segmentation
{
    std::vector<float> scores;   // [Q] sigmoid(logit) x sigmoid(presence)
    std::vector<float> boxes;    // [Q, 4] xyxy in image pixels
    std::vector<float> masks;    // [Q, M, M] mask logits (> 0: inside), M = maskSize
    uint32_t maskSize = 0;       // 288
    float presence = 0.0f;       // sigmoid(presence logit)
};

// Every intermediate the verification reads (kept when Detector::keepStages).
struct Stages
{
    vai::Tensor vit, lnPre, fpn0, fpn1, fpn2;
    std::vector<std::pair<uint32_t, vai::Tensor>> blocks;   // ViT blocks, window order
    vai::Tensor textHidden, text, scoreText;
    vai::Tensor enc0, memory, maskEnc, pixelEmbed, instance, semantic;
    std::vector<vai::Tensor> decHidden;          // per layer [Q+1, D]
    std::vector<std::vector<float>> decBoxesIn;  // per layer, the boxes it read (cxcywh)
    std::vector<std::vector<float>> decBoxes;    // per layer, refined (cxcywh)
    std::vector<float> decPresence;              // per layer, clamped
    vai::Tensor queryPos0, normed;
    std::vector<float> posHwc;                   // the FPN level's sine encoding
    // Exemplar boxes (when setExemplars gave some)
    std::vector<float> exemplarBoxes;            // [N, 4] normalized cxcywh (host)
    vai::Tensor geoRoi, geoFeats, prompt;        // [N*49, F], [N + 1, D], [n + N + 1, D]
};

struct Timings
{
    double vision = 0, text = 0, encoder = 0, decoder = 0, masks = 0;
    double geometry = 0;                 // exemplar boxes: the geometry encoder (and once per image its input)
    double trackerNeck = 0, click = 0;   // the click head: once per image, per click
};

// click()'s answer: K = 3 masks (multimask) or 1, as Sam3TrackerModel returns them.
struct Click
{
    std::vector<float> masks;        // [K, M, M] low-res mask logits (> 0: inside), M = 288
    std::vector<float> iou;          // [K] predicted IoU (sigmoid of the IoU head)
    std::vector<uint32_t> tokens;    // [K] the mask token each came from (0 single, 1..3 multimask)
    float objectScore = 0.0f;        // object-score logit (> 0: an object)
    uint32_t maskSize = 0;           // M
    uint32_t width = 0, height = 0;  // the image's

    uint32_t count() const { return uint32_t(iou.size()); }
    uint32_t best() const { return uint32_t(std::max_element(iou.begin(), iou.end()) - iou.begin()); }
    // Mask k's logits [M * M]: what click(..., &maskInput) takes back for a refinement.
    std::vector<float> logits(uint32_t k) const
    {
        const size_t plane = size_t(maskSize) * maskSize;
        return { masks.begin() + k * plane, masks.begin() + (k + 1) * plane };
    }
    // Mask k at the image's size, 0 / 1 (post_process_masks: bilinear, > 0).
    std::vector<uint8_t> mask(uint32_t k) const
    {
        return maskToImage(masks.data() + size_t(k) * maskSize * maskSize, maskSize, width, height);
    }
};

// The click head's intermediates (kept when Detector::keepStages).
struct ClickStages
{
    vai::Tensor s0, s1, embed;          // TrackerNeckNet
    std::vector<float> imagePe;         // [G * G, D], host
    std::vector<float> sparse;          // [n, D], host
    vai::Tensor dense;                  // MaskEmbedNet's, with a mask prompt
    vai::Tensor queries, keys, upscaled, hyper;
    std::vector<float> masksAll, iouAll;   // the 4 tokens' masks [4, M, M] and IoU [4]
    float stability = 0.0f;             // token 0's
};


class Detector
{
public:
    ModelConfig cfg;
    vai::Dtype dtype;         // activations between nodes
    vai::Dtype weightDtype;   // weights (load-time cast of the FP32 checkpoint)
    bool keepStages = false;
    Stages stages;
    Timings timings;

private:
    vai::NeuralNetConfig netCfg_;
    std::vector<uint32_t> debugBlocks_;
    std::unique_ptr<VisionNet> vision_;
    std::unique_ptr<TextNet> text_;
    std::unique_ptr<EncoderNet> encoder_;
    std::vector<std::unique_ptr<DecoderLayerNet>> decoder_;
    std::unique_ptr<MaskNet> mask_;
    std::unique_ptr<TrackerNeckNet> trackerNeck_;
    std::unique_ptr<ClickNet> click_;
    std::unique_ptr<MaskEmbedNet> maskEmbedNet_;
    std::unique_ptr<MaskNet> clickMask_;
    std::unique_ptr<ConstNet> clickConstPe_, clickConstDense_;
    std::unique_ptr<GeometryImageNet> geoImage_;
    std::unique_ptr<GeometryNet> geometry_;

    // Host-side state
    TextScorer scorer_;
    std::vector<float> scoreText_;                // [n, D] the prompt's scoring rows (text only)
    std::vector<float> exemplars_;                // [N, 4] pixel boxes x1 y1 x2 y2
    std::vector<int> exemplarLabels_;             // [N] 1 positive, 0 negative
    bool hasGeometry_ = false, geoImageReady_ = false;
    vai::Tensor geoNormChw_, geoImagePos_, clsIn_, boxRowsIn_, roiIn_, prompt_t;
    eva::Buffer geoBound_;
    uint32_t geoBoundOffset_ = 0;
    std::vector<float> initHidden_, initBoxes_;   // [Q+1, D] presence + query_embed; [Q, 4] sigmoid(ref)
    uint32_t imageWidth_ = 0, imageHeight_ = 0;
    bool hasImage_ = false, hasPrompt_ = false;

    // The click head's host state
    bool hasClick_ = false, trackerReady_ = false;
    hf::Faults faults_;
    PromptTables prompt_;
    std::vector<float> outputTokens_;   // [6, D]: obj_score, iou, 4 mask tokens
    vai::Tensor vit_, s0_, s1_, embed_, imagePe_, noMaskDense_, tokensIn_, maskIn_;
    eva::Buffer clickBound_;
    uint32_t clickBoundOffset_ = 0;

    // Device tensors the nets hand each other, and the persistent inputs
    vai::Tensor fpn0_, fpn1_, fpn2Hwc_, text_t, memory_, memPos_, instance_, maskEmbed_;
    vai::Tensor pixelsIn_, idsIn_, posIn_, hiddenIn_, zeroRow_, zeroBias_, onehot_;
    std::vector<vai::Tensor> sineIn_, dyIn_, dxIn_;
    Outputs out_;

public:
    Detector(const ModelConfig& cfg, vai::Dtype dtype, const std::vector<uint32_t>& debugBlocks = {})
    : Detector(cfg, dtype, dtype, debugBlocks)
    {
    }

    // Mixed precision: Detector(cfg, Fp16, Fp32) keeps FP16 weights (half the memory) and
    // passes FP32 activations between nodes. Each Linear still stages its fp32 input as fp16
    // inside the GEMM (the tile kernel's rule for an fp16 weight), with FP32 accumulation.
    Detector(const ModelConfig& cfg, vai::Dtype weights, vai::Dtype activations,
             const std::vector<uint32_t>& debugBlocks = {})
    : cfg(cfg)
    , dtype(activations)
    , weightDtype(weights)
    , netCfg_{ .wDefaultDtype = weights, .oDefaultDtype = activations }
    , debugBlocks_(debugBlocks)
    {
        vision_ = std::make_unique<VisionNet>(netCfg_, cfg, debugBlocks);
        text_ = std::make_unique<TextNet>(netCfg_, cfg);
        encoder_ = std::make_unique<EncoderNet>(netCfg_, cfg);
        for (uint32_t i = 0; i < cfg.decoderLayers; ++i)
            decoder_.push_back(std::make_unique<DecoderLayerNet>(netCfg_, cfg, i + 1 == cfg.decoderLayers));
        mask_ = std::make_unique<MaskNet>(netCfg_, cfg);
        sineIn_.resize(cfg.decoderLayers);
        dyIn_.resize(cfg.decoderLayers);
        dxIn_.resize(cfg.decoderLayers);
        prepareConstants();
    }

    VisionNet& visionNet() { return *vision_; }   // for profiling tags
    ClickStages clickStages;
    bool hasClickHead() const { return hasClick_; }

    void load(const vai::Checkpoint& ckpt, const hf::Faults& faults = {})
    {
        const hf::Loader ld(ckpt, weightDtype, faults);
        hf::loadVision(*vision_, cfg, ld);
        hf::loadText(*text_, cfg, ld);
        hf::loadEncoder(*encoder_, cfg, ld);
        for (uint32_t i = 0; i < cfg.decoderLayers; ++i)
            hf::loadDecoderLayer(*decoder_[i], cfg, ld, i);

        const uint32_t D = cfg.dim, Q = cfg.queries;
        scorer_.weight = ld.floats("dot_product_scoring.text_proj.weight");
        scorer_.bias = ld.floats("dot_product_scoring.text_proj.bias");
        initHidden_ = ld.floats("detr_decoder.presence_token.weight");
        const std::vector<float> queries = ld.floats("detr_decoder.query_embed.weight");
        initHidden_.insert(initHidden_.end(), queries.begin(), queries.end());
        initBoxes_ = ld.floats("detr_decoder.reference_points.weight");
        for (float& v : initBoxes_)
            v = sigmoid(v);
        hiddenIn_ = vai::Tensor({ Q + 1, D }, dtype).setFloats(initHidden_);
        hasGeometry_ = hf::hasGeometry(ld);
        if (hasGeometry_)
        {
            geoImage_ = std::make_unique<GeometryImageNet>(netCfg_);
            geometry_ = std::make_unique<GeometryNet>(netCfg_, cfg);
            hf::loadGeometryImage(*geoImage_, ld);
            hf::loadGeometry(*geometry_, cfg, ld);
            clsIn_ = vai::Tensor({ 1, D }, dtype).setFloats(ld.floats("geometry_encoder.cls_embed.weight"));
        }
        loadClickHead(ld);
    }

    // ViT + FPN on [3, S, S] pixels (processing.h's imagePixels) of a width x height image.
    void setImage(const std::vector<float>& pixels, uint32_t width, uint32_t height)
    {
        const uint32_t S = cfg.imageSize;
        if (pixels.size() != size_t(3) * S * S)
            throw std::invalid_argument("sam3: pixels must be [3, 1008, 1008]");
        imageWidth_ = width;
        imageHeight_ = height;
        pixelsIn_ = vai::Tensor({ 3, S, S }).setFloats(pixels);
        const auto t0 = std::chrono::steady_clock::now();
        vai::TensorRefDict outs = { { "outFpn0", &fpn0_ }, { "outFpn1", &fpn1_ }, { "outFpn2Hwc", &fpn2Hwc_ } };
        if (hasClick_)
            outs.emplace("outVit", &vit_);   // the click head's neck reads it
        else if (keepStages)
            outs.emplace("outVit", &stages.vit);
        if (keepStages)
        {
            outs.emplace("outLnPre", &stages.lnPre);
            outs.emplace("outFpn2", &stages.fpn2);
            stages.blocks.clear();
            for (uint32_t i : debugBlocks_)
                stages.blocks.emplace_back(i, vai::Tensor{});
            for (auto& [i, t] : stages.blocks)
                outs.emplace("outBlock" + std::to_string(i), &t);
        }
        (*vision_)({ { "inPixels", pixelsIn_ } }, std::move(outs));
        vision_->sync();
        timings.vision = ms(t0);
        if (keepStages)
            stages.fpn0 = fpn0_, stages.fpn1 = fpn1_;
        if (keepStages && hasClick_)
            stages.vit = vit_;
        hasImage_ = true;
        trackerReady_ = false;
        geoImageReady_ = false;
    }

    void setImage(const std::string& path)
    {
        vai::utils::ImageProcessor image(path);
        const uint32_t w = image.outputWidth(), h = image.outputHeight();
        setImage(imagePixels(image, cfg.imageSize), w, h);
    }

    // A decoded image in memory (e.g. an Android bitmap through JNI): interleaved 8-bit
    // rows, channels 3 (RGB) or 4 (RGBA, alpha ignored).
    void setImage(const uint8_t* rgb, uint32_t width, uint32_t height, uint32_t channels = 3)
    {
        std::vector<uint8_t> packed;
        if (channels == 4)
        {
            packed.resize(size_t(width) * height * 3);
            for (size_t i = 0, n = size_t(width) * height; i < n; ++i)
                std::copy_n(rgb + 4 * i, 3, packed.data() + 3 * i);
            rgb = packed.data();
        }
        else if (channels != 3)
            throw std::invalid_argument("sam3: setImage takes RGB or RGBA");
        vai::utils::ImageProcessor image(rgb, width, height, 3);
        setImage(imagePixels(image, cfg.imageSize), width, height);
    }

    // CLIP on the prompt's ids (processing.h's promptIds: BOS .. EOS, no padding).
    void setPrompt(const std::vector<uint32_t>& ids)
    {
        if (ids.size() < 2 || ids.size() > cfg.maxTokens)
            throw std::invalid_argument("sam3: 2 .. 32 prompt ids");
        idsIn_ = vai::Tensor({ uint32_t(ids.size()) }).setData(ids.data());
        const auto t0 = std::chrono::steady_clock::now();
        vai::Tensor scoreText;
        vai::TensorRefDict outs = { { "outText", &text_t }, { "outScoreText", &scoreText } };
        if (keepStages)
            outs.emplace("outTextHidden", &stages.textHidden);
        (*text_)({ { "inIds", idsIn_ } }, std::move(outs));
        text_->sync();
        scoreText_ = toFloats(scoreText);
        scorer_.setPrompt(scoreText_, cfg.dim);
        timings.text = ms(t0);
        if (keepStages)
            stages.text = text_t, stages.scoreText = scoreText;
        hasPrompt_ = true;
    }

    void setPrompt(const vai::utils::Tokenizer& tokenizer, const std::string& prompt)
    {
        setPrompt(promptIds(tokenizer, prompt, cfg.maxTokens));
    }

    // Exemplar boxes for the concept prompt (PCS), kept for the next run()s: boxes [N, 4] x1, y1,
    // x2, y2 in image pixels, labels [N] 1 positive, 0 negative. They join the text prompt (with
    // no text, setPrompt "visual", as Sam3Processor does). Empty: the text alone.
    void setExemplars(const std::vector<float>& boxes, const std::vector<int>& labels)
    {
        if (boxes.size() != labels.size() * 4)
            throw std::invalid_argument("sam3: exemplars are 4 coordinates and a label each");
        for (int label : labels)
            if (label != 0 && label != 1)
                throw std::invalid_argument("sam3: an exemplar's label is 1 (positive) or 0 (negative)");
        if (!labels.empty() && !hasGeometry_)
            throw std::logic_error("sam3: this checkpoint has no geometry encoder (geometry_encoder.*)");
        exemplars_ = boxes;
        exemplarLabels_ = labels;
    }

    uint32_t exemplarCount() const { return uint32_t(exemplarLabels_.size()); }

    // Fusion, decoder, masks for the current image and prompt (and exemplars, if any).
    const Outputs& run()
    {
        if (!hasImage_ || !hasPrompt_)
            throw std::logic_error("sam3: setImage and setPrompt before run");
        const uint32_t Q = cfg.queries, G = cfg.grid(), L = cfg.decoderLayers;

        // The prompt the encoder, decoder and scoring read: the text's tokens, then the exemplars'.
        vai::Tensor prompt = text_t;
        if (exemplarLabels_.empty())
        {
            scorer_.setPrompt(scoreText_, cfg.dim);
            timings.geometry = 0;
        }
        else
            prompt = encodeExemplars();

        auto t0 = std::chrono::steady_clock::now();
        {
            vai::TensorRefDict outs = {
                { "outMemory", &memory_ }, { "outMemPos", &memPos_ }, { "outInstance", &instance_ }
            };
            vai::Tensor semantic;
            outs.emplace("outSemantic", &semantic);
            if (keepStages)
            {
                outs.emplace("outEnc0", &stages.enc0);
                outs.emplace("outMaskEnc", &stages.maskEnc);
                outs.emplace("outPixelEmbed", &stages.pixelEmbed);
            }
            (*encoder_)(
                { { "inFpn2", fpn2Hwc_ },
                  { "inPos", posIn_ },
                  { "inText", prompt },
                  { "inFpn1", fpn1_ },
                  { "inFpn0", fpn0_ } },
                std::move(outs));
            encoder_->sync();
            stages.semantic = semantic;
            if (keepStages)
                stages.memory = memory_, stages.instance = instance_;
        }
        timings.encoder = ms(t0);

        t0 = std::chrono::steady_clock::now();
        std::vector<float> boxes = initBoxes_, dy, dx;
        if (keepStages)
        {
            stages.decHidden.assign(L, {});
            stages.decBoxesIn.clear();
            stages.decBoxes.clear();
            stages.decPresence.clear();
        }
        vai::Tensor hidden = hiddenIn_, projQueries;
        for (uint32_t i = 0; i < L; ++i)
        {
            auto& net = *decoder_[i];
            if (keepStages)
                stages.decBoxesIn.push_back(boxes);
            rpbDeltas(boxes, G, dy, dx);
            setHost(sineIn_[i], { Q, 2 * cfg.dim }, boxSine(boxes, cfg.dim / 2));
            setHost(dyIn_[i], { Q * G, 2 }, dy);
            setHost(dxIn_[i], { Q * G, 2 }, dx);

            vai::Tensor next, delta, presence;
            vai::TensorRefDict outs = { { "outHidden", &next }, { "outDelta", &delta }, { "outPresence", &presence } };
            const bool last = i + 1 == L;
            if (last)
            {
                outs.emplace("outProjQueries", &projQueries);
                outs.emplace("outMaskEmbed", &maskEmbed_);
            }
            if (keepStages && i == 0)
                outs.emplace("outQueryPos", &stages.queryPos0);
            if (keepStages && last)
                outs.emplace("outNormed", &stages.normed);
            net({ { "inHidden", hidden },
                  { "inSine", sineIn_[i] },
                  { "inDy", dyIn_[i] },
                  { "inDx", dxIn_[i] },
                  { "inZeroRow", zeroRow_ },
                  { "inZeroBias", zeroBias_ },
                  { "inOnehot", onehot_ },
                  { "inText", prompt },
                  { "inMemory", memory_ },
                  { "inMemPos", memPos_ } },
                std::move(outs));
            net.sync();
            refineBoxes(boxes, toFloats(delta));
            const float p = std::clamp(toFloats(presence)[0], -10.0f, 10.0f);
            if (keepStages)
            {
                stages.decHidden[i] = next;
                stages.decBoxes.push_back(boxes);
                stages.decPresence.push_back(p);
            }
            if (last)
                out_.presence = p;
            hidden = next;
        }
        out_.logits = scorer_.logits(toFloats(projQueries));
        out_.boxes = cxcywhToXyxy(boxes);
        timings.decoder = ms(t0);

        t0 = std::chrono::steady_clock::now();
        if (!maskBound_)
        {
            mask_->bind(instance_);
            maskBound_ = true;
        }
        vai::Tensor masks;
        (*mask_)({ { "inMaskEmbed", maskEmbed_ } }, { { "outMasks", &masks } });
        mask_->sync();
        out_.masks = toFloats(masks);
        out_.maskSize = cfg.maskSize();
        timings.masks = ms(t0);
        return out_;
    }

    const Outputs& outputs() const { return out_; }

    // post_process_instance_segmentation on the last run.
    // One prompt on the current image (setImage first; its ViT + FPN stay cached): CLIP,
    // fusion, decoder, masks, and every query's score, pixel box and mask logits.
    Segmentation segment(const vai::utils::Tokenizer& tokenizer, const std::string& prompt)
    {
        return segment(tokenizer, prompt, {}, {});
    }

    // The same with exemplar boxes (setExemplars' boxes and labels), with the text or alone
    // (text "": the box-only prompt, read as "visual"). No boxes: the text alone.
    Segmentation segment(const vai::utils::Tokenizer& tokenizer, const std::string& prompt,
                         const std::vector<float>& boxes, const std::vector<int>& labels)
    {
        if (prompt.empty() && labels.empty())
            throw std::invalid_argument("sam3: a concept prompt needs text, exemplar boxes or both");
        setExemplars(boxes, labels);
        setPrompt(tokenizer, prompt.empty() ? std::string(kVisualPrompt) : prompt);
        const Outputs& o = run();
        Segmentation seg;
        seg.presence = sigmoid(o.presence);
        seg.maskSize = o.maskSize;
        seg.masks = o.masks;
        seg.scores.resize(o.logits.size());
        seg.boxes.resize(o.boxes.size());
        for (size_t q = 0; q < o.logits.size(); ++q)
        {
            seg.scores[q] = sigmoid(o.logits[q]) * seg.presence;
            for (int j = 0; j < 4; ++j)
                seg.boxes[q * 4 + j] = o.boxes[q * 4 + j] * float(j % 2 == 0 ? imageWidth_ : imageHeight_);
        }
        return seg;
    }

    // A click on the current image (setImage first; its ViT stays cached, and the click head's
    // neck runs once per image, at the first click or at prepareClicks()). points [n, 2]: x, y
    // in image pixels; labels [n]: 1 positive (a tap), 0 negative (a long-press); box: x1, y1,
    // x2, y2 in image pixels (a drag) or nullptr; multimask: 3 masks (an ambiguous single
    // click) or 1; maskInput: a previous click's logits(k) [288 * 288] to refine, or nullptr.
    Click click(const std::vector<float>& points, const std::vector<int>& labels, const float* box,
                bool multimask, const std::vector<float>* maskInput = nullptr)
    {
        if (!hasImage_)
            throw std::logic_error("sam3: setImage before click");
        if (!hasClick_)
            throw std::logic_error("sam3: this checkpoint has no click head (tracker_model.*)");
        prepareClicks();
        const uint32_t D = cfg.fpnDim, M = cfg.maskSize(), T = cfg.maskTokens;
        const size_t plane = size_t(M) * M;
        const auto t0 = std::chrono::steady_clock::now();

        std::vector<float> tokens = outputTokens_;
        const std::vector<float> sparse =
            sparseEmbeddings(prompt_, points, labels, box, imageWidth_, imageHeight_, cfg.imageSize, faults_.swapXY);
        tokens.insert(tokens.end(), sparse.begin(), sparse.end());
        const uint32_t N = uint32_t(tokens.size() / D);
        if (!tokensIn_.validShape() || tokensIn_.shape()[0] != N)
            tokensIn_ = vai::Tensor({ N, D }, dtype);
        tokensIn_.setFloats(tokens);

        // A net writes its outputs into the tensors it is handed: never hand it a constant.
        vai::Tensor maskDense;
        if (maskInput)
        {
            if (maskInput->size() != plane)
                throw std::invalid_argument("sam3: maskInput is one 288 x 288 plane of logits");
            if (!maskIn_.validShape())
                maskIn_ = vai::Tensor({ M, M }, dtype);
            maskIn_.setFloats(*maskInput);
            (*maskEmbedNet_)({ { "inMask", maskIn_ } }, { { "outDense", &maskDense } });
            maskEmbedNet_->sync();
        }

        vai::Tensor upscaled, hyper, iouT, objT;
        vai::TensorRefDict outs = {
            { "outUpscaled", &upscaled }, { "outHyper", &hyper }, { "outIou", &iouT }, { "outObj", &objT }
        };
        if (keepStages)
        {
            outs.emplace("outQueries", &clickStages.queries);
            outs.emplace("outKeys", &clickStages.keys);
        }
        (*click_)({ { "inTokens", tokensIn_ },
                    { "inImage", embed_ },
                    { "inDense", maskInput ? maskDense : noMaskDense_ },
                    { "inPe", imagePe_ },
                    { "inS0", s0_ },
                    { "inS1", s1_ } },
                  std::move(outs));
        click_->sync();
        // The mask product reads outUpscaled as its weight: rebind if a re-recording moved it.
        if (upscaled.buffer().buffer != clickBound_ || upscaled.baseOffset() != clickBoundOffset_)
        {
            clickMask_->bind(upscaled);
            clickMask_->invalidateCommandBuffer();
            clickBound_ = upscaled.buffer().buffer;
            clickBoundOffset_ = upscaled.baseOffset();
        }
        vai::Tensor masksT;
        (*clickMask_)({ { "inMaskEmbed", hyper } }, { { "outMasks", &masksT } });
        clickMask_->sync();

        const std::vector<float> all = toFloats(masksT), iouLogits = toFloats(iouT);
        std::vector<float> iou(T);
        for (uint32_t k = 0; k < T; ++k)
            iou[k] = sigmoid(iouLogits[k]);
        Click c{ .objectScore = toFloats(objT)[0], .maskSize = M, .width = imageWidth_, .height = imageHeight_ };
        auto take = [&](uint32_t k) {
            c.masks.insert(c.masks.end(), all.begin() + k * plane, all.begin() + (k + 1) * plane);
            c.iou.push_back(iou[k]);
            c.tokens.push_back(k);
        };
        const float stability = stabilityScore(all.data(), plane);
        if (multimask)
            for (uint32_t k = 1; k < T; ++k)
                take(k);
        else if (stability >= kStabilityThreshold)
            take(0);
        else   // dynamic_multimask_via_stability: the best multimask output by predicted IoU
            take(uint32_t(std::max_element(iou.begin() + 1, iou.end()) - iou.begin()));
        timings.click = ms(t0);
        if (keepStages)
        {
            clickStages.sparse = sparse;
            clickStages.dense = maskDense;
            clickStages.upscaled = upscaled;
            clickStages.hyper = hyper;
            clickStages.masksAll = all;
            clickStages.iouAll = iou;
            clickStages.stability = stability;
        }
        return c;
    }

    // The click head's neck on the cached ViT (what the first click after setImage runs).
    void prepareClicks()
    {
        if (trackerReady_)
            return;
        if (!hasImage_ || !hasClick_)
            throw std::logic_error("sam3: prepareClicks needs an image and the click head");
        const auto t0 = std::chrono::steady_clock::now();
        (*trackerNeck_)({ { "inVit", vit_ } }, { { "outS0", &s0_ }, { "outS1", &s1_ }, { "outEmbed", &embed_ } });
        trackerNeck_->sync();
        timings.trackerNeck = ms(t0);
        if (keepStages)
            clickStages.s0 = s0_, clickStages.s1 = s1_, clickStages.embed = embed_;
        trackerReady_ = true;
    }

    static constexpr float kStabilityThreshold = 0.98f;   // dynamic_multimask_stability_thresh
    static constexpr const char* kVisualPrompt = "visual";  // Sam3Processor's text for a box-only prompt
    bool hasGeometry() const { return hasGeometry_; }

    Detections results(float threshold = 0.5f, float maskThreshold = 0.5f) const
    {
        return postProcess(
            out_.logits, out_.presence, out_.boxes, out_.masks, out_.maskSize, out_.maskSize, imageWidth_,
            imageHeight_, threshold, maskThreshold);
    }

    vai::Tensor semantic() const { return stages.semantic; }

private:
    bool maskBound_ = false;

    // A host input whose row count follows the prompt: a new tensor when the shape changes.
    static void setRows(vai::Tensor& t, const std::vector<uint32_t>& shape, const std::vector<float>& values)
    {
        if (!t.validShape() || t.shape() != shape)
            t = vai::Tensor(shape, vai::Dtype::Fp32);
        t.setFloats(values);
    }

    // The geometry encoder on the current exemplars: the joined prompt [n + N + 1, D], and the
    // scorer set on the joined prompt's scoring rows (mean over text and geometry).
    vai::Tensor encodeExemplars()
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (!geoImageReady_)
        {
            (*geoImage_)({ { "inFpn2", fpn2Hwc_ }, { "inPos", posIn_ } },
                         { { "outNormChw", &geoNormChw_ }, { "outImagePos", &geoImagePos_ } });
            geoImage_->sync();
            geoImageReady_ = true;
        }
        // The ROI product reads outNormChw as its weight: rebind if a re-recording moved it.
        if (geoNormChw_.buffer().buffer != geoBound_ || geoNormChw_.baseOffset() != geoBoundOffset_)
        {
            geometry_->bind(geoNormChw_);
            geometry_->invalidateCommandBuffer();
            geoBound_ = geoNormChw_.buffer().buffer;
            geoBoundOffset_ = geoNormChw_.baseOffset();
        }
        const uint32_t N = exemplarCount(), R = cfg.roiSize;
        const std::vector<float> boxes = exemplarCxcywh(exemplars_, imageWidth_, imageHeight_);
        setRows(boxRowsIn_, { N, cfg.boxFeatures() }, exemplarRows(boxes, exemplarLabels_, cfg.dim));
        setRows(roiIn_, { N * R * R, cfg.tokens() }, roiAlignWeights(boxes, cfg.grid(), R));

        vai::Tensor geo, scoreGeo;
        vai::TensorRefDict outs = { { "outPrompt", &prompt_t }, { "outScoreGeo", &scoreGeo } };
        if (keepStages)
        {
            outs.emplace("outGeo", &stages.geoFeats);
            outs.emplace("outRoi", &stages.geoRoi);
        }
        (*geometry_)({ { "inBoxRows", boxRowsIn_ },
                       { "inRoi", roiIn_ },
                       { "inCls", clsIn_ },
                       { "inImage", fpn2Hwc_ },
                       { "inImagePos", geoImagePos_ },
                       { "inText", text_t } },
                     std::move(outs));
        geometry_->sync();
        std::vector<float> scoreRows = scoreText_;
        const std::vector<float> g = toFloats(scoreGeo);
        scoreRows.insert(scoreRows.end(), g.begin(), g.end());
        scorer_.setPrompt(scoreRows, cfg.dim);
        timings.geometry = ms(t0);
        if (keepStages)
        {
            stages.exemplarBoxes = boxes;
            stages.prompt = prompt_t;
        }
        return prompt_t;
    }

    // The click head, if the checkpoint carries it (facebook/sam3's tracker_* keys).
    void loadClickHead(const hf::Loader& detector)
    {
        const hf::Loader ld = detector.unprefixed();
        hasClick_ = ld.contains("tracker_model.mask_decoder.iou_token.weight");
        if (!hasClick_)
            return;
        faults_ = ld.faults;
        trackerNeck_ = std::make_unique<TrackerNeckNet>(netCfg_, cfg);
        click_ = std::make_unique<ClickNet>(netCfg_, cfg);
        maskEmbedNet_ = std::make_unique<MaskEmbedNet>(netCfg_, cfg);
        clickMask_ = std::make_unique<MaskNet>(netCfg_, cfg, cfg.fpnDim / 8);
        hf::loadTrackerNeck(*trackerNeck_, cfg, ld);
        hf::loadClick(*click_, cfg, ld);
        hf::loadMaskEmbed(*maskEmbedNet_, ld);

        const uint32_t D = cfg.fpnDim, G = cfg.grid();
        const std::string pe = "tracker_model.prompt_encoder.";
        prompt_.D = D;
        prompt_.F = D / 2;
        prompt_.gaussian = ld.floats(pe + "shared_embedding.positional_embedding");
        if (ld.faults.peScale)
            for (float& v : prompt_.gaussian)
                v *= 2.0f;
        prompt_.pointEmbed = ld.floats(pe + "point_embed.weight");
        prompt_.notAPoint = ld.floats(pe + "not_a_point_embed.weight");
        // The image-wide encoding: HF's shared_image_embedding, tied to the prompt encoder's matrix.
        std::vector<float> imageGaussian = ld.floats("tracker_model.shared_image_embedding.positional_embedding");
        if (ld.faults.imagePe)
            imageGaussian = ld.floats("sam31_unused.image_pe_layer.positional_encoding_gaussian_matrix");
        if (ld.faults.peScale)
            for (float& v : imageGaussian)
                v *= 2.0f;
        clickStages.imagePe = imageWidePe(imageGaussian, D / 2, G);
        clickConstPe_ = std::make_unique<ConstNet>(netCfg_);
        clickConstDense_ = std::make_unique<ConstNet>(netCfg_);
        imagePe_ = (*clickConstPe_)(vai::Tensor({ G * G, D }, dtype).setFloats(clickStages.imagePe));
        std::vector<float> noMask = ld.floats(pe + "no_mask_embed.weight"), dense;
        dense.reserve(size_t(G) * G * D);
        for (uint32_t t = 0; t < G * G; ++t)
            dense.insert(dense.end(), noMask.begin(), noMask.end());
        noMaskDense_ = (*clickConstDense_)(vai::Tensor({ G * G, D }, dtype).setFloats(std::move(dense)));
        const std::string md = "tracker_model.mask_decoder.";
        outputTokens_ = ld.floats(md + "obj_score_token.weight");
        for (const char* k : { "iou_token.weight", "mask_tokens.weight" })
        {
            const std::vector<float> t = ld.floats(md + k);
            outputTokens_.insert(outputTokens_.end(), t.begin(), t.end());
        }
    }

    static double ms(std::chrono::steady_clock::time_point t0)
    {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // A persistent host input: the same tensor (and so the same device buffer, no
    // re-recording) with new values.
    void setHost(vai::Tensor& t, const std::vector<uint32_t>& shape, const std::vector<float>& values)
    {
        if (!t.validShape())
            t = vai::Tensor(shape, vai::Dtype::Fp32);
        t.setFloats(values);
    }

    void prepareConstants()
    {
        const uint32_t D = cfg.dim, H = cfg.heads, G = cfg.grid(), T = cfg.tokens();
        stages.posHwc = fpnPositionHwc(G, G, cfg.fpnDim / 2);
        posIn_ = vai::Tensor({ T, cfg.fpnDim }, dtype).setFloats(stages.posHwc);
        zeroRow_ = vai::Tensor({ 1, D }, dtype).setFloats(std::vector<float>(D, 0.0f));
        zeroBias_ = vai::Tensor({ H, 1, 2 * G }, dtype).setFloats(std::vector<float>(size_t(H) * 2 * G, 0.0f));
        std::vector<float> onehot(size_t(H) * T * 2 * G, 0.0f);
        for (uint32_t h = 0; h < H; ++h)
            for (uint32_t k = 0; k < T; ++k)
            {
                float* row = onehot.data() + (size_t(h) * T + k) * 2 * G;
                row[k / G] = 1.0f;
                row[G + k % G] = 1.0f;
            }
        onehot_ = vai::Tensor({ H, T, 2 * G }, dtype).setFloats(std::move(onehot));
    }
};

}   // namespace model::experimental::sam3

#endif   // EXPERIMENTAL_SAM3_SAM3_H
