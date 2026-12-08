/*=============================================================================
  Written by   (contributor)
  Header       The Vision tab's engine: SAM 3.1's image detector
               (models/experimental/sam3, sam3::Detector) behind what the app
               needs:
                 load        the converted checkpoint folder (prepare-assets.py:
                             model.safetensors + tokenizer.json), FP16 default
                 setImage    RGBA pixels; ViT + FPN run once and stay cached,
                             so another prompt on the same image skips them
                 segment     one text prompt: every query scoring at least
                             `floor`, with its pixel box and its 288 x 288
                             mask as probabilities (sigmoid of the logits).
                             The app's confidence / mask-threshold sliders then
                             filter on the host without running the model again
                             (sam3::postProcess's rule: score > t, bilinear on
                             probabilities, > mask threshold).
                             With exemplar boxes (positive: "more like this",
                             negative: "not this"), with the text or alone (an
                             empty text reads "visual", as Sam3Processor sets it):
                             the same concept search, conditioned on the boxes
                             (Sam3Model's geometry encoder).
                 click       points (tap = positive, long-press = negative) and /
                             or a box on the same cached image: the interactive
                             head (Detector::click). K masks (3 multimask, else
                             1) as 288 x 288 logits with their predicted IoU; a
                             previous mask's logits refine the next click.
=============================================================================*/

#ifndef VAI_APP_SAM3_ENGINE_H
#define VAI_APP_SAM3_ENGINE_H

#include "text_engines.h"   // ProgressFn, Cancelled

#include <atomic>
#include <functional>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vai_app {

struct Sam3Instance
{
    uint32_t query = 0;
    float score = 0;       // sigmoid(logit) x sigmoid(presence)
    float box[4] = {};     // x0, y0, x1, y1 in image pixels
};

struct Sam3Result
{
    float presence = 0;                  // sigmoid(presence logit)
    uint32_t maskSize = 0;               // 288
    std::vector<Sam3Instance> instances; // score >= floor, highest first
    std::vector<float> masks;            // [n, maskSize, maskSize] probabilities
    double promptMs = 0;                 // CLIP + encoder + decoder + masks
};

struct Sam3Click
{
    uint32_t maskSize = 0;          // 288
    float objectScore = 0;          // logit, > 0: an object
    std::vector<float> iou;         // [K] predicted IoU
    std::vector<float> logits;      // [K, maskSize, maskSize]
    double ms = 0;                  // the call (the neck too at the image's first click)
};

class Sam3Engine
{
public:
    virtual ~Sam3Engine() = default;

    // width x height RGBA (alpha ignored). Runs the ViT + FPN (the slow half).
    virtual void setImage(const uint8_t* rgba, uint32_t width, uint32_t height) = 0;
    // The same, in its two stages, each announced before it starts ("resize": RGB to the
    // 1008 x 1008 [-1, 1] input on the CPU; "vit_fpn": the ViT and the FPN, one GPU
    // submission) and timed into prepMs / visionMs. Same pixels, same graph as setImage.
    virtual void setImageStaged(const uint8_t* rgba, uint32_t width, uint32_t height,
                                const std::function<void(const std::string&)>& onStage) = 0;
    virtual void setImageFile(const std::string& path) = 0;   // decoded by vAi (tools, tests)
    virtual Sam3Result segment(const std::string& prompt, float floor) = 0;
    // The concept with exemplar boxes: boxes [x0, y0, x1, y1, ...] image pixels, labels [n]
    // (1 positive, 0 negative). prompt may be empty when boxes are given; no boxes: segment().
    virtual Sam3Result segment(const std::string& prompt, const std::vector<float>& boxes,
                               const std::vector<int>& labels, float floor) = 0;
    virtual bool hasExemplars() const = 0;   // the checkpoint carries the geometry encoder
    // points [x0, y0, x1, y1, ...] image pixels, labels [n] (1 positive, 0 negative); box
    // x0, y0, x1, y1 or nullptr; maskInput: a previous click's logits (one plane) or nullptr.
    virtual Sam3Click click(const std::vector<float>& points, const std::vector<int>& labels, const float* box,
                            bool multimask, const std::vector<float>* maskInput) = 0;
    virtual bool hasClickHead() const = 0;

    double loadMs = 0;
    double imageMs = 0;   // the last setImage
    double prepMs = 0;    // the last setImageStaged: resize + normalise (CPU)
    double visionMs = 0;  // the last setImageStaged: ViT + FPN (GPU, waited for)
};

// modelDir: model.safetensors (FP32, remapped by prepare-assets.py) and tokenizer.json.
// fp16: FP16 weights and activations (the default); false: FP32. Throws std::runtime_error.
std::unique_ptr<Sam3Engine> createSam3Engine(const std::string& modelDir, bool fp16, const ProgressFn& progress,
                                             const std::atomic<bool>& cancel);

}   // namespace vai_app

#endif   // VAI_APP_SAM3_ENGINE_H
