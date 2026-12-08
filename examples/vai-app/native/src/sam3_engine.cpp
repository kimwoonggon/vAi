/*=============================================================================
  Written by   (contributor)
  Source       sam3_engine.h on sam3::Detector (models/experimental/sam3/sam3.h).
=============================================================================*/

#include "sam3_engine.h"

#include "models/experimental/sam3/sam3.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace vai_app {

namespace {

namespace sam3 = model::experimental::sam3;

double msFrom(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

class Sam3EngineImpl final : public Sam3Engine
{
public:
    Sam3EngineImpl(const std::string& dir, bool fp16, const ProgressFn& progress, const std::atomic<bool>& cancel)
    : tokenizer_((std::filesystem::path(dir) / "tokenizer.json").string())
    , detector_(sam3::ModelConfig::sam3(), fp16 ? vai::Dtype::Fp16 : vai::Dtype::Fp32)
    {
        if (cancel)
            throw Cancelled();
        if (progress)
            progress("weights");
        detector_.load(vai::Checkpoint(dir));
        if (cancel)
            throw Cancelled();
    }

    void setImage(const uint8_t* rgba, uint32_t width, uint32_t height) override
    {
        const auto t0 = std::chrono::steady_clock::now();
        detector_.setImage(rgba, width, height, 4);
        imageMs = msFrom(t0);
    }

    void setImageStaged(const uint8_t* rgba, uint32_t width, uint32_t height,
                        const std::function<void(const std::string&)>& onStage) override
    {
        // Detector::setImage(rgb, w, h, 4) split at its seam: the packing and resize it does,
        // then its pixel overload (the ViT + FPN graph). Nothing about the math changes.
        const auto t0 = std::chrono::steady_clock::now();
        if (onStage)
            onStage("resize");
        std::vector<uint8_t> rgb(size_t(width) * height * 3);
        for (size_t i = 0, n = size_t(width) * height; i < n; ++i)
            std::copy_n(rgba + 4 * i, 3, rgb.data() + 3 * i);
        vai::utils::ImageProcessor image(rgb.data(), width, height, 3);
        std::vector<float> pixels = sam3::imagePixels(image, detector_.cfg.imageSize);
        prepMs = msFrom(t0);
        if (onStage)
            onStage("vit_fpn");
        const auto t1 = std::chrono::steady_clock::now();
        detector_.setImage(pixels, width, height);
        visionMs = msFrom(t1);
        imageMs = msFrom(t0);
    }

    void setImageFile(const std::string& path) override
    {
        const auto t0 = std::chrono::steady_clock::now();
        detector_.setImage(path);
        imageMs = msFrom(t0);
    }

    Sam3Result segment(const std::string& prompt, float floor) override { return segment(prompt, {}, {}, floor); }

    Sam3Result segment(const std::string& prompt, const std::vector<float>& boxes, const std::vector<int>& labels,
                       float floor) override
    {
        const auto t0 = std::chrono::steady_clock::now();
        const sam3::Segmentation seg = detector_.segment(tokenizer_, prompt, boxes, labels);
        Sam3Result r;
        r.presence = seg.presence;
        r.maskSize = seg.maskSize;
        const size_t plane = size_t(seg.maskSize) * seg.maskSize;
        std::vector<uint32_t> order;
        for (uint32_t q = 0; q < seg.scores.size(); ++q)
            if (seg.scores[q] >= floor)
                order.push_back(q);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return seg.scores[a] > seg.scores[b]; });
        r.masks.resize(order.size() * plane);
        for (size_t i = 0; i < order.size(); ++i)
        {
            const uint32_t q = order[i];
            Sam3Instance inst{ .query = q, .score = seg.scores[q] };
            std::copy_n(seg.boxes.data() + size_t(q) * 4, 4, inst.box);
            r.instances.push_back(inst);
            const float* logits = seg.masks.data() + q * plane;
            float* prob = r.masks.data() + i * plane;
            for (size_t k = 0; k < plane; ++k)
                prob[k] = 1.0f / (1.0f + std::exp(-logits[k]));   // sam3::postProcess's sigmoid
        }
        r.promptMs = msFrom(t0);
        return r;
    }

    Sam3Click click(const std::vector<float>& points, const std::vector<int>& labels, const float* box,
                    bool multimask, const std::vector<float>* maskInput) override
    {
        const auto t0 = std::chrono::steady_clock::now();
        const sam3::Click c = detector_.click(points, labels, box, multimask, maskInput);
        Sam3Click r;
        r.maskSize = c.maskSize;
        r.objectScore = c.objectScore;
        r.iou = c.iou;
        r.logits = c.masks;
        r.ms = msFrom(t0);
        return r;
    }

    bool hasClickHead() const override { return detector_.hasClickHead(); }
    bool hasExemplars() const override { return detector_.hasGeometry(); }

private:
    vai::utils::Tokenizer tokenizer_;
    sam3::Detector detector_;
};

}   // namespace

std::unique_ptr<Sam3Engine> createSam3Engine(const std::string& modelDir, bool fp16, const ProgressFn& progress,
                                             const std::atomic<bool>& cancel)
{
    namespace fs = std::filesystem;
    for (const char* need : { "model.safetensors", "tokenizer.json" })
        if (!fs::exists(fs::path(modelDir) / need))
            throw std::runtime_error("SAM 3.1: " + std::string(need) + " missing in " + modelDir +
                                     " (run the prepare step: prepare-assets.py)");
    const auto t0 = std::chrono::steady_clock::now();
    auto engine = std::make_unique<Sam3EngineImpl>(modelDir, fp16, progress, cancel);
    engine->loadMs = msFrom(t0);
    return engine;
}

}   // namespace vai_app
