/*=============================================================================
  Written by   (contributor)
  Source       vad_engine.h on silerovad::StreamingVad with a VaiScorer or a
               CpuScorer, loaded the way the port's demo.cpp loads them.
=============================================================================*/

#include "vad_engine.h"

#include "models/experimental/silerovad/cpu-net.h"
#include "models/experimental/silerovad/net.h"
#include "models/experimental/silerovad/silero-weights.h"
#include "models/experimental/silerovad/streaming.h"

#include <array>
#include <chrono>

namespace vai_app {

namespace {

namespace silerovad = model::experimental::silerovad;

class VadEngineImpl final : public VadEngine
{
    std::unique_ptr<silerovad::Net> net_;
    std::unique_ptr<silerovad::CpuNet> cpu_;
    std::unique_ptr<silerovad::FrameScorer> scorer_;
    std::unique_ptr<silerovad::StreamingVad> vad_;

public:
    VadEngineImpl(const std::string& dir, bool gpu)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const vai::Checkpoint ckpt(dir);
        if (gpu)
        {
            net_ = std::make_unique<silerovad::Net>(
                vai::NeuralNetConfig{ .wDefaultDtype = vai::Dtype::Fp32, .oDefaultDtype = vai::Dtype::Fp32 });
            silerovad::silero::loadWeights(*net_, ckpt);
            scorer_ = std::make_unique<silerovad::VaiScorer>(*net_);
        }
        else
        {
            cpu_ = std::make_unique<silerovad::CpuNet>(ckpt);
            scorer_ = std::make_unique<silerovad::CpuScorer>(*cpu_);
        }
        vad_ = std::make_unique<silerovad::StreamingVad>(*scorer_);
        // Warm-up (pipelines, buffers), as the demo does, then a clean state.
        std::array<float, silerovad::ModelConfig::windowSamples> silence{};
        for (int i = 0; i < 3; ++i)
            scorer_->score(silence.data());
        vad_->reset();
        loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    float probability(const float* frame) override
    {
        vad_->push(frame, silerovad::ModelConfig::frameSamples);
        return vad_->probability();
    }

    void reset() override { vad_->reset(); }
};

}   // namespace

std::unique_ptr<VadEngine> createVadEngine(const std::string& modelDir, bool gpu)
{
    return std::make_unique<VadEngineImpl>(modelDir, gpu);
}

}   // namespace vai_app
