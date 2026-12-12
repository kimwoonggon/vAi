/*=============================================================================
  Written by   (contributor)
  Source       speaker_engine.h on campplus::Net, loaded the way the port's
               demo.cpp loads it.
=============================================================================*/

#include "speaker_engine.h"

#include "models/experimental/campplus/campplus-weights.h"
#include "models/experimental/campplus/net.h"
#include "models/experimental/campplus/processing.h"

#include <chrono>
#include <stdexcept>

namespace vai_app {

namespace {

namespace campplus = model::experimental::campplus;

double msSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

class SpeakerEngineImpl final : public SpeakerEngine
{
    std::unique_ptr<campplus::Net> net_;

public:
    SpeakerEngineImpl(const std::string& dir, bool fp16)
    {
        const auto t0 = std::chrono::steady_clock::now();
        const vai::Dtype dt = fp16 ? vai::Dtype::Fp16 : vai::Dtype::Fp32;
        net_ = std::make_unique<campplus::Net>(vai::NeuralNetConfig{ .wDefaultDtype = dt, .oDefaultDtype = dt });
        campplus::loadWeights(*net_, vai::Checkpoint(dir));
        loadMs = msSince(t0);
    }

    std::vector<float> embed(const float* samples, size_t count) override
    {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t frames = campplus::fbankFrames(count);
        if (frames < 3)
            throw std::invalid_argument("speaker embed: under 3 filterbank frames (40 ms)");
        std::vector<float> f = campplus::fbank(samples, count);
        const vai::Tensor in =
            vai::Tensor({ 1, campplus::ModelConfig::bins, frames }, vai::Dtype::Fp32).setFloats(std::move(f));
        vai::Tensor out;
        net_->forward(in, &out);
        std::vector<float> e = campplus::toFloats(out);
        lastMs = msSince(t0);
        return e;
    }
};

}   // namespace

std::unique_ptr<SpeakerEngine> createSpeakerEngine(const std::string& modelDir, bool fp16)
{
    return std::make_unique<SpeakerEngineImpl>(modelDir, fp16);
}

}   // namespace vai_app
