/*=============================================================================
  Written by   (contributor)
  Header       The voice tab's speaker embeddings for diarization: CAM++
               (models/experimental/campplus) over one finished speech
               segment, its 192-value embedding out. The filterbank runs on
               the CPU; the network on vAi (the engine thread calls it), or,
               the fallback, on the CPU (cpu-net.h, FP32, any one thread).
=============================================================================*/

#ifndef VAI_APP_SPEAKER_ENGINE_H
#define VAI_APP_SPEAKER_ENGINE_H

#include <memory>
#include <string>
#include <vector>

namespace vai_app {

class SpeakerEngine
{
public:
    virtual ~SpeakerEngine() = default;
    // samples: 16 kHz mono in [-1, 1], at least 0.05 s. Returns the embedding (192 values, not normalized).
    virtual std::vector<float> embed(const float* samples, size_t count) = 0;
    double loadMs = 0;
    double lastMs = 0;   // the last embed(), filterbank and network
};

// modelDir: model.safetensors from campplus-weights-convertor.py (or the app's CampplusPt).
// gpu: vAi, fp16 its FP16 weights and activations (the phone), else FP32; !gpu: the CPU
// fallback (FP32, fp16 ignored). Throws std::runtime_error.
std::unique_ptr<SpeakerEngine> createSpeakerEngine(const std::string& modelDir, bool gpu, bool fp16);

}   // namespace vai_app

#endif   // VAI_APP_SPEAKER_ENGINE_H
