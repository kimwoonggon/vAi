/*=============================================================================
  Written by   (contributor)
  Header       The voice tab's VAD: Silero VAD (models/experimental/silerovad)
               one 512-sample frame at a time, its speech probability out.
               The 64-sample context and the LSTM state are kept between
               frames by the port's StreamingVad; the app cuts segments
               itself (its Segmenter is the twin of the port's). Two
               backends, the same network: vAi on the GPU, or cpu-net.h.
=============================================================================*/

#ifndef VAI_APP_VAD_ENGINE_H
#define VAI_APP_VAD_ENGINE_H

#include <memory>
#include <string>

namespace vai_app {

class VadEngine
{
public:
    virtual ~VadEngine() = default;
    // 512 samples, 16 kHz mono in [-1, 1] (a short last frame zero padded)
    virtual float probability(const float* frame) = 0;
    virtual void reset() = 0;
    double loadMs = 0;
};

// modelDir: model.safetensors from silero-weights-convertor.py (or the app's twin of it).
// gpu: vAi FP32 (the parity-checked path); false: the CPU fallback. Throws std::runtime_error.
std::unique_ptr<VadEngine> createVadEngine(const std::string& modelDir, bool gpu);

}   // namespace vai_app

#endif   // VAI_APP_VAD_ENGINE_H
