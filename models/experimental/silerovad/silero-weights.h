/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/silerovad/silero/model.safetensors, which
               silero-weights-convertor.py copies out of the official
               silero_vad.onnx (snakers4/silero-vad, MIT, revision
               1e261b036686cd0017d500ee96acd1c4ba572a9d): the 16 kHz branch's
               weights, FP32, under their PyTorch names. Nothing is fused or
               reordered there; the loader below only reshapes.
=============================================================================*/

#ifndef EXPERIMENTAL_SILEROVAD_SILERO_WEIGHTS_H
#define EXPERIMENTAL_SILEROVAD_SILERO_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <string>


namespace model::experimental::silerovad::silero {

inline const std::string kCheckpointDir = VAI_DATA_DIR "/ckpts/silerovad/silero";

inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    const vai::Dtype wDt = net.config().wDefaultDtype;
    using Cfg = ModelConfig;

    // [258, 1, 256]: rows 0 .. 128 the cos kernels (real parts), 129 .. 257 the sin ones.
    net.stft["weight"] = vai::Tensor(ckpt["stft.forward_basis_buffer"], wDt);

    vai::node::Conv1d* blocks[] = { &net.enc0, &net.enc1, &net.enc2, &net.enc3 };
    for (size_t i = 0; i < 4; ++i)
    {
        const std::string prefix = "encoder." + std::to_string(i) + ".reparam_conv.";
        (*blocks[i])["weight"] = vai::Tensor(ckpt[prefix + "weight"], wDt);
        (*blocks[i])["bias"] = vai::Tensor(ckpt[prefix + "bias"], wDt);
    }

    // PyTorch's LSTMCell: gate rows i, f, g, o, as the Lstm node takes them.
    for (const char* name : { "weight_ih", "weight_hh", "bias_ih", "bias_hh" })
        net.lstm[name] = vai::Tensor(ckpt[std::string("decoder.rnn.") + name], wDt);

    // The 1x1 convolution [1, 128, 1] is a [1, 128] projection.
    net.head["weight"] = vai::Tensor(ckpt["decoder.decoder.2.weight"], wDt).reshape({ 1, Cfg::hidden });
    net.head["bias"] = vai::Tensor(ckpt["decoder.decoder.2.bias"], wDt);
}

}   // namespace model::experimental::silerovad::silero


// loadWeights<"silero">(net)
template <>
inline void loadWeights<"silero", model::experimental::silerovad::Net>(model::experimental::silerovad::Net& net)
{
    using namespace model::experimental::silerovad;
    silero::loadWeights(net, vai::Checkpoint(silero::kCheckpointDir));
}

#endif   // EXPERIMENTAL_SILEROVAD_SILERO_WEIGHTS_H
