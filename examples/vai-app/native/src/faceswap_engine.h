/*=============================================================================
  Written by   (contributor)
  Header       The Face swap tab's engine: SCRFD-10G and SimSwap 224
               (models/experimental/faceswap, faceswap.h's FaceSwapper) behind
               what the app needs:
                 load      the converted folder (convert-checkpoint.py:
                           insightface/scrfd, simswap/netarc, simswap/generator,
                           each a model.safetensors), FP16 default; then one
                           warm-up pass of each net on blank inputs, so the
                           GPU pipelines are built before the first photo
                 detect    every face in a photo (four turns, the padded retry,
                           upright landmarks; processing.h's detectRobust)
                 identity  a reference photo's largest face: netArc's
                           L2-normalised 512-d embedding (the app keeps it with
                           the reference, so a swap does not run netArc again)
                 swap      the photo with the given faces swapped to one
                           identity: aligned to SimSwap's templates, the
                           generator in batches, pasted back through the inverse
                           warp with a feathered mask, smallest face first
               Pixels are RGBA in, RGBA out (alpha ignored / 255).
=============================================================================*/

#ifndef VAI_APP_FACESWAP_ENGINE_H
#define VAI_APP_FACESWAP_ENGINE_H

#include "text_engines.h"   // ProgressFn

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vai_app {

struct FaceBox
{
    float score = 0;
    std::array<float, 4> box{};    // x0, y0, x1, y1, photo pixels
    std::array<float, 10> kps{};   // left eye, right eye, nose, left mouth, right mouth (x, y)
    int turn = 0;                  // degrees clockwise the photo was turned to find it
};

struct FaceIdentity
{
    std::vector<float> latent;   // [512]
    FaceBox face;
};

struct SwapTimings
{
    double align = 0, generator = 0, paste = 0, total = 0;   // ms
    uint32_t swapped = 0;                                    // faces swapped
};

class FaceSwapEngine
{
public:
    virtual ~FaceSwapEngine() = default;
    virtual std::vector<FaceBox> detect(const uint8_t* rgba, uint32_t width, uint32_t height) = 0;
    virtual std::optional<FaceIdentity> identity(const uint8_t* rgba, uint32_t width, uint32_t height) = 0;
    // faces: as detect returned them (some may be left out); latent: an identity's.
    virtual std::vector<uint8_t> swap(
        const uint8_t* rgba, uint32_t width, uint32_t height, const std::vector<float>& latent,
        const std::vector<FaceBox>& faces) = 0;

    double loadMs = 0;
    double detectMs = 0;     // the last detect (or identity's detection)
    double identityMs = 0;   // the last identity, detection included
    SwapTimings swapTimings;
};

// fp16: FP16 weights and activations (the default); false: FP32. Throws std::runtime_error.
std::unique_ptr<FaceSwapEngine> createFaceSwapEngine(
    const std::string& modelDir, bool fp16, const ProgressFn& progress, const std::atomic<bool>& cancel);

}   // namespace vai_app

#endif   // VAI_APP_FACESWAP_ENGINE_H
