/*=============================================================================
  Engine       3D Gaussian splats for the app's 3D viewer, drawn by vAi's
               compute-only splat renderer (models/experimental/splat): a
               scene (a standard 3DGS PLY, or the arrays) is uploaded once;
               each view is only a new 20-float camera, so orbiting re-renders
               without rebuilding. A new image size (or more tile pairs than
               the session holds) builds the session again.
  Camera       world-to-camera 4x4 row-major (OpenCV axes: x right, y down,
               z forward), then fx, fy, cx, cy (pixels)
  Output       the image composited on the chosen background as ARGB ints
               (the renderer draws on black, so its colour is premultiplied
               and its alpha is the coverage: any background is a host blend)
=============================================================================*/

#ifndef VAI_APP_SPLAT_ENGINE_H
#define VAI_APP_SPLAT_ENGINE_H

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vai_app {

struct SplatBounds
{
    uint32_t count = 0;
    std::array<float, 3> lo{}, hi{}, center{};
    float radius = 0;   // half the bounding box's diagonal
};

enum class SplatBackground : int { White = 0, Black = 1, Checker = 2 };

class SplatEngine
{
public:
    virtual ~SplatEngine() = default;
    virtual SplatBounds bounds() const = 0;
    // width x height ARGB (0xAARRGGBB, opaque) for camera[20] on bg.
    virtual std::vector<uint32_t> render(const std::array<float, 20>& camera, uint32_t width, uint32_t height,
                                         SplatBackground bg) = 0;
    double lastMs = 0;   // the last view: gpuMs + hostMs (a session build not included), ms
    double gpuMs = 0;    // the renderer's run and the image's download
    double hostMs = 0;   // the blend on the background
    double buildMs = 0;  // a session built for the last view (a new size, more pairs), else 0
    uint32_t rebuilds = 0;   // sessions built (size changes, capacity growth)
    uint32_t capacity = 0;   // tile pairs the session holds (0: the renderer's default)
    uint32_t pairs = 0;      // tile pairs the last view needed
};

// A binary little-endian 3DGS PLY (x y z, f_dc_0..2, opacity, scale_0..2, rot_0..3). Throws.
std::unique_ptr<SplatEngine> createSplatEngineFromPly(const std::string& path);
// The renderer's raw inputs: means [N,3], log scales [N,3], quats (w, x, y, z) [N,4],
// logit opacities [N], SH degree-0 colours [N,3]. Throws.
std::unique_ptr<SplatEngine> createSplatEngine(std::vector<float> means, std::vector<float> scales,
                                               std::vector<float> quats, std::vector<float> opacities,
                                               std::vector<float> colors);

}   // namespace vai_app

#endif   // VAI_APP_SPLAT_ENGINE_H
