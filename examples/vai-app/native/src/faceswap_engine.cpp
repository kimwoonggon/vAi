/*=============================================================================
  Written by   (contributor)
  Source       faceswap_engine.h over models/experimental/faceswap/faceswap.h.
=============================================================================*/

#include "faceswap_engine.h"

#include "models/experimental/faceswap/faceswap.h"

#include <chrono>
#include <filesystem>
#include <stdexcept>

namespace vai_app {

namespace {

namespace fsw = model::experimental::faceswap;
using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

fsw::Image toImage(const uint8_t* rgba, uint32_t width, uint32_t height)
{
    if (!rgba || width == 0 || height == 0)
        throw std::invalid_argument("face swap: an empty image");
    fsw::Image img(int(width), int(height), 3);
    const size_t n = size_t(width) * height;
    for (size_t i = 0; i < n; ++i)
    {
        img.data[3 * i + 0] = rgba[4 * i + 0];
        img.data[3 * i + 1] = rgba[4 * i + 1];
        img.data[3 * i + 2] = rgba[4 * i + 2];
    }
    return img;
}

FaceBox toBox(const fsw::Detection& d)
{
    FaceBox b;
    b.score = d.score;
    b.box = d.box;
    for (int k = 0; k < 5; ++k)
        b.kps[2 * k] = d.kps[k].x, b.kps[2 * k + 1] = d.kps[k].y;
    b.turn = d.turn;
    return b;
}

fsw::Detection toDetection(const FaceBox& b)
{
    fsw::Detection d;
    d.score = b.score;
    d.box = b.box;
    for (int k = 0; k < 5; ++k)
        d.kps[k] = { b.kps[2 * k], b.kps[2 * k + 1] };
    d.turn = b.turn;
    return d;
}

class Engine final : public FaceSwapEngine
{
    fsw::FaceSwapper swapper_;

public:
    Engine(const std::string& dir, bool fp16)
    : swapper_(fp16 ? vai::Dtype::Fp16 : vai::Dtype::Fp32, dir)
    {
    }

    // Every GPU pipeline built once on blank inputs (SCRFD, netArc, the generator at the swap's
    // batch), so the first photo runs at full speed; part of the load, as Vision's warm-up is.
    void warmUp()
    {
        constexpr size_t crop = size_t(fsw::FaceSwapper::cropSize) * fsw::FaceSwapper::cropSize * 3;
        swapper_.runDetector(std::vector<float>(3u * 640u * 640u, 0.0f));
        const std::vector<float> latent = swapper_.embed(std::vector<float>(crop, 0.5f));
        swapper_.generate(std::vector<float>(crop * fsw::SwapOptions{}.batch, 0.5f), latent);
        swapper_.generate(std::vector<float>(crop, 0.5f), latent);
    }

    std::vector<FaceBox> detect(const uint8_t* rgba, uint32_t width, uint32_t height) override
    {
        const fsw::Image img = toImage(rgba, width, height);
        const auto t0 = Clock::now();
        std::vector<FaceBox> out;
        for (const auto& d : swapper_.detect(img))
            out.push_back(toBox(d));
        detectMs = msSince(t0);
        return out;
    }

    std::optional<FaceIdentity> identity(const uint8_t* rgba, uint32_t width, uint32_t height) override
    {
        const fsw::Image img = toImage(rgba, width, height);
        const auto t0 = Clock::now();
        const std::optional<fsw::Identity> id = swapper_.identity(img);
        identityMs = msSince(t0);
        if (!id)
            return std::nullopt;
        return FaceIdentity{ id->latent, toBox(id->face) };
    }

    std::vector<uint8_t> swap(
        const uint8_t* rgba, uint32_t width, uint32_t height, const std::vector<float>& latent,
        const std::vector<FaceBox>& faces) override
    {
        if (latent.size() != 512)
            throw std::invalid_argument("face swap: an identity has 512 values, not " + std::to_string(latent.size()));
        const fsw::Image img = toImage(rgba, width, height);
        const auto t0 = Clock::now();
        std::vector<fsw::Detection> dets;
        for (const auto& f : faces)
            dets.push_back(toDetection(f));
        fsw::SwapTimings tm;
        const fsw::Image out = swapper_.swap(img, fsw::Identity{ latent, {} }, dets, {}, {}, &tm);
        swapTimings = { tm.align, tm.generator, tm.paste, msSince(t0), 0 };
        for (const auto& d : dets)
            swapTimings.swapped += fsw::FaceSwapper::eyeDistance(d) >= fsw::SwapOptions{}.minEye ? 1u : 0u;
        std::vector<uint8_t> rgbaOut(size_t(width) * height * 4);
        for (size_t i = 0; i < size_t(width) * height; ++i)
        {
            rgbaOut[4 * i + 0] = out.data[3 * i + 0];
            rgbaOut[4 * i + 1] = out.data[3 * i + 1];
            rgbaOut[4 * i + 2] = out.data[3 * i + 2];
            rgbaOut[4 * i + 3] = 255;
        }
        return rgbaOut;
    }
};

}   // namespace

std::unique_ptr<FaceSwapEngine> createFaceSwapEngine(
    const std::string& modelDir, bool fp16, const ProgressFn& progress, const std::atomic<bool>& cancel)
{
    for (const char* sub : { "insightface/scrfd", "simswap/netarc", "simswap/generator" })
        if (!std::filesystem::is_regular_file(std::filesystem::path(modelDir) / sub / "model.safetensors"))
            throw std::runtime_error("face swap: no " + std::string(sub) + "/model.safetensors in " + modelDir);
    if (progress)
        progress("load");
    const auto t0 = Clock::now();
    auto engine = std::make_unique<Engine>(modelDir, fp16);
    if (cancel)
        throw Cancelled();
    if (progress)
        progress("warmup");
    engine->warmUp();
    engine->loadMs = msSince(t0);
    return engine;
}

}   // namespace vai_app
