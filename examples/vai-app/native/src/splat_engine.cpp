/*=============================================================================
  Source       splat_engine.h on models/experimental/splat (net.h: Net,
               processing.h: readPly, Gaussians).
=============================================================================*/

#include "splat_engine.h"

#include "models/experimental/splat/net.h"
#include "models/experimental/splat/processing.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace vai_app {

namespace splat = model::experimental::splat;

namespace {

class SplatEngineImpl : public SplatEngine
{
public:
    explicit SplatEngineImpl(splat::Gaussians g)
    : g_(std::move(g))
    {
        if (g_.count == 0)
            throw std::invalid_argument("splat: no Gaussians");
        auto& b = bounds_;
        b.count = g_.count;
        b.lo = { 1e30f, 1e30f, 1e30f };
        b.hi = { -1e30f, -1e30f, -1e30f };
        for (uint32_t i = 0; i < g_.count; ++i)
            for (int k = 0; k < 3; ++k)
            {
                b.lo[k] = std::min(b.lo[k], g_.means[3 * size_t(i) + k]);
                b.hi[k] = std::max(b.hi[k], g_.means[3 * size_t(i) + k]);
            }
        float r2 = 0;
        for (int k = 0; k < 3; ++k)
        {
            b.center[k] = 0.5f * (b.lo[k] + b.hi[k]);
            r2 += 0.25f * (b.hi[k] - b.lo[k]) * (b.hi[k] - b.lo[k]);
        }
        b.radius = std::sqrt(r2);
    }

    SplatBounds bounds() const override { return bounds_; }

    std::vector<uint32_t> render(const std::array<float, 20>& camera, uint32_t width, uint32_t height,
                                 SplatBackground bg) override
    {
        if (width == 0 || height == 0 || width > 4096 || height > 4096)
            throw std::invalid_argument("splat: image size " + std::to_string(width) + "x" + std::to_string(height));
        using clock = std::chrono::steady_clock;
        auto ms = [](clock::time_point a, clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        buildMs = 0;
        if (!use(width, height))
        {
            const auto b0 = clock::now();
            build(width, height, capacity_);
            buildMs += ms(b0, clock::now());
        }
        // From here on a view is only a new camera input: the recorded commands replay.
        auto start = clock::now();
        session_->render(camera);
        const uint32_t* stats = session_->stats.getData<uint32_t>();
        // More tile pairs than it holds: larger, then again. The first session's automatic
        // capacity (8 pairs a Gaussian) is far more than an object needs (about 2), and the
        // sort's passes go over all of it: once, it shrinks to what this view needed.
        const bool overflow = stats[0] < stats[1];
        const bool oversized = capacity_ == 0 && uint64_t(stats[1]) * 2 < stats[2];
        if (overflow || oversized)
        {
            capacity_ = uint32_t(std::min<uint64_t>(uint64_t(stats[1]) * 3 / 2, 0x3fffffffu));   // room for the next views too
            const auto b0 = clock::now();
            build(width, height, capacity_);
            buildMs += ms(b0, clock::now());
            start = clock::now();
            session_->render(camera);
            stats = session_->stats.getData<uint32_t>();
        }
        pairs = stats[1];
        capacity = stats[2];
        const float* rgba = session_->image.getData<float>();
        gpuMs = ms(start, clock::now());
        const auto h0 = clock::now();
        std::vector<uint32_t> out(size_t(width) * height);
        for (uint32_t y = 0; y < height; ++y)
            for (uint32_t x = 0; x < width; ++x)
            {
                const size_t i = size_t(y) * width + x;
                float back;
                switch (bg)
                {
                    case SplatBackground::White: back = 1.0f; break;
                    case SplatBackground::Black: back = 0.0f; break;
                    default: back = ((x / 16 + y / 16) & 1) ? 0.80f : 0.94f; break;
                }
                const float t = 1.0f - std::clamp(rgba[4 * i + 3], 0.0f, 1.0f);   // what shows through
                uint32_t px = 0xff000000u;
                for (int k = 0; k < 3; ++k)
                {
                    const float c = std::clamp(rgba[4 * i + k] + t * back, 0.0f, 1.0f);
                    px |= uint32_t(c * 255.0f + 0.5f) << (16 - 8 * k);
                }
                out[i] = px;
            }
        hostMs = ms(h0, clock::now());
        lastMs = ms(start, clock::now());
        return out;
    }

private:
    struct Session
    {
        std::unique_ptr<splat::Net> net;
        vai::Tensor means, scales, quats, opacities, colors, camera, image, stats;
        uint32_t width = 0, height = 0, capacity = 0;

        Session(const splat::Gaussians& g, uint32_t w, uint32_t h, uint32_t capacity)
        : width(w)
        , height(h)
        , capacity(capacity)
        {
            const vai::NeuralNetConfig netCfg{ .wDefaultDtype = vai::Dtype::Fp32, .oDefaultDtype = vai::Dtype::Fp32 };
            // Drawn on black: the colour comes out premultiplied, the alpha is the coverage.
            net = std::make_unique<splat::Net>(
                netCfg, splat::group::Renderer::Config{ .width = w, .height = h, .shColors = g.shColors, .capacity = capacity });
            means = vai::Tensor({ g.count, 3 });
            means.setFloats(g.means);
            scales = vai::Tensor({ g.count, 3 });
            scales.setFloats(g.scales);
            quats = vai::Tensor({ g.count, 4 });
            quats.setFloats(g.quats);
            opacities = vai::Tensor({ g.count });
            opacities.setFloats(g.opacities);
            colors = vai::Tensor({ g.count, 3 });
            colors.setFloats(g.colors);
            camera = vai::Tensor({ 20 });
        }

        void render(const std::array<float, 20>& cam)
        {
            camera.setFloats(cam.data());
            vai::TensorDict inputs = { { "means", means },         { "scales", scales }, { "quats", quats },
                                       { "opacities", opacities }, { "colors", colors }, { "camera", camera } };
            (*net)(inputs, { { "out0", &image }, { "stats", &stats } });
        }
    };

    // The viewer alternates sizes (half while dragging, full when it stops): a few sessions
    // stay, each recorded once, so a view at any of them is only a new camera input.
    static constexpr size_t kSessions = 3;

    // Makes the session for w x h current (most recent first); false when there is none.
    bool use(uint32_t w, uint32_t h)
    {
        for (size_t i = 0; i < sessions_.size(); ++i)
            if (sessions_[i]->width == w && sessions_[i]->height == h)
            {
                std::rotate(sessions_.begin(), sessions_.begin() + i, sessions_.begin() + i + 1);
                session_ = sessions_.front().get();
                return session_->capacity >= capacity_;   // grown since: build it again
            }
        return false;
    }

    void build(uint32_t w, uint32_t h, uint32_t capacity)
    {
        std::erase_if(sessions_, [&](const auto& s) { return s->width == w && s->height == h; });
        if (sessions_.size() >= kSessions)
            sessions_.pop_back();   // the least recent
        sessions_.insert(sessions_.begin(), std::make_unique<Session>(g_, w, h, capacity));
        session_ = sessions_.front().get();
        ++rebuilds;
    }

    splat::Gaussians g_;
    SplatBounds bounds_;
    std::vector<std::unique_ptr<Session>> sessions_;   // most recent first
    Session* session_ = nullptr;
    uint32_t capacity_ = 0;
};

}   // namespace

std::unique_ptr<SplatEngine> createSplatEngineFromPly(const std::string& path)
{
    return std::make_unique<SplatEngineImpl>(splat::readPly(path));
}

std::unique_ptr<SplatEngine> createSplatEngine(std::vector<float> means, std::vector<float> scales,
                                               std::vector<float> quats, std::vector<float> opacities,
                                               std::vector<float> colors)
{
    const size_t n = opacities.size();
    if (n == 0 || means.size() != 3 * n || scales.size() != 3 * n || quats.size() != 4 * n || colors.size() != 3 * n)
        throw std::invalid_argument("splat: means [N,3], scales [N,3], quats [N,4], opacities [N], colors [N,3]");
    splat::Gaussians g;
    g.count = uint32_t(n);
    g.means = std::move(means);
    g.scales = std::move(scales);
    g.quats = std::move(quats);
    g.opacities = std::move(opacities);
    g.colors = std::move(colors);
    return std::make_unique<SplatEngineImpl>(std::move(g));
}

}   // namespace vai_app
