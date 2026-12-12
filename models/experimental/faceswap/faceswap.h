/*=============================================================================
  Written by   (contributor)
  Task         The face swap pipeline on vAi, for the demo and the app:
                 Identity id = swapper.identity(sourcePhoto);      // largest face
                 auto faces  = swapper.detect(targetPhoto);        // every face
                 Image out   = swapper.swap(targetPhoto, id, faces);
               detect: SCRFD-10G on the photo turned four ways (processing.h's
               detectRobust). identity: the largest face aligned to SimSwap's
               224 templates, netArc, L2-normalised. swap: each face aligned the
               same way, the generator in batches, each crop pasted back through
               the inverse warp with a feathered mask, smallest face first
               (processing.h's compositeFaces). Photos are RGB bytes.
=============================================================================*/

#ifndef EXPERIMENTAL_FACESWAP_FACESWAP_H
#define EXPERIMENTAL_FACESWAP_FACESWAP_H

#include "insightface-weights.h"
#include "net.h"
#include "processing.h"
#include "simswap-weights.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <vector>


namespace model::experimental::faceswap {

struct Identity
{
    std::vector<float> latent;   // [512], L2-normalised
    Detection face;              // the face it came from
};

struct SwapOptions
{
    float minEye = 20.0f;   // faces with the eyes closer than this (photo pixels) are left alone
    uint32_t batch = 4;     // generator batch
    MaskOptions mask{};
};

struct SwapTimings
{
    double detect = 0, align = 0, generator = 0, paste = 0;   // ms
};

class FaceSwapper
{
    vai::NeuralNetConfig cfg_;
    ScrfdNet det_;
    ArcNet arc_;
    GenNet gen_;

    static std::vector<float> floats(vai::Tensor& t)
    {
        std::vector<float> v(t.numElements());
        if (t.dtype() == vai::Dtype::Fp32)
            std::memcpy(v.data(), t.getData<float>(), v.size() * sizeof(float));
        else
            vai::convertDtype(t.getData<uint16_t>(), t.dtype(), v.data(), vai::Dtype::Fp32, v.size());
        return v;
    }

    // An aligned crop as [3, size, size] floats in [0, 1].
    static void appendChw(const Image& crop, std::vector<float>& out)
    {
        const size_t plane = size_t(crop.width) * crop.height, base = out.size();
        out.resize(base + 3 * plane);
        for (int y = 0; y < crop.height; ++y)
            for (int x = 0; x < crop.width; ++x)
                for (int c = 0; c < 3; ++c)
                    out[base + c * plane + size_t(y) * crop.width + x] = crop.at(x, y)[c] / 255.0f;
    }

public:
    static constexpr int cropSize = 224;

    // root holds convert-checkpoint.py's output: insightface/scrfd, simswap/netarc and
    // simswap/generator, each a model.safetensors.
    explicit FaceSwapper(vai::Dtype dtype = vai::Dtype::Fp32, const std::string& root = VAI_DATA_DIR "/ckpts/faceswap")
    : cfg_{ .wDefaultDtype = dtype, .oDefaultDtype = dtype }
    , det_(cfg_)
    , arc_(cfg_)
    , gen_(cfg_)
    {
        insightface::loadScrfd(det_, vai::Checkpoint(root + "/insightface/scrfd"));
        simswap::loadArc(arc_, vai::Checkpoint(root + "/simswap/netarc"));
        simswap::loadGen(gen_, vai::Checkpoint(root + "/simswap/generator"));
    }

    ScrfdNet& detector() { return det_; }
    ArcNet& arcNet() { return arc_; }
    GenNet& genNet() { return gen_; }

    // The head's maps for one 640 x 640 blob.
    ScrfdMaps runDetector(const std::vector<float>& blob)
    {
        vai::Tensor in = vai::Tensor({ 1u, 3u, 640u, 640u }).setFloats(blob);
        vai::Tensor t[9];
        const char* names[9] = { "cls8", "reg8", "kps8", "cls16", "reg16", "kps16", "cls32", "reg32", "kps32" };
        vai::TensorRefDict outs;
        for (int i = 0; i < 9; ++i)
            outs[names[i]] = &t[i];
        det_({ { "in0", in } }, outs);
        ScrfdMaps m;
        for (int l = 0; l < 3; ++l)
        {
            m.cls[l] = floats(t[3 * l]);
            m.reg[l] = floats(t[3 * l + 1]);
            m.kps[l] = floats(t[3 * l + 2]);
        }
        return m;
    }

    std::vector<Detection> detect(const Image& rgb)
    {
        return detectRobust(rgb, [&](const std::vector<float>& blob) { return runDetector(blob); });
    }

    // netArc's L2-normalised embedding of aligned crops ([3, 224, 224] each, [0, 1]); several
    // crops are averaged (SimSwap's identity of one person from a few photos).
    std::vector<float> embed(const std::vector<float>& crops)
    {
        const uint32_t n = uint32_t(crops.size() / (3u * cropSize * cropSize));
        vai::Tensor in = vai::Tensor({ n, 3u, 112u, 112u }).setFloats(arcInput(crops, cropSize));
        vai::Tensor emb;
        arc_({ { "in0", in } }, { { "out0", &emb } });
        const std::vector<float> all = floats(emb);
        std::vector<float> mean(512, 0.0f);
        for (uint32_t i = 0; i < n; ++i)
        {
            const std::vector<float> one = l2Normalize({ all.begin() + i * 512, all.begin() + (i + 1) * 512 });
            for (size_t k = 0; k < 512; ++k)
                mean[k] += one[k] / float(n);
        }
        return n == 1 ? mean : l2Normalize(mean);
    }

    static Image alignedCrop(const Image& rgb, const Detection& d, Affine* m = nullptr)
    {
        const TemplateFit fit = alignToSimswap(d.kps, cropSize);
        if (m)
            *m = fit.m;
        return warpAffine(rgb, fit.m, cropSize, cropSize, Border::Replicate);
    }

    static float eyeDistance(const Detection& d)
    {
        return std::hypot(d.kps[1].x - d.kps[0].x, d.kps[1].y - d.kps[0].y);
    }

    // The largest face's identity; nullopt if the photo shows none.
    std::optional<Identity> identity(const Image& rgb)
    {
        const std::vector<Detection> faces = detect(rgb);
        if (faces.empty())
            return std::nullopt;
        const Detection& d = *std::max_element(faces.begin(), faces.end(), [](const auto& a, const auto& b) {
            return eyeDistance(a) < eyeDistance(b);
        });
        std::vector<float> chw;
        appendChw(alignedCrop(rgb, d), chw);
        return Identity{ embed(chw), d };
    }

    // The generator on aligned crops ([3, 224, 224] each), one identity for all.
    std::vector<float> generate(const std::vector<float>& crops, const std::vector<float>& latent)
    {
        const uint32_t n = uint32_t(crops.size() / (3u * cropSize * cropSize));
        vai::Tensor in = vai::Tensor({ n, 3u, uint32_t(cropSize), uint32_t(cropSize) }).setFloats(crops);
        vai::Tensor lat = vai::Tensor({ 512u }).setFloats(latent);
        vai::Tensor out;
        gen_({ { "in0", in }, { "latent", lat } }, { { "out0", &out } });
        return floats(out);
    }

    // The photo with every selected face swapped (all faces when `selected` is empty).
    Image swap(
        const Image& rgb, const Identity& id, const std::vector<Detection>& faces,
        const std::vector<size_t>& selected = {}, const SwapOptions& opt = {}, SwapTimings* time = nullptr,
        CompositeReport* report = nullptr)
    {
        using clock = std::chrono::steady_clock;
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::vector<size_t> pick;
        for (size_t i = 0; i < faces.size(); ++i)
            if ((selected.empty() || std::find(selected.begin(), selected.end(), i) != selected.end()) &&
                eyeDistance(faces[i]) >= opt.minEye)
                pick.push_back(i);

        auto t0 = clock::now();
        std::vector<SwappedFace> swapped(pick.size());
        std::vector<float> chw;
        for (size_t k = 0; k < pick.size(); ++k)
        {
            appendChw(alignedCrop(rgb, faces[pick[k]], &swapped[k].m), chw);
            swapped[k].area = eyeDistance(faces[pick[k]]) * eyeDistance(faces[pick[k]]);
        }
        auto t1 = clock::now();
        const size_t plane = size_t(cropSize) * cropSize;
        for (size_t b = 0; b < pick.size(); b += opt.batch)
        {
            const size_t n = std::min<size_t>(opt.batch, pick.size() - b);
            const std::vector<float> out =
                generate({ chw.begin() + b * 3 * plane, chw.begin() + (b + n) * 3 * plane }, id.latent);
            for (size_t k = 0; k < n; ++k)
            {
                Image crop(cropSize, cropSize, 3);
                for (size_t i = 0; i < plane; ++i)
                    for (int c = 0; c < 3; ++c)
                        crop.data[i * 3 + c] = detail::toByte(out[(k * 3 + c) * plane + i] * 255.0f);
                swapped[b + k].crop = std::move(crop);
            }
        }
        auto t2 = clock::now();
        Image photo = rgb;
        CompositeReport rep = compositeFaces(photo, swapped, cropSize, opt.mask);
        auto t3 = clock::now();
        if (time)
            time->align = ms(t0, t1), time->generator = ms(t1, t2), time->paste = ms(t2, t3);
        if (report)
            *report = rep;
        return photo;
    }
};

}   // namespace model::experimental::faceswap

#endif   // EXPERIMENTAL_FACESWAP_FACESWAP_H
