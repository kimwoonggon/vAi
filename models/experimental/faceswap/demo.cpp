/*=============================================================================
  Written by   (contributor)
  Task         The face swap on vAi. Three modes:
               crops (default): SimSwap 224, the source crop's identity (netArc)
               and the target crop's swapped face (generator).
                 demo-faceswap [--source crop.png] [--target crop.png] [--out out.png]
                               [--fp16] [--verify dir] [--perturb fault] [--bench n]
                               [--raw dir]
               --detect: SCRFD-10G on one photo, every face found (four turns).
                 demo-faceswap --detect [--target photo] [--fp16] [--verify dir]
                               [--perturb scrfd-fault] [--bench n]
               --photo: the whole pipeline (faceswap.h) on two photos: the source
               photo's largest face swapped into every face of the target photo.
                 demo-faceswap --photo --source photo --target photo [--out out.png]
                               [--fp16] [--bench n] [--verify dir] [--ckpts dir]
                               [--profile n]
               --profile: GPU time per node kind of the generator (one batch of
               SwapOptions::batch crops) and SCRFD, averaged over n forwards.
               --ckpts: the folder convert-checkpoint.py wrote (insightface/scrfd,
               simswap/netarc, simswap/generator), for a device where the build's
               data/ckpts/faceswap is not; --photo only.
               With --photo --verify, dir holds faceswap-reference.py's result for
               the same photos (swapped.png): over the pixels the reference changed,
               PSNR at least 40 dB, and under 1 % of the rest changed by more than 8
               levels (the two read the JPEG with different decoders; verify.h,
               END TO END).
               --source / --target  aligned 224 x 224 face crops (processing.h's
                            alignToSimswap; simswap-reference.py writes src.png and
                            tgt.png); default: the cal-a golden's.
               --fp16       the official FP32 weights cast to FP16 at load time, FP16
                            activations: a precision check for conformance only; the
                            face swap itself runs FP32 (the default; --fp32 says so).
                            On a camera photo FP16 drifts visibly from FP32.
               --verify     compare every stage with simswap-reference.py's dump in
                            dir (its src.crop and gen.in are the inputs); verify.h.
               --perturb    a deliberate fault --verify must catch:
                            no-plus1   AdaIN's scale without SimSwap's + 1
                            zero-pad   the generator's first conv zero-padded, not
                                       reflected
                            prelu-relu netArc's first block's PReLU as a ReLU
                            no-scale   (--detect) the box regression without its
                                       level's scale
                            swap-anchor (--detect) the two anchors of a cell swapped
                            no-shortcut (--detect) stage 2's downsampling shortcut
                                       zeroed
                            wrong-identity (--photo) the target's largest face's
                                       identity, not the source's
               --bench      time n runs of each net after a warm-up.
               --raw        write the swapped face (and with --verify every stage)
                            as raw little-endian FP32, dir/<key>.f32, keys as in
                            the golden (for comparing with other references).
               With --detect --verify, dir is a scrfd-reference.py golden: the
               blob made from its photo.png (decoded by the reference), every backbone, neck
               and head stage on the golden's blob, the blob's detections and the
               whole photo's (verify.h, SCRFD).
               Prints the identity's and the output's checksums (FNV-1a over the
               FP32 bits), which the conformance determinism check compares; with
               --detect the head maps' checksum as the "swapped face".
  Assets       Weights: simswap-weights.h, insightface-weights.h. Crops and
               goldens: simswap-reference.py, scrfd-reference.py.
=============================================================================*/

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "faceswap.h"
#include "net.h"
#include "processing.h"
#include "simswap-weights.h"
#include "vai/utils/image-processor.h"
#include "vai/utils/stb_image.h"
#include "vai/utils/stb_image_write.h"
#include "verify.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vai;
namespace fsw = model::experimental::faceswap;

namespace {

struct Options
{
    std::string source = VAI_DATA_DIR "/verify/conformance/faceswap/cal-a/src.png";
    std::string target = VAI_DATA_DIR "/verify/conformance/faceswap/cal-a/tgt.png";
    std::string out, verifyDir, perturb, raw;
    std::string ckpts = VAI_DATA_DIR "/ckpts/faceswap";
    Dtype dtype = Dtype::Fp32;
    uint32_t bench = 0, profile = 0;
    bool detect = false, photo = false, sourceSet = false, targetSet = false;
};

Options parseOptions(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::invalid_argument(arg + " needs a value");
            return argv[i];
        };
        if (arg == "--fp32")
            o.dtype = Dtype::Fp32;
        else if (arg == "--fp16")
            o.dtype = Dtype::Fp16;
        else if (arg == "--detect")
            o.detect = true;
        else if (arg == "--photo")
            o.photo = true;
        else if (arg == "--source")
            o.source = value(), o.sourceSet = true;
        else if (arg == "--target")
            o.target = value(), o.targetSet = true;
        else if (arg == "--out")
            o.out = value();
        else if (arg == "--verify")
            o.verifyDir = value();
        else if (arg == "--perturb")
            o.perturb = value();
        else if (arg == "--raw")
            o.raw = value();
        else if (arg == "--profile")
            o.profile = uint32_t(std::stoul(value()));
        else if (arg == "--ckpts")
            o.ckpts = value();
        else if (arg == "--bench")
            o.bench = uint32_t(std::stoul(value()));
        else
            throw std::invalid_argument("unknown option " + arg);
    }
    const bool scrfdFault = o.perturb == "no-scale" || o.perturb == "swap-anchor" || o.perturb == "no-shortcut";
    const bool simswapFault = o.perturb == "no-plus1" || o.perturb == "zero-pad" || o.perturb == "prelu-relu";
    const bool photoFault = o.perturb == "wrong-identity";
    if (!o.perturb.empty() && !(o.detect ? scrfdFault : o.photo ? photoFault : simswapFault))
        throw std::invalid_argument("unknown --perturb " + o.perturb + (o.detect ? " with --detect" : ""));
    if (o.photo && (!o.sourceSet || !o.targetSet))
        throw std::invalid_argument("--photo needs --source and --target photos");
    if (o.detect && !o.targetSet && o.verifyDir.empty())
        o.target = VAI_DATA_DIR "/ckpts/faceswap/samples/team.jpg";
    return o;
}

std::vector<float> floats(Tensor& t)
{
    std::vector<float> v(t.numElements());
    if (t.dtype() == Dtype::Fp32)
        std::memcpy(v.data(), t.getData<float>(), v.size() * sizeof(float));
    else
        convertDtype(t.getData<uint16_t>(), t.dtype(), v.data(), Dtype::Fp32, v.size());
    return v;
}

uint64_t fnv1a(const std::vector<float>& v)
{
    uint64_t h = 1469598103934665603ull;
    const auto* p = reinterpret_cast<const uint8_t*>(v.data());
    for (size_t i = 0; i < v.size() * sizeof(float); ++i)
        h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

std::vector<float> loadCrop(const std::string& path)
{
    std::vector<float> v = utils::ImageProcessor(path).normalize(0.0f, 1.0f).chw();
    if (v.size() != 3u * 224u * 224u)
        throw std::runtime_error(path + " is not a 224 x 224 RGB crop");
    return v;
}

void writePng(const std::string& path, const std::vector<float>& chw, uint32_t size)
{
    std::vector<uint8_t> rgb(size_t(size) * size * 3);
    for (uint32_t c = 0; c < 3; ++c)
        for (size_t i = 0; i < size_t(size) * size; ++i)
            rgb[i * 3 + c] = uint8_t(std::lround(std::clamp(chw[c * size * size + i], 0.0f, 1.0f) * 255.0f));
    if (!stbi_write_png(path.c_str(), int(size), int(size), 3, rgb.data(), int(size) * 3))
        throw std::runtime_error("cannot write " + path);
}

void applyFault(const std::string& fault, fsw::ArcNet& arc, fsw::GenNet& gen)
{
    if (fault.empty())
        return;
    printf("Deliberate fault: %s\n", fault.c_str());
    if (fault == "no-plus1")
        for (auto& b : gen.blocks)
            for (vai::node::Linear* fc : { &b.scale1, &b.scale2 })
            {
                Tensor& bias = (*fc)["bias"];
                std::vector<float> v = floats(bias);
                for (float& x : v)
                    x -= 1.0f;
                bias = Tensor(bias.shape(), bias.dtype()).setFloats(std::move(v));
            }
    else if (fault == "zero-pad")
        gen.first.pad.config_.mode = vai::PadMode::Constant;
    else if (fault == "prelu-relu")
        for (vai::node::PReLU* p : { &arc.blocks[0].prelu1, &arc.blocks[0].prelu2 })
            (*p)["weight"] = Tensor({ 1u }, (*p)["weight"].dtype()).setFloats({ 0.0f });
}

fsw::Image loadPhoto(const std::string& path)
{
    int w = 0, h = 0, c = 0;
    uint8_t* p = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!p)
        throw std::runtime_error("cannot read " + path);
    fsw::Image img(w, h, 3);
    std::memcpy(img.data.data(), p, img.data.size());
    stbi_image_free(p);
    return img;
}

void writePhoto(const std::string& path, const fsw::Image& img)
{
    if (!stbi_write_png(path.c_str(), img.width, img.height, 3, img.data.data(), img.width * 3))
        throw std::runtime_error("cannot write " + path);
}

std::string jsonField(const std::string& text, const std::string& key)
{
    std::smatch m;
    if (std::regex_search(text, m, std::regex("\"" + key + "\":\\s*(\"([^\"]*)\"|[^,}\\s]+)")))
        return m[2].matched ? m[2].str() : m[1].str();
    throw std::runtime_error("meta.json has no " + key);
}

void applyScrfdFault(const std::string& fault, fsw::ScrfdNet& det)
{
    if (fault.empty())
        return;
    printf("Deliberate fault: %s\n", fault.c_str());
    if (fault == "no-scale")
        for (auto& h : det.heads)
        {
            Tensor& sc = h.reg["scale"];
            const std::vector<float> s = floats(sc);
            sc = Tensor(sc.shape(), sc.dtype()).setFloats(std::vector<float>(s.size(), 1.0f));
            Tensor& b = h.reg["bias"];
            std::vector<float> v = floats(b);
            for (size_t i = 0; i < v.size(); ++i)
                v[i] /= s[i];
            b = Tensor(b.shape(), b.dtype()).setFloats(std::move(v));
        }
    else if (fault == "swap-anchor")
        for (auto& h : det.heads)
        {
            Tensor& w = h.cls["weight"];
            std::vector<float> v = floats(w);
            const size_t half = v.size() / 2;
            std::swap_ranges(v.begin(), v.begin() + half, v.begin() + half);
            w = Tensor(w.shape(), w.dtype()).setFloats(std::move(v));
            Tensor& b = h.cls["bias"];
            std::vector<float> bv = floats(b);
            std::swap(bv[0], bv[1]);
            b = Tensor(b.shape(), b.dtype()).setFloats(std::move(bv));
        }
    else if (fault == "no-shortcut")
    {
        auto& sc = *det.backbone.blocks[3].shortcut;
        for (const char* k : { "weight", "bias" })
        {
            Tensor& t = sc[k];
            t = Tensor(t.shape(), t.dtype()).setFloats(std::vector<float>(t.numElements(), 0.0f));
        }
    }
}

// --detect: SCRFD on one photo, or with --verify against a scrfd-reference.py golden.
int runDetect(const Options& o)
{
    const bool fp16 = o.dtype == Dtype::Fp16;
    const bool verify = !o.verifyDir.empty();
    const NeuralNetConfig netCfg{ .wDefaultDtype = o.dtype, .oDefaultDtype = o.dtype };
    fsw::ScrfdNet det(netCfg, { .debug = verify });
    printf("Loading SCRFD-10G weights (%s)...\n", fp16 ? "FP16" : "FP32");
    loadWeights<"insightface">(det);
    applyScrfdFault(o.perturb, det);

    constexpr const char* kStages[] = { "c8", "c16", "c32", "p8", "p16", "p32" };
    constexpr const char* kHeads[] = { "cls8", "reg8", "kps8", "cls16", "reg16", "kps16", "cls32", "reg32", "kps32" };
    std::map<std::string, Tensor> got;
    auto run = [&](const std::vector<float>& blob, bool stages) {
        Tensor in = Tensor({ 1u, 3u, 640u, 640u }).setFloats(blob);
        TensorRefDict outs;
        for (const char* k : kHeads)
            outs[k] = &got[k];
        if (stages)
            for (const char* k : kStages)
                outs[k] = &got[k];
        det({ { "in0", in } }, outs);
        fsw::ScrfdMaps m;
        for (int l = 0; l < 3; ++l)
        {
            m.cls[l] = floats(got[kHeads[3 * l]]);
            m.reg[l] = floats(got[kHeads[3 * l + 1]]);
            m.kps[l] = floats(got[kHeads[3 * l + 2]]);
        }
        return m;
    };

    std::string image = o.target;
    int turn = 0;
    bool pad = false;
    std::optional<fsw::Verifier> v;
    if (verify)
    {
        v.emplace(o.verifyDir, fp16);
        std::ifstream f(o.verifyDir + "/meta.json");
        std::stringstream ss;
        ss << f.rdbuf();
        printf("golden photo %s\n", jsonField(ss.str(), "image").c_str());
        image = o.verifyDir + "/photo.png";   // as the reference decoded it
        turn = std::stoi(jsonField(ss.str(), "turn"));
        pad = jsonField(ss.str(), "pad") == "true";
    }
    const fsw::Image photo = loadPhoto(image);
    printf("photo %s: %d x %d\n", image.c_str(), photo.width, photo.height);

    std::vector<float> checksumOf;
    if (verify)
    {
        const auto& L = fsw::kScrfdLimits;
        fsw::Image turned = fsw::rotate90(photo, turn);
        if (pad)
            turned = fsw::padCentre(turned);
        const fsw::ScrfdBlob ours = fsw::scrfdBlob(turned);
        const std::vector<float> blob = v->load("blob");
        const fsw::ScrfdMaps maps = run(blob, true);   // the golden's blob, so the nets are compared alone
        printf("\n=== Comparison with %s (%s) ===\n", o.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
        v->checkMax("blob (host)", ours.data, "blob", L.hostMax);
        for (const char* k : kStages)
            v->check(k, floats(got[k]), k, L.features);
        for (const char* k : kHeads)
            v->check(k, floats(got[k]), k, L.head);
        const std::vector<fsw::Detection> dets = fsw::scrfdDecode(maps, 640, ours.scale);
        v->checkDetections(
            "det", dets, "det", ours.scale, fp16 ? L.score.fp16 : L.score.fp32, fp16 ? L.px.fp16 : L.px.fp32);
        const std::vector<fsw::Detection> robust = fsw::detectRobust(photo, [&](const std::vector<float>& b) {
            return run(b, false);
        });
        v->checkDetections("robust", robust, "robust", 1.0f, 0, 0, L.kpsEye);
        for (const char* k : kHeads)
        {
            const std::vector<float> x = floats(got[k]);
            checksumOf.insert(checksumOf.end(), x.begin(), x.end());
        }
        printf("\nVerification %s\n", v->passed() ? "PASSED" : "FAILED");
    }

    const std::vector<fsw::Detection> faces = fsw::detectRobust(photo, [&](const std::vector<float>& b) {
        return run(b, false);
    });
    printf("%zu faces:\n", faces.size());
    for (const auto& d : faces)
        printf(
            "  score %.3f box (%.1f, %.1f, %.1f, %.1f) turn %d eyes (%.1f, %.1f) (%.1f, %.1f)\n",
            d.score,
            d.box[0],
            d.box[1],
            d.box[2],
            d.box[3],
            d.turn,
            d.kps[0].x,
            d.kps[0].y,
            d.kps[1].x,
            d.kps[1].y);
    if (!verify)
    {
        run(fsw::scrfdBlob(photo).data, false);
        for (const char* k : kHeads)
        {
            const std::vector<float> x = floats(got[k]);
            checksumOf.insert(checksumOf.end(), x.begin(), x.end());
        }
    }
    bool finite = true;
    for (float x : checksumOf)
        finite &= std::isfinite(x);
    printf(
        "identity checksum %016llx, swapped face checksum %016llx (head maps)\n",
        (unsigned long long)faces.size(),
        (unsigned long long)fnv1a(checksumOf));
    printf("swapped face finite: %s\n", finite ? "yes" : "NO");

    if (o.bench)
    {
        const std::vector<float> blob = fsw::scrfdBlob(photo).data;
        using clock = std::chrono::steady_clock;
        for (int i = 0; i < 3; ++i)
            run(blob, false);
        auto t0 = clock::now();
        for (uint32_t i = 0; i < o.bench; ++i)
            run(blob, false);
        const double one = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / o.bench;
        t0 = clock::now();
        for (uint32_t i = 0; i < o.bench; ++i)
            fsw::detectRobust(photo, [&](const std::vector<float>& b) { return run(b, false); });
        const double all = std::chrono::duration<double, std::milli>(clock::now() - t0).count() / o.bench;
        printf(
            "bench (%u runs, %s): SCRFD forward + readback %.2f ms, four-turn detection %.2f ms\n",
            o.bench,
            fp16 ? "FP16" : "FP32",
            one,
            all);
    }
    return (verify && !v->passed()) ? 1 : 0;
}

// --profile: GPU time per node kind, the generator at the swap's batch, then SCRFD.
void profilePhoto(fsw::FaceSwapper& swapper, const fsw::Identity& id, uint32_t n)
{
    auto conv = [](const vai::node::Convolution& c, const std::string& what) {
        const auto& k = c.config_;
        return what + " k" + std::to_string(k.kernelSize) + "s" + std::to_string(k.stride) + " " +
               std::to_string(k.inChannels) + "->" + std::to_string(k.outChannels);
    };
    fsw::GenNet& g = swapper.genNet();
    auto reflect = [&](fsw::group::ReflectConv& r, const std::string& where) {
        r.pad.setProfileTag(where + " reflect pad");
        r.conv.setProfileTag(conv(r.conv, where + " conv"));
        r.crop.setProfileTag(where + " crop");
    };
    reflect(g.first, "first");
    for (auto* d : { &g.down1, &g.down2, &g.down3 })
        d->setProfileTag(conv(*d, "down conv"));
    for (auto& b : g.blocks)
    {
        reflect(b.conv1, "adain");
        reflect(b.conv2, "adain");
        for (auto* l : { &b.scale1, &b.shift1, &b.scale2, &b.shift2 })
            l->setProfileTag("adain style linear");
        b.norm1.setProfileTag("adain instance norm");
        b.norm2.setProfileTag("adain instance norm");
    }
    for (auto* u : { &g.up3, &g.up2, &g.up1 })
    {
        u->up.setProfileTag("up bilinear x2");
        u->conv.setProfileTag(conv(u->conv, "up conv"));
    }
    reflect(g.last, "last");
    g.toUnit.setProfileTag("last affine");

    const uint32_t batch = fsw::SwapOptions{}.batch;
    const size_t crop = size_t(fsw::FaceSwapper::cropSize) * fsw::FaceSwapper::cropSize * 3;
    const std::vector<float> crops(crop * batch, 0.5f);
    swapper.generate(crops, id.latent);   // records with the tags
    g.resetProfileRecords();
    for (uint32_t i = 0; i < n; ++i)
        swapper.generate(crops, id.latent);
    printf("\n=== Generator profile: batch %u, %u forwards ===\n", batch, n);
    g.printProfile();

    fsw::ScrfdNet& d = swapper.detector();
    auto& bb = d.backbone;
    for (auto* c : { &bb.stem0, &bb.stem1, &bb.stem2 })
        c->setProfileTag(conv(*c, "stem conv"));
    for (auto& b : bb.blocks)
    {
        b.conv1.setProfileTag(conv(b.conv1, "block conv"));
        b.conv2.setProfileTag(conv(b.conv2, "block conv"));
        if (b.shortcut)
            b.shortcut->setProfileTag(conv(*b.shortcut, "shortcut conv"));
    }
    auto& nk = d.neck;
    for (auto* c :
         { &nk.lat0, &nk.lat1, &nk.lat2, &nk.fpn0, &nk.fpn1, &nk.fpn2, &nk.down0, &nk.down1, &nk.pafpn0, &nk.pafpn1 })
        c->setProfileTag(conv(*c, "neck conv"));
    for (auto& h : d.heads)
        for (auto* c : { &h.conv0, &h.conv1, &h.conv2, &h.cls, &h.reg, &h.kps })
            c->setProfileTag(conv(*c, "head conv"));
    const std::vector<float> blob(3u * 640u * 640u, 0.0f);
    swapper.runDetector(blob);
    d.resetProfileRecords();
    for (uint32_t i = 0; i < n; ++i)
        swapper.runDetector(blob);
    printf("\n=== SCRFD profile (640), %u forwards ===\n", n);
    d.printProfile();
}

// --photo: the whole pipeline on two photos.
int runPhoto(const Options& o)
{
    printf("Loading SCRFD-10G and SimSwap (%s)...\n", o.dtype == Dtype::Fp16 ? "FP16" : "FP32");
    fsw::FaceSwapper swapper(o.dtype, o.ckpts);
    const fsw::Image source = loadPhoto(o.source), target = loadPhoto(o.target);
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    if (!o.perturb.empty())
        printf("Deliberate fault: %s\n", o.perturb.c_str());
    const std::optional<fsw::Identity> id = swapper.identity(o.perturb == "wrong-identity" ? target : source);
    auto t1 = clock::now();
    if (!id)
        throw std::runtime_error("no face in " + o.source);
    const std::vector<fsw::Detection> faces = swapper.detect(target);
    auto t2 = clock::now();
    fsw::SwapTimings tm;
    fsw::CompositeReport rep;
    const fsw::Image out = swapper.swap(target, *id, faces, {}, {}, &tm, &rep);
    printf(
        "source face: score %.3f, turn %d; target: %zu faces (%zu overlapping pairs)\n",
        id->face.score,
        id->face.turn,
        faces.size(),
        rep.overlapping.size());
    printf(
        "identity %.1f ms, detect %.1f ms, align %.1f ms, generator %.1f ms, paste %.1f ms\n",
        std::chrono::duration<double, std::milli>(t1 - t0).count(),
        std::chrono::duration<double, std::milli>(t2 - t1).count(),
        tm.align,
        tm.generator,
        tm.paste);
    std::vector<float> asFloat(out.data.begin(), out.data.end());
    printf(
        "identity checksum %016llx, swapped face checksum %016llx\n",
        (unsigned long long)fnv1a(id->latent),
        (unsigned long long)fnv1a(asFloat));
    printf("swapped face finite: yes\n");
    if (!o.out.empty())
    {
        writePhoto(o.out, out);
        printf("wrote %s\n", o.out.c_str());
    }
    bool passed = true;
    if (!o.verifyDir.empty())
    {
        const fsw::Image ref = loadPhoto(o.verifyDir + "/swapped.png");
        if (ref.width != out.width || ref.height != out.height)
            throw std::runtime_error("swapped.png is not the target's size");
        const auto& L = fsw::kEndToEnd;
        double se = 0;
        size_t changed = 0, strayOurs = 0, rest = 0;
        for (size_t i = 0; i < out.data.size(); i += 3)
        {
            bool byRef = false, byUs = false;
            for (int c = 0; c < 3; ++c)
            {
                byRef |= std::abs(int(ref.data[i + c]) - int(target.data[i + c])) > L.changed;
                byUs |= std::abs(int(out.data[i + c]) - int(ref.data[i + c])) > L.stray;
            }
            if (byRef)
            {
                ++changed;
                for (int c = 0; c < 3; ++c)
                    se += std::pow(double(out.data[i + c]) - ref.data[i + c], 2);
            }
            else
            {
                ++rest;
                strayOurs += byUs;
            }
        }
        const double psnr = 10 * std::log10(255.0 * 255.0 / std::max(se / (3.0 * std::max<size_t>(changed, 1)), 1e-12));
        const double stray = double(strayOurs) / std::max<size_t>(rest, 1);
        const bool okPsnr = changed > 0 && psnr >= L.psnr, okStray = stray <= L.strayFrac;
        printf("\n=== Comparison with %s/swapped.png ===\n", o.verifyDir.c_str());
        printf(
            "  [%s] swapped region  %zu px, PSNR %.1f dB (limit %.0f)\n",
            okPsnr ? " ok " : "FAIL",
            changed,
            psnr,
            L.psnr);
        printf(
            "  [%s] rest of photo   %.3f %% changed by > %d (limit %.0f %%)\n",
            okStray ? " ok " : "FAIL",
            100 * stray,
            L.stray,
            100 * L.strayFrac);
        passed = okPsnr && okStray;
        printf("\nVerification %s\n", passed ? "PASSED" : "FAILED");
    }
    if (o.profile)
        profilePhoto(swapper, *id, o.profile);
    for (uint32_t i = 0; i < o.bench; ++i)
    {
        auto a = clock::now();
        const auto f = swapper.detect(target);
        auto b = clock::now();
        swapper.swap(target, *id, f, {}, {}, &tm);
        auto c = clock::now();
        printf(
            "run %u: detect %.1f ms, swap %.1f ms (generator %.1f)\n",
            i,
            std::chrono::duration<double, std::milli>(b - a).count(),
            std::chrono::duration<double, std::milli>(c - b).count(),
            tm.generator);
    }
    return passed ? 0 : 1;
}

}   // namespace

int main(int argc, char** argv)
{
    try
    {
        const Options o = parseOptions(argc, argv);
        if (o.detect)
            return runDetect(o);
        if (o.photo)
            return runPhoto(o);
        const bool fp16 = o.dtype == Dtype::Fp16;
        const bool verify = !o.verifyDir.empty();
        const NeuralNetConfig netCfg{ .wDefaultDtype = o.dtype, .oDefaultDtype = o.dtype };
        const fsw::RuntimeConfig rt{ .debug = verify };

        fsw::ArcNet arc(netCfg, {}, rt);
        fsw::GenNet gen(netCfg, {}, rt);
        printf("Loading SimSwap weights (%s)...\n", fp16 ? "FP16" : "FP32");
        loadWeights<"simswap">(arc);
        loadWeights<"simswap">(gen);
        applyFault(o.perturb, arc, gen);

        std::optional<fsw::Verifier> v;
        std::vector<float> src, tgt;
        if (verify)
        {
            v.emplace(o.verifyDir, fp16);
            src = v->load("src.crop");
            tgt = v->load("gen.in");
        }
        else
        {
            src = loadCrop(o.source);
            tgt = loadCrop(o.target);
        }

        // netArc
        const std::vector<float> arcIn = fsw::arcInput(src, 224u);
        Tensor arcInT = Tensor({ 1u, 3u, 112u, 112u }).setFloats(arcIn);
        Tensor emb, stem, layer[4];
        TensorRefDict arcOut{ { "out0", &emb } };
        if (verify)
        {
            arcOut["stem"] = &stem;
            for (int i = 0; i < 4; ++i)
                arcOut["layer" + std::to_string(i + 1)] = &layer[i];
        }
        arc({ { "in0", arcInT } }, arcOut);
        const std::vector<float> latent = fsw::l2Normalize(floats(emb));

        // generator
        Tensor genInT = Tensor({ 1u, 3u, 224u, 224u }).setFloats(tgt);
        Tensor latentT = Tensor({ 512u }).setFloats(latent);
        Tensor out;
        std::vector<std::pair<std::string, Tensor>> stages;
        TensorRefDict genOut{ { "out0", &out } };
        const std::vector<std::string> genStages = {
            "first",  "down1",  "down2",  "down3",  "block0", "block1", "block2", "block3",
            "block4", "block5", "block6", "block7", "block8", "up3",    "up2",    "up1"
        };
        stages.reserve(genStages.size());
        if (verify)
            for (const auto& s : genStages)
                genOut[s] = &stages.emplace_back(s, Tensor()).second;
        gen({ { "in0", genInT }, { "latent", latentT } }, genOut);
        const std::vector<float> face = floats(out);

        if (verify)
        {
            printf("\n=== Comparison with %s (%s) ===\n", o.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
            const auto& L = fsw::kLimits;
            v->checkMax("arc.in", arcIn, "arc.in", L.hostMax);
            v->check("arc.stem", floats(stem), "arc.stem", L.arc);
            for (int i = 0; i < 4; ++i)
            {
                const std::string k = "arc.layer" + std::to_string(i + 1);
                v->check(k, floats(layer[i]), k, L.arc);
            }
            v->check("arc.out", floats(emb), "arc.out", L.arc);
            v->check("latent", latent, "latent", L.arc);
            for (auto& [name, t] : stages)
                v->check("gen." + name, floats(t), "gen." + name, L.gen);
            v->checkOut(face, "gen.out");
            printf("\nVerification %s\n", v->passed() ? "PASSED" : "FAILED");
        }

        printf(
            "identity checksum %016llx, swapped face checksum %016llx (first values %.6f %.6f %.6f)\n",
            (unsigned long long)fnv1a(latent),
            (unsigned long long)fnv1a(face),
            face[0],
            face[1],
            face[2]);
        bool finite = true;
        for (float x : face)
            finite &= std::isfinite(x);
        printf("swapped face finite: %s\n", finite ? "yes" : "NO");

        if (!o.out.empty())
        {
            writePng(o.out, face, 224u);
            printf("wrote %s\n", o.out.c_str());
        }

        if (!o.raw.empty())
        {
            std::filesystem::create_directories(o.raw);
            auto dump = [&](const std::string& key, const std::vector<float>& x) {
                const std::string path = o.raw + "/" + key + ".f32";
                FILE* f = std::fopen(path.c_str(), "wb");
                const bool ok = f && std::fwrite(x.data(), sizeof(float), x.size(), f) == x.size();
                if (f)
                    std::fclose(f);
                if (!ok)
                    throw std::runtime_error("cannot write " + path);
            };
            dump("gen.out", face);
            if (verify)
            {
                dump("arc.stem", floats(stem));
                for (int i = 0; i < 4; ++i)
                    dump("arc.layer" + std::to_string(i + 1), floats(layer[i]));
                dump("arc.out", floats(emb));
                dump("latent", latent);
                for (auto& [name, t] : stages)
                    dump("gen." + name, floats(t));
            }
        }

        if (o.bench)
        {
            using clock = std::chrono::steady_clock;
            auto time = [&](auto&& fn) {
                for (int i = 0; i < 3; ++i)
                    fn();
                const auto t0 = clock::now();
                for (uint32_t i = 0; i < o.bench; ++i)
                    fn();
                return std::chrono::duration<double, std::milli>(clock::now() - t0).count() / o.bench;
            };
            const double ta = time([&] { arc({ { "in0", arcInT } }, { { "out0", &emb } }); });
            const double tg = time([&] { gen({ { "in0", genInT }, { "latent", latentT } }, { { "out0", &out } }); });
            printf("bench (%u runs, %s): netArc %.2f ms, generator %.2f ms\n", o.bench, fp16 ? "FP16" : "FP32", ta, tg);
        }
        return (verify && !v->passed()) ? 1 : 0;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
