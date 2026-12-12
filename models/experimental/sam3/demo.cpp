/*=============================================================================
  Written by   (contributor)
  Task         SAM 3 image detector — finds every instance of a text concept in
               one image: masks, boxes and scores, as Hugging Face's
               post_process_instance_segmentation returns them; or compares
               itself stage by stage with Hugging Face transformers' Sam3Model.
                 demo-sam3 [--image path] [--prompt text] [--fp32 | --mixed]
                           [--threshold t] [--mask-threshold t] [--out out.png]
                           [--verify dir] [--variant sam3|tiny] [--ckpt dir]
                           [--tokenizer tokenizer.json] [--repeats n]
                           [--perturb rope|rpb|swap-queries|flip-label] [--profile]
                           [--exemplar x1,y1,x2,y2[,label] ...]
                 demo-sam3 --point x,y[,label] [--point ...] [--box x1,y1,x2,y2]
                           [--multimask] [--image path] [--out out.png] [--fp32]
               --exemplar   an exemplar box for the concept prompt (PCS, the
                            geometry encoder): image pixels, label 1 positive
                            (default: "more like this") or 0 negative ("not
                            this"); repeatable, with --prompt or alone (--prompt
                            "": the box-only prompt, read as "visual")
               --point      a click (the interactive head): image pixels, label 1
                            positive (default; an app's tap) or 0 negative (a
                            long-press); repeatable. --box: a drag. Prints the
                            masks' predicted IoU and writes the best mask with --out.
               --verify on a click golden (sam3-tracker-reference.py) compares the
                            click head stage by stage.
               --fp32       weights and activations in FP32; FP16 (load-time
                            cast of the FP32 weights) if left out
               --mixed      FP16 weights (load-time cast), FP32 activations
                            between nodes; verified on the FP16 limits
               --threshold  score threshold, sigmoid(logit) x sigmoid(presence)
                            (default 0.5, the official predictor's; HF's is 0.3)
               --out        writes out.png (the image with the masks and boxes)
                            and out.json (scores, xyxy pixel boxes, COCO
                            uncompressed-RLE masks, presence)
               --verify     compare every stage with sam3-reference.py's dump in
                            dir (image.png, prompt.txt, reference.safetensors);
                            the threshold comes from there. Exits 1 on a mismatch.
               --variant    tiny: tiny-random/sam3 (random weights, tiny widths)
               --profile    per-node GPU times of the ViT + FPN net (timestamp
                            queries). Not on Mesa KosmicKrisp (macOS): its
                            timestamps read garbage, and any timestamp in the
                            full-size ViT's command buffer loses the device
                            (ERROR_DEVICE_LOST); the run without --profile
                            records no query and is unaffected. There, set
                            VAI_NODE_TIMING=1: host time per node instead.
               --perturb    a deliberate fault --verify must catch: the ViT's RoPE
                            pairs left in HF's order, the decoder's BoxRPB zeroed,
                            or (swap-queries) the outputs of the two best-scored
                            distinct objects swapped between their queries (a
                            reordering the duplicate-query matching must not hide),
                            or (flip-label) every exemplar box's label flipped
  Assets       data/ckpts/sam3/facebook-sam3.1/model.safetensors (gated, SAM
               License: accept the terms at huggingface.co/facebook/sam3.1,
               then prepare-assets.py, which remaps sam3.1_multiplex.pt's
               detector tensors; --ckpt data/ckpts/sam3/facebook-sam3 runs
               SAM 3.0), data/ckpts/sam3/tiny-random-sam3/, and
               data/tokenizers/sam3/tokenizer.json (CLIP's).
=============================================================================*/

#include "sam3.h"
#include "verify.h"
#include "vai/utils/time-checker.h"
#include "vai/utils/tokenizer.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "vai/utils/stb_image.h"
#include "vai/utils/stb_image_write.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
    // windows.h first: psapi.h needs its types
    #include <psapi.h>
#else
    #include <sys/resource.h>
#endif


using namespace vai;
namespace s3 = model::experimental::sam3;


struct Options
{
    Dtype dtype = Dtype::Fp16;          // activations
    Dtype weightDtype = Dtype::Fp16;
    std::string variant = "sam3";
    std::string dataDir = VAI_DATA_DIR;
    std::string ckptDir, tokenizerPath, verifyDir, outPath, perturb;
    std::string imagePath, prompt = "dog";
    float threshold = 0.5f, maskThreshold = 0.5f;
    int repeats = 3;
    bool profile = false;
    std::vector<float> points;   // --point: x, y
    std::vector<int> labels;
    std::vector<float> box;      // --box
    std::vector<float> exemplars;        // --exemplar: x1, y1, x2, y2
    std::vector<int> exemplarLabels;
    bool multimask = false;
};

std::vector<float> parseFloats(const std::string& text)
{
    std::vector<float> v;
    size_t at = 0;
    while (at <= text.size())
    {
        const size_t comma = text.find(',', at);
        v.push_back(std::stof(text.substr(at, comma - at)));
        if (comma == std::string::npos)
            break;
        at = comma + 1;
    }
    return v;
}

Options parseOptions(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc)
                throw std::invalid_argument(arg + " needs a value");
            return argv[i];
        };
        if (arg == "--fp32")
            o.dtype = o.weightDtype = Dtype::Fp32;
        else if (arg == "--mixed")
            o.dtype = Dtype::Fp32, o.weightDtype = Dtype::Fp16;
        else if (arg == "--image")
            o.imagePath = value();
        else if (arg == "--prompt")
            o.prompt = value();
        else if (arg == "--threshold")
            o.threshold = std::stof(value());
        else if (arg == "--mask-threshold")
            o.maskThreshold = std::stof(value());
        else if (arg == "--out")
            o.outPath = value();
        else if (arg == "--verify")
            o.verifyDir = value();
        else if (arg == "--variant")
            o.variant = value();
        else if (arg == "--ckpt")
            o.ckptDir = value();
        else if (arg == "--tokenizer")
            o.tokenizerPath = value();
        else if (arg == "--data")
            o.dataDir = value();
        else if (arg == "--repeats")
            o.repeats = std::max(1, std::stoi(value()));
        else if (arg == "--profile")
            o.profile = true;
        else if (arg == "--perturb")
            o.perturb = value();
        else if (arg == "--point")
        {
            const std::vector<float> v = parseFloats(value());
            if (v.size() != 2 && v.size() != 3)
                throw std::invalid_argument("--point x,y[,label]");
            o.points.push_back(v[0]);
            o.points.push_back(v[1]);
            o.labels.push_back(v.size() == 3 ? int(v[2]) : 1);
        }
        else if (arg == "--box")
        {
            o.box = parseFloats(value());
            if (o.box.size() != 4)
                throw std::invalid_argument("--box x1,y1,x2,y2");
        }
        else if (arg == "--exemplar")
        {
            const std::vector<float> v = parseFloats(value());
            if (v.size() != 4 && v.size() != 5)
                throw std::invalid_argument("--exemplar x1,y1,x2,y2[,label]");
            o.exemplars.insert(o.exemplars.end(), v.begin(), v.begin() + 4);
            o.exemplarLabels.push_back(v.size() == 5 ? int(v[4]) : 1);
        }
        else if (arg == "--multimask")
            o.multimask = true;
        else
            throw std::invalid_argument("unknown option " + arg);
    }
    if (o.variant != "sam3" && o.variant != "tiny")
        throw std::invalid_argument("--variant sam3 or tiny");
    static const char* faults[] = { "",        "rope",     "rpb",      "swap-queries",  "swap-xy",
                                    "pe-scale", "image-pe", "add-no-memory", "flip-label" };
    if (std::find(std::begin(faults), std::end(faults), o.perturb) == std::end(faults))
        throw std::invalid_argument("unknown --perturb " + o.perturb);
    if (o.imagePath.empty())
        o.imagePath = o.dataDir + "/images/dog.jpg";
    return o;
}

// Tags group nodes by kernel shape, so the 32 blocks collapse to one row per kind.
void setProfileTags(s3::VisionNet& net, const s3::ModelConfig& cfg)
{
    const std::string D = std::to_string(cfg.vision.embedDim), F = std::to_string(cfg.vision.ffnHiddenDim);
    auto& bb = net.backbone;
    bb.patchEmbed.perPatches.setProfileTag("PatchEmbedding permute");
    bb.patchEmbed.project.setProfileTag("PatchEmbedding Linear");
    bb.lnPre.setProfileTag("LayerNorm");
    for (size_t i = 0; i < bb.blocks.size(); ++i)
    {
        auto& b = bb.blocks[i];
        const std::string kind = bb.isGlobal[i] ? "global." : "window.";
        b.norm1.setProfileTag("LayerNorm");
        b.norm2.setProfileTag("LayerNorm");
        b.mhAttn.projQ.setProfileTag("Linear [" + D + "x" + D + "]");
        b.mhAttn.projK.setProfileTag("Linear [" + D + "x" + D + "]");
        b.mhAttn.projV.setProfileTag("Linear [" + D + "x" + D + "]");
        b.mhAttn.perQ.setProfileTag("Permute qkv");
        b.mhAttn.perK.setProfileTag("Permute qkv");
        b.mhAttn.perV.setProfileTag("Permute qkv");
        if (b.mhAttn.cacheMgr)
            b.mhAttn.cacheMgr->setProfileTag(kind + "CacheManager (RoPE)");
        b.mhAttn.attn.setProfileTag(kind + "Attention");
        b.mhAttn.projOut.setProfileTag("Linear [" + D + "x" + D + "]");
        b.ffn.fc1.setProfileTag("Linear [" + D + "x" + F + "]");
        b.ffn.fc2.setProfileTag("Linear [" + F + "x" + D + "]");
    }
    for (auto* f : { &net.fpn0, &net.fpn1, &net.fpn2 })
    {
        for (auto& u : f->ups)
            u.proj.setProfileTag("FPN up-conv Linear");
        f->proj1.setProfileTag("FPN proj1 Linear");
        f->proj2.setProfileTag("FPN proj2 Conv3x3");
    }
}

std::string readText(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open " + path);
    return { std::istreambuf_iterator<char>(file), {} };
}

double peakResidentMiB()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return 0.0;
    return double(counters.PeakWorkingSetSize) / (1024.0 * 1024.0);
#else
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    #if defined(__APPLE__)
    return double(usage.ru_maxrss) / (1024.0 * 1024.0);
    #else
    return double(usage.ru_maxrss) / 1024.0;
    #endif
#endif
}

double msSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}


// out.json: HF's fields, the masks as COCO uncompressed RLE (column-major runs, 0 first).
void writeJson(const std::string& path, const s3::Detections& det, const std::string& prompt, const char* variant)
{
    std::ofstream f(path);
    if (!f)
        throw std::runtime_error("cannot write " + path);
    f << "{\n  \"model\": \"" << variant << "\",\n  \"prompt\": \"";
    for (char c : prompt)
        f << ((c == '"' || c == '\\') ? std::string("\\") + c : std::string(1, c));
    f << "\",\n  \"image_size\": [" << det.height << ", " << det.width << "],\n";
    f << "  \"presence\": " << det.presence << ",\n  \"instances\": [";
    for (size_t k = 0; k < det.instances.size(); ++k)
    {
        const auto& in = det.instances[k];
        f << (k ? ",\n" : "\n") << "    {\"query\": " << in.query << ", \"score\": " << in.score << ", \"box\": ["
          << in.box[0] << ", " << in.box[1] << ", " << in.box[2] << ", " << in.box[3] << "], \"mask\": {\"size\": ["
          << det.height << ", " << det.width << "], \"counts\": [";
        uint8_t cur = 0;
        size_t run = 0;
        bool first = true;
        for (uint32_t x = 0; x < det.width; ++x)
            for (uint32_t y = 0; y < det.height; ++y)
            {
                const uint8_t v = in.mask[size_t(y) * det.width + x];
                if (v != cur)
                {
                    f << (first ? "" : ", ") << run;
                    first = false;
                    run = 0;
                    cur = v;
                }
                ++run;
            }
        f << (first ? "" : ", ") << run << "]}}";
    }
    f << "\n  ],\n  \"license\": \"SAM 3 weights: SAM License (huggingface.co/facebook/sam3)\"\n}\n";
}

// out.png: each instance's mask tinted (alpha 0.5) and its box drawn.
void writeOverlay(const std::string& path, const std::string& imagePath, const s3::Detections& det)
{
    std::vector<float> rgb = utils::ImageProcessor(imagePath);   // HWC, 0 .. 255
    const uint32_t W = det.width, H = det.height;
    static const uint8_t palette[8][3] = { { 230, 25, 75 },  { 60, 180, 75 },  { 0, 130, 200 },  { 245, 130, 48 },
                                           { 145, 30, 180 }, { 70, 240, 240 }, { 240, 50, 230 }, { 210, 245, 60 } };
    std::vector<uint8_t> out(size_t(W) * H * 3);
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = uint8_t(std::clamp(rgb[i], 0.0f, 255.0f));
    for (size_t k = 0; k < det.instances.size(); ++k)
    {
        const auto& in = det.instances[k];
        const uint8_t* c = palette[k % 8];
        for (size_t p = 0; p < size_t(W) * H; ++p)
            if (in.mask[p])
                for (int ch = 0; ch < 3; ++ch)
                    out[p * 3 + ch] = uint8_t((out[p * 3 + ch] + c[ch]) / 2);
        const int x0 = std::clamp(int(in.box[0]), 0, int(W) - 1), x1 = std::clamp(int(in.box[2]), 0, int(W) - 1);
        const int y0 = std::clamp(int(in.box[1]), 0, int(H) - 1), y1 = std::clamp(int(in.box[3]), 0, int(H) - 1);
        auto put = [&](int x, int y) {
            for (int ch = 0; ch < 3; ++ch)
                out[(size_t(y) * W + x) * 3 + ch] = c[ch];
        };
        for (int x = x0; x <= x1; ++x)
            put(x, y0), put(x, y1);
        for (int y = y0; y <= y1; ++y)
            put(x0, y), put(x1, y);
    }
    if (!stbi_write_png(path.c_str(), int(W), int(H), 3, out.data(), int(W) * 3))
        throw std::runtime_error("cannot write " + path);
}


// --perturb swap-queries: the top-scored query's outputs (logit, box, mask) traded with those of
// the best-scored query on another object (a box edge more than 10 px away; not a duplicate
// query). Their scores may be within the FP16 limit of each other (heldout-c: 0.860 / 0.857):
// only the query pairing can tell.
void swapDistinctQueries(s3::Outputs& o, uint32_t W, uint32_t H)
{
    const size_t Q = o.logits.size(), plane = size_t(o.maskSize) * o.maskSize;
    const float scale[4] = { float(W), float(H), float(W), float(H) };
    auto far = [&](size_t a, size_t b) {
        for (int k = 0; k < 4; ++k)
            if (std::abs(o.boxes[a * 4 + k] - o.boxes[b * 4 + k]) * scale[k] > 10.0f)
                return true;
        return false;
    };
    const size_t a = size_t(std::max_element(o.logits.begin(), o.logits.end()) - o.logits.begin());
    size_t b = Q;
    for (size_t q = 0; q < Q; ++q)
        if (q != a && far(a, q) && (b == Q || o.logits[q] > o.logits[b]))
            b = q;
    if (b == Q)
        throw std::runtime_error("--perturb swap-queries: no second object");
    printf("Deliberate fault: queries %zu and %zu swapped (sigmoid(logit) %.4f, %.4f)\n", a, b,
           s3::sigmoid(o.logits[a]), s3::sigmoid(o.logits[b]));
    std::swap(o.logits[a], o.logits[b]);
    std::swap_ranges(o.boxes.begin() + a * 4, o.boxes.begin() + a * 4 + 4, o.boxes.begin() + b * 4);
    std::swap_ranges(o.masks.begin() + a * plane, o.masks.begin() + (a + 1) * plane, o.masks.begin() + b * plane);
}


void verifyStages(s3::Verifier& v, s3::Detector& det, const s3::Outputs& o, const s3::Detections& dets, float threshold)
{
    const auto& m = det.cfg;
    const auto& L = s3::kLimits;
    const uint32_t G = m.grid(), D = m.vision.embedDim, F = m.fpnDim, M = m.maskSize();
    auto& st = det.stages;
    auto f = [](const vai::Tensor& t) { return s3::toFloats(t); };

    printf("\n=== Comparison (%s), network ===\n", v.fp16() ? "FP16" : "FP32");
    v.check("ViT ln_pre", s3::unwindow(f(st.lnPre), G, m.window, D), "vit_ln_pre", L.vit);
    for (auto& [i, t] : st.blocks)
    {
        const bool global = std::find(m.globalBlocks.begin(), m.globalBlocks.end(), i) != m.globalBlocks.end();
        const std::string name = "ViT block " + std::to_string(i) + (global ? " (global)" : " (window)");
        const std::string key = "vit_layer_" + std::to_string(i);
        if (v.has(key))
            v.check(name.c_str(), s3::unwindow(f(t), G, m.window, D), key, L.vit);
    }
    v.check("ViT output", f(st.vit), "vit_out", L.vit);
    v.check("FPN 4x (288)", f(st.fpn0), "fpn_0", L.fpn);
    v.check("FPN 2x (144)", f(st.fpn1), "fpn_1", L.fpn);
    v.check("FPN 1x (72)", f(st.fpn2), "fpn_2", L.fpn);
    v.check("CLIP last_hidden_state", f(st.textHidden), "text_hidden", L.text);
    v.check("text features (256)", f(st.text), "text_feats", L.text);
    if (v.has("geo_feats"))
    {
        v.check("exemplar roi_align (7 x 7)", f(st.geoRoi), "geo_roi", L.geometry);
        v.check("geometry encoder output", f(st.geoFeats), "geo_feats", L.geometry);
        v.check("prompt (text + geometry)", f(st.prompt), "prompt_feats", L.geometry);
    }
    v.check("DETR encoder layer 0", f(st.enc0), "enc_layer_0", L.encoder);
    v.check("DETR encoder output", f(st.memory), "enc_layer_" + std::to_string(m.encoderLayers - 1), L.encoder);
    v.check("mask decoder prompt attn", f(st.maskEnc), "mask_enc", L.encoder);
    v.check("pixel embed (288)", f(st.pixelEmbed), "pixel_embed", L.encoder);
    v.check("instance embed (288)", s3::transpose(f(st.instance), size_t(M) * M, F), "instance_embed", L.encoder);
    {
        const std::vector<float> qp = f(st.queryPos0);   // row 0 is the presence token's zeros
        v.check("decoder query_pos 0", { qp.begin() + m.dim, qp.end() }, "dec_query_pos_0", L.decoder);
    }
    const std::vector<float> refBoxes = v.load("dec_boxes"), refPresence = v.load("dec_presence");
    const size_t QB = size_t(m.queries) * 4;
    for (uint32_t i = 0; i < m.decoderLayers; ++i)
    {
        const std::string n = "decoder layer " + std::to_string(i);
        v.check(n.c_str(), f(st.decHidden[i]), "dec_hidden_" + std::to_string(i), L.decoder);
        const std::string nb = "  boxes " + std::to_string(i);
        v.checkMaxAbs(
            nb.c_str(), st.decBoxes[i], { refBoxes.begin() + i * QB, refBoxes.begin() + (i + 1) * QB }, L.boxes, "dec_boxes",
            i * QB, QB);
        const std::string np = "  presence " + std::to_string(i);
        v.checkMaxAbs(np.c_str(), { st.decPresence[i] }, { refPresence[i] }, L.logits, "dec_presence", i, 1);
    }
    v.check("decoder queries (normed)", f(st.normed), "dec_queries", L.decoder);

    printf("\n=== Comparison (%s), outputs ===\n", v.fp16() ? "FP16" : "FP32");
    // Per query from here on, through the duplicate-query matching (verify.h).
    v.matchDuplicates(o.logits, o.presence, dets.width, dets.height, threshold);
    const std::vector<float> refLogits = v.matched(v.load("pred_logits"), 1);
    const std::vector<float> refOutBoxes = v.matched(v.load("pred_boxes"), 4);
    v.checkMaxAbs("pred_logits", o.logits, refLogits, L.logits, "pred_logits");
    v.checkMaxAbs("presence_logits", { o.presence }, v.load("presence_logits"), L.logits, "presence_logits");
    v.checkMaxAbs("pred_boxes (xyxy)", o.boxes, refOutBoxes, L.boxes, "pred_boxes");
    {
        // Where the worst box and logit sit: a query far under the threshold moves the
        // all-query max without changing a detection.
        const float presence = s3::sigmoid(v.load("presence_logits")[0]);
        auto worst = [&](const char* what, const std::vector<float>& a, const std::vector<float>& b, size_t per) {
            size_t at = 0;
            for (size_t i = 1; i < a.size(); ++i)
                if (std::abs(a[i] - b[i]) > std::abs(a[at] - b[at]))
                    at = i;
            const size_t q = at / per;
            printf("         worst %-6s query %3zu: |diff| %.3e, reference score %.4f\n", what, q,
                   std::abs(a[at] - b[at]), s3::sigmoid(refLogits[q]) * presence);
        };
        worst("logit", o.logits, refLogits, 1);
        worst("box", o.boxes, refOutBoxes, 4);
    }
    v.check("pred_masks", o.masks, "pred_masks", L.masks, size_t(o.maskSize) * o.maskSize);
    v.check("semantic_seg", f(det.semantic()), "semantic_seg", L.masks);
}


// Click mode: --point / --box on an image, or --verify on a click golden.
int runClicks(Options o, const s3::ModelConfig& cfg, std::optional<s3::Verifier>& verifier, const s3::hf::Faults& faults)
{
    const bool fp16 = o.weightDtype == Dtype::Fp16;
    const auto& CL = s3::kClickLimits;
    printf("\nLoading SAM 3 click head (%s, %s) from %s ...\n", cfg.variant, fp16 ? "FP16" : "FP32", o.ckptDir.c_str());
    s3::Detector det(cfg, o.weightDtype, o.dtype);
    det.keepStages = verifier.has_value();
    const double rss0 = peakResidentMiB();
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        det.load(vai::Checkpoint(o.ckptDir), faults);
    }
    if (!det.hasClickHead())
        throw std::runtime_error("the checkpoint has no click head (reconvert with prepare-assets.py)");
    if (verifier)
        o.imagePath = o.verifyDir + "/image.png";
    det.setImage(o.imagePath);
    const double rssImage = peakResidentMiB();
    printf("Image: %s; ViT + FPN %.1f ms\n", o.imagePath.c_str(), det.timings.vision);
    det.prepareClicks();
    printf("Click head neck (once per image): %.1f ms\n", det.timings.trackerNeck);
    auto f = [](const vai::Tensor& t) { return s3::toFloats(t); };

    struct Spec
    {
        std::vector<float> points, box;
        std::vector<int> labels;
        bool multimask;
        int refine;
    };
    std::vector<Spec> specs;
    if (verifier)
    {
        auto& v = *verifier;
        printf("\n=== Click head comparison with %s (%s) ===\n", o.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
        v.checkMax("image-wide PE (host)", det.clickStages.imagePe, v.load("image_pe"), CL.hostMax);
        v.check("neck conv_s0 (288)", f(det.clickStages.s0), "trk_feat_s0", CL.neck);
        v.check("neck conv_s1 (144)", f(det.clickStages.s1), "trk_feat_s1", CL.neck);
        v.check("neck 72", f(det.clickStages.embed), "trk_embed", CL.neck);
        const int n = int(v.load("click_count")[0]);
        for (int i = 0; i < n; ++i)
        {
            const std::string p = "c" + std::to_string(i) + "_";
            Spec sp;
            const std::vector<float> pts = v.load(p + "points"), opts = v.load(p + "opts");
            for (size_t k = 0; k + 3 <= pts.size(); k += 3)
            {
                sp.points.push_back(pts[k]);
                sp.points.push_back(pts[k + 1]);
                sp.labels.push_back(int(pts[k + 2]));
            }
            sp.box = v.load(p + "box");
            sp.multimask = opts[0] != 0;
            sp.refine = int(opts[1]);
            specs.push_back(sp);
        }
    }
    else
        specs.push_back({ o.points, o.box, o.labels, o.multimask, -1 });

    std::vector<s3::Click> clicks;
    for (size_t i = 0; i < specs.size(); ++i)
    {
        const Spec& sp = specs[i];
        std::vector<float> prev;
        if (sp.refine >= 0)
            prev = clicks.at(sp.refine).logits(clicks[sp.refine].best());
        const s3::Click c = det.click(sp.points, sp.labels, sp.box.empty() ? nullptr : sp.box.data(), sp.multimask,
                                      sp.refine >= 0 ? &prev : nullptr);
        printf("\nclick %zu: %zu points%s%s%s -> %u mask(s), %.1f ms\n", i, sp.labels.size(),
               sp.box.empty() ? "" : " + box", sp.multimask ? ", multimask" : "", sp.refine >= 0 ? ", refined" : "",
               c.count(), det.timings.click);
        for (uint32_t k = 0; k < c.count(); ++k)
        {
            size_t area = 0;
            for (uint8_t b : c.mask(k))
                area += b;
            printf("  mask %u (token %u): predicted IoU %.4f, %zu px\n", k, c.tokens[k], c.iou[k], area);
        }
        printf("  object score logit %.3f\n", c.objectScore);
        if (verifier)
        {
            auto& v = *verifier;
            auto& st = det.clickStages;
            const std::string p = "c" + std::to_string(i) + "_";
            v.checkMax((p + "sparse (host)").c_str(), st.sparse, v.load(p + "sparse"), CL.hostMax);
            if (sp.refine >= 0)
                v.check((p + "dense (mask prompt)").c_str(), f(st.dense), p + "dense", CL.dense);
            v.check((p + "two-way queries").c_str(), f(st.queries), p + "queries", CL.twoWay);
            v.check((p + "two-way keys").c_str(), f(st.keys), p + "keys", CL.twoWay);
            v.check((p + "upscaled").c_str(), f(st.upscaled), p + "upscaled", CL.head);
            v.check((p + "hypernetworks").c_str(), f(st.hyper), p + "hyper", CL.head);
            v.check((p + "masks (4 tokens)").c_str(), st.masksAll, p + "masks_all", CL.masks);
            v.checkMaxAbs((p + "IoU (4 tokens)").c_str(), st.iouAll, v.load(p + "iou_all"), CL.iou, p + "iou_all");
            v.checkMaxAbs((p + "object score").c_str(), { c.objectScore }, v.load(p + "obj"), CL.obj, p + "obj");
            std::vector<std::vector<uint8_t>> masks;
            for (uint32_t k = 0; k < c.count(); ++k)
                masks.push_back(c.mask(k));
            v.checkClick(p, c.tokens, masks, v.load(p + "stability")[0]);
        }
        clicks.push_back(c);
    }

    // Timing: every click again, the image and the click head's neck cached (decoder only).
    {
        const int n = std::max(o.repeats, 3);
        printf("\n=== Click timing (image and neck cached; mean of %d after the runs above) ===\n", n);
        for (size_t i = 0; i < specs.size(); ++i)
        {
            const Spec& sp = specs[i];
            std::vector<float> prev;
            if (sp.refine >= 0)
                prev = clicks.at(sp.refine).logits(clicks[sp.refine].best());
            double total = 0, lo = 1e30;
            for (int r = 0; r < n; ++r)
            {
                det.click(sp.points, sp.labels, sp.box.empty() ? nullptr : sp.box.data(), sp.multimask,
                          sp.refine >= 0 ? &prev : nullptr);
                total += det.timings.click;
                lo = std::min(lo, det.timings.click);
            }
            printf("  click %zu (%zu points%s%s%s): %.1f ms mean, %.1f ms min\n", i, sp.labels.size(),
                   sp.box.empty() ? "" : " + box", sp.multimask ? ", multimask" : "", sp.refine >= 0 ? ", refined" : "",
                   total / n, lo);
        }
        printf("Click head neck (once per image): %.1f ms\n", det.timings.trackerNeck);
        printf("Peak resident memory: %.0f MiB (after setImage %.0f, before load %.0f)\n", peakResidentMiB(), rssImage,
               rss0);
    }
    if (!o.outPath.empty() && !clicks.empty())
    {
        const s3::Click& c = clicks.back();
        s3::Detections d{ .width = c.width, .height = c.height };
        s3::Instance in{ .query = c.tokens[c.best()], .score = c.iou[c.best()] };
        in.mask = c.mask(c.best());
        float x0 = float(c.width), y0 = float(c.height), x1 = 0, y1 = 0;
        for (uint32_t y = 0; y < c.height; ++y)
            for (uint32_t x = 0; x < c.width; ++x)
                if (in.mask[size_t(y) * c.width + x])
                    x0 = std::min(x0, float(x)), y0 = std::min(y0, float(y)), x1 = std::max(x1, float(x)),
                    y1 = std::max(y1, float(y));
        in.box[0] = x0, in.box[1] = y0, in.box[2] = x1, in.box[3] = y1;
        d.instances.push_back(std::move(in));
        std::string base = o.outPath;
        if (base.ends_with(".png"))
            base = base.substr(0, base.rfind('.'));
        writeOverlay(base + ".png", o.imagePath, d);
        printf("Wrote %s.png (the best mask)\n", base.c_str());
    }
    return verifier ? (verifier->finish() ? 0 : 1) : 0;
}


int run(Options o)
{
    const bool fp16 = o.weightDtype == Dtype::Fp16;   // FP16 or mixed: judged on the FP16 limits
    const char* precision = o.dtype == o.weightDtype ? (fp16 ? "FP16" : "FP32") : "mixed: FP16 weights, FP32 activations";
    const s3::ModelConfig cfg = o.variant == "tiny" ? s3::ModelConfig::tinyRandom() : s3::ModelConfig::sam3();
    if (o.ckptDir.empty())
        o.ckptDir = o.dataDir + "/ckpts/sam3/" + cfg.variant;
    if (o.tokenizerPath.empty())
        o.tokenizerPath = o.dataDir + "/tokenizers/sam3/tokenizer.json";

    std::optional<s3::Verifier> verifier;
    const s3::hf::Faults clickFaults = { .swapXY = o.perturb == "swap-xy",
                                         .peScale = o.perturb == "pe-scale",
                                         .imagePe = o.perturb == "image-pe",
                                         .addNoMemory = o.perturb == "add-no-memory" };
    if (!o.verifyDir.empty())
    {
        verifier.emplace(o.verifyDir, fp16);
        if (verifier->has("click_count"))
        {
            if (!o.perturb.empty())
                printf("Deliberate fault: %s\n", o.perturb.c_str());
            return runClicks(o, cfg, verifier, clickFaults);
        }
        o.imagePath = o.verifyDir + "/image.png";
        o.prompt = readText(o.verifyDir + "/prompt.txt");
        o.exemplars.clear();
        o.exemplarLabels.clear();
        if (verifier->has("exemplar_boxes"))
        {
            o.exemplars = verifier->load("exemplar_boxes");
            for (float l : verifier->load("input_boxes_labels"))
                o.exemplarLabels.push_back(int(l));
        }
        const std::vector<float> t = verifier->load("post_threshold");
        o.threshold = t[0];
        o.maskThreshold = t[1];
    }
    if (!o.labels.empty() || !o.box.empty())
        return runClicks(o, cfg, verifier, clickFaults);
    const s3::hf::Faults faults = { .ropePairs = o.perturb == "rope", .noRpb = o.perturb == "rpb" };
    if (!o.perturb.empty())
        printf("Deliberate fault: %s\n", o.perturb.c_str());
    if (o.prompt.empty() && o.exemplarLabels.empty())
        throw std::invalid_argument("--prompt \"\" needs --exemplar boxes");
    if (o.perturb == "flip-label")
    {
        if (o.exemplarLabels.empty())
            throw std::invalid_argument("--perturb flip-label needs exemplar boxes");
        for (int& l : o.exemplarLabels)
            l = 1 - l;
    }

    std::vector<uint32_t> debugBlocks;
    if (verifier)
        for (float i : verifier->load("vit_layer_ids"))
            debugBlocks.push_back(uint32_t(i));

    printf("\nLoading SAM 3 (%s, %s) from %s ...\n", cfg.variant, precision, o.ckptDir.c_str());
    s3::Detector det(cfg, o.weightDtype, o.dtype, debugBlocks);
    if (o.profile)
        setProfileTags(det.visionNet(), cfg);
    det.keepStages = verifier.has_value();
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        det.load(vai::Checkpoint(o.ckptDir), faults);
    }
    utils::Tokenizer tokenizer(o.tokenizerPath);

    // Preprocess
    utils::ImageProcessor image(o.imagePath);
    const uint32_t W = image.outputWidth(), H = image.outputHeight();
    const std::vector<float> pixels = s3::imagePixels(image, cfg.imageSize);
    // A box-only prompt reads "visual", as Sam3Processor sets it (Detector::segment does the same).
    const std::string text = o.prompt.empty() ? s3::Detector::kVisualPrompt : o.prompt;
    const std::vector<uint32_t> ids = s3::promptIds(tokenizer, text, cfg.maxTokens);
    printf("Image: %s (%u x %u)\nPrompt: \"%s\" (%zu tokens)\n", o.imagePath.c_str(), W, H, text.c_str(), ids.size());
    det.setExemplars(o.exemplars, o.exemplarLabels);
    for (size_t k = 0; k < o.exemplarLabels.size(); ++k)
        printf("Exemplar %zu: [%.1f, %.1f, %.1f, %.1f] %s\n", k, o.exemplars[k * 4], o.exemplars[k * 4 + 1],
               o.exemplars[k * 4 + 2], o.exemplars[k * 4 + 3], o.exemplarLabels[k] ? "positive" : "negative");

    if (verifier)
    {
        printf("\n=== Comparison with %s (%s), host ===\n", o.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
        verifier->checkIds("prompt ids", ids);
        verifier->checkMax("pixels (1008, [-1, 1])", pixels, verifier->load("pixel_values"), 1e-5);
        verifier->checkMax(
            "FPN sine encoding", det.stages.posHwc, s3::transpose(verifier->load("fpn_pos_2"), cfg.fpnDim, cfg.tokens()),
            1e-5);
        if (verifier->has("input_boxes"))
        {
            // Labels: what the run reads (flip-label changes them; the outputs must then fail).
            std::vector<float> labels;
            for (int l : o.exemplarLabels)
                labels.push_back(float(l));
            verifier->checkMax("exemplar boxes (cxcywh)", s3::exemplarCxcywh(o.exemplars, W, H),
                               verifier->load("input_boxes"), 1e-6);
            printf("  (exemplar labels: ours");
            for (float l : labels)
                printf(" %.0f", l);
            printf(", reference");
            for (float l : verifier->load("input_boxes_labels"))
                printf(" %.0f", l);
            printf(")\n");
        }
    }

    // Warm-up, then the timed runs (image -> prompt -> detections)
    double total = 0;
    s3::Timings sum{};
    std::vector<float> first, last;
    // The warm-up takes the app's path, a decoded RGBA buffer (setImage(rgb, w, h, 4)); the
    // timed runs take the file's pixels. The determinism check (runs 0, N) holds them equal.
    int bw = 0, bh = 0, bc = 0;
    stbi_uc* rgba = stbi_load(o.imagePath.c_str(), &bw, &bh, &bc, 4);
    if (!rgba)
        throw std::runtime_error("cannot decode " + o.imagePath);
    for (int r = 0; r <= o.repeats; ++r)
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (r == 0)
        {
            det.setImage(rgba, uint32_t(bw), uint32_t(bh), 4);
            stbi_image_free(rgba);
        }
        else
            det.setImage(pixels, W, H);
        det.setPrompt(ids);
        const s3::Outputs& out = det.run();
        const double ms = msSince(t0);
        last = out.logits;
        last.insert(last.end(), out.boxes.begin(), out.boxes.end());
        last.insert(last.end(), out.masks.begin(), out.masks.end());
        last.push_back(out.presence);
        if (r == 0)
        {
            first = last;
            continue;   // warm-up: pipelines and recordings
        }
        total += ms;
        sum.vision += det.timings.vision, sum.text += det.timings.text, sum.encoder += det.timings.encoder;
        sum.decoder += det.timings.decoder, sum.masks += det.timings.masks, sum.geometry += det.timings.geometry;
    }
    const double n = o.repeats;
    printf(
        "\nForward (image + prompt -> %u queries, masks %u x %u): %.1f ms (mean of %d)\n"
        "  ViT + FPN %.1f  CLIP %.1f  geometry %.1f  encoder + pixel decoder %.1f  decoder (%u layers) %.1f  masks %.1f ms\n",
        cfg.queries, cfg.maskSize(), cfg.maskSize(), total / n, o.repeats, sum.vision / n, sum.text / n,
        sum.geometry / n, sum.encoder / n, cfg.decoderLayers, sum.decoder / n, sum.masks / n);
    // Another prompt on the same image: the ViT + FPN stay cached, CLIP onwards reruns.
    {
        double promptTotal = 0;
        for (int r = 0; r < o.repeats; ++r)
        {
            const auto t0 = std::chrono::steady_clock::now();
            det.setPrompt(ids);
            det.run();
            promptTotal += msSince(t0);
        }
        printf("Prompt on a cached image (CLIP + encoder + decoder + masks): %.1f ms (mean of %d)\n",
               promptTotal / n, o.repeats);
    }
    printf("Peak resident memory: %.0f MiB\n", peakResidentMiB());
    if (o.profile)
    {
        printf("\n=== ViT + FPN profile (GPU, mean per forward) ===\n");
        det.visionNet().printProfile();
    }

    s3::Outputs outs = det.outputs();
    if (o.perturb == "swap-queries")
        swapDistinctQueries(outs, W, H);
    const s3::Detections dets = s3::postProcess(outs.logits, outs.presence, outs.boxes, outs.masks, outs.maskSize,
                                                outs.maskSize, W, H, o.threshold, o.maskThreshold);
    printf("\n=== Detections (threshold %.2f, presence %.4f) ===\n", o.threshold, dets.presence);
    for (size_t k = 0; k < dets.instances.size(); ++k)
    {
        const auto& in = dets.instances[k];
        size_t area = 0;
        for (uint8_t b : in.mask)
            area += b;
        printf("  i%zu query %3u score %.4f box [%.1f, %.1f, %.1f, %.1f] mask %zu px\n", k, in.query, in.score,
               in.box[0], in.box[1], in.box[2], in.box[3], area);
    }
    uint64_t hash = 1469598103934665603ull;   // FNV-1a over the raw outputs' bits
    for (float x : last)
    {
        uint32_t bits;
        std::memcpy(&bits, &x, 4);
        for (int b = 0; b < 4; ++b)
            hash = (hash ^ ((bits >> (8 * b)) & 0xff)) * 1099511628211ull;
    }
    printf("  outputs checksum %016llx (logits, boxes, masks, presence)\n", (unsigned long long)hash);
    printf("  all finite: %s\n", s3::allFinite(last) ? "yes" : "NO");
    if (!o.outPath.empty())
    {
        std::string base = o.outPath;
        if (base.ends_with(".png") || base.ends_with(".json"))
            base = base.substr(0, base.rfind('.'));
        writeOverlay(base + ".png", o.imagePath, dets);
        writeJson(base + ".json", dets, o.prompt, cfg.variant);
        printf("Wrote %s.png and %s.json\n", base.c_str(), base.c_str());
    }
    if (!verifier)
        return 0;

    verifyStages(*verifier, det, outs, dets, o.threshold);
    printf("\n=== Comparison (%s), post-processing ===\n", fp16 ? "FP16" : "FP32");
    verifier->checkDetections(dets, o.threshold);
    verifier->checkFinite("finite (logits, boxes, masks)", last);
    verifier->checkDeterminism("determinism (runs 0, N)", first, last);
    return verifier->finish() ? 0 : 1;
}


int main(int argc, char** argv)
{
    try
    {
        return run(parseOptions(argc, argv));
    }
    catch (const std::exception& error)
    {
        fprintf(stderr, "demo-sam3: %s\n", error.what());
        return 2;
    }
}
