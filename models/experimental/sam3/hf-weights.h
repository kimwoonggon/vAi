/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/sam3/<ModelConfig::variant>/model.safetensors, the
               Hugging Face transformers checkpoint as published (facebook/sam3:
               FP32, keys under detector_model.; tiny-random/sam3: no prefix).
               The interactive head (point / box clicks) reads facebook/sam3's
               Sam3TrackerModel keys: tracker_neck.* and tracker_model.*
               (prompt_encoder, mask_decoder, no_memory_embedding).
               FP16 runs cast the FP32 weights at load time; nothing is stored.

               What the loader changes, all exact rearrangements:
               - ViT q / k rows, per head: HF turns (2i, 2i+1) pairs, x for i < Dh/4
                 and y after; vAi's Grid2D turns (d, d + Dh/2), the row for d < Dh/4
                 and the column after. Row d of vAi's head is HF's 2 p(d), row
                 d + Dh/2 is 2 p(d) + 1, p(d) = d + Dh/4 for d < Dh/4 else d - Dh/4.
                 The same permutation on q and k leaves q.k unchanged.
               - ViT RoPE frequencies: HF's inv_freq (float32 torch.pow); the global
                 blocks' positions x 24 / 72 folded into them.
               - the patch conv as a [D, 3*14*14] matrix, the 24 x 24 position table
                 tiled into its [5184, D] bias (window order: every tile the table).
               - ConvTranspose2d [Cin, Cout, 2, 2] as a Linear [(kh, kw, Cout), Cin]
                 with the bias repeated per (kh, kw); 1 x 1 convs as Linears.
               - the decoder's vision cross-attention q_proj x sqrt(Dh'/Dh) and the
                 BoxRPB MLPs' last layer x sqrt(Dh') (see group::RpbCrossAttention).
               - the click head: the mask prompt's 2 x 2 stride-2
                 convs [Co, Ci, 2, 2] as Linears over (kh, kw, Ci).
               - the geometry encoder (exemplar boxes): boxes_pool_project's 7 x 7
                 conv [D, C, 7, 7] as a Linear over (bin, C); boxes_direct_project
                 [D, 4], boxes_pos_enc_project [D, D + 2] and label_embed^T [D, 2]
                 side by side as one Linear [D, D + 8] (bias: the two projections'
                 summed), the host's box rows laid out to match.
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3_HF_WEIGHTS_H
#define EXPERIMENTAL_SAM3_HF_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <cmath>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::sam3::hf {

// Deliberate faults, for showing the verification catches them (demo --perturb).
struct Faults
{
    bool ropePairs = false;   // ViT q / k rows left in HF's order (interleaved pairs read as half-split)
    bool noRpb = false;       // the decoder's BoxRPB bias zeroed
    // The click head
    bool swapXY = false;      // points and box corners read as (y, x)
    bool peScale = false;     // the random Fourier matrix x 2 (a wrong scale)
    bool imagePe = false;     // the image-wide encoding from sam3.1's video-only image_pe_layer
    bool addNoMemory = false; // no_memory_embedding added to the 72 level (HF adds it to the dropped 0.5x level)
};


class Loader
{
    const vai::Checkpoint& ckpt_;
    std::string prefix_;

public:
    vai::Dtype wDt;
    Faults faults;
    static constexpr vai::Dtype fp32 = vai::Dtype::Fp32;

    Loader(const vai::Checkpoint& ckpt, vai::Dtype wDt, const Faults& faults = {})
    : ckpt_(ckpt)
    , prefix_(ckpt.contains("detector_model.text_projection.weight") ? "detector_model." : "")
    , wDt(wDt)
    , faults(faults)
    {
    }

    // The same checkpoint read at full key names (the click head's tracker_* keys).
    Loader unprefixed() const
    {
        Loader ld = *this;
        ld.prefix_.clear();
        return ld;
    }

    bool contains(const std::string& k) const { return ckpt_.contains(key(k)); }

    std::string key(const std::string& k) const { return prefix_ + k; }

    std::vector<float> floats(const std::string& k) const
    {
        const vai::Tensor t(ckpt_[key(k)], fp32);
        const float* v = static_cast<const float*>(t.hostData());
        return { v, v + t.numElements() };
    }

    vai::Tensor tensor(const std::string& k, vai::Dtype dt) const { return vai::Tensor(ckpt_[key(k)], dt); }

    void linear(vai::node::Linear& lin, const std::string& p, bool bias = true) const
    {
        lin["weight"] = tensor(p + ".weight", wDt);
        if (bias)
            lin["bias"] = tensor(p + ".bias", wDt);
    }

    // A Linear from rows scaled by s (W and b).
    void scaledLinear(vai::node::Linear& lin, const std::string& p, float s) const
    {
        std::vector<float> w = floats(p + ".weight"), b = floats(p + ".bias");
        for (float& v : w)
            v *= s;
        for (float& v : b)
            v *= s;
        const uint32_t out = uint32_t(b.size()), in = uint32_t(w.size() / b.size());
        lin["weight"] = vai::Tensor({ out, in }, wDt).setFloats(std::move(w));
        lin["bias"] = vai::Tensor({ out }, wDt).setFloats(std::move(b));
    }

    // A 1 x 1 conv [Co, Ci, 1, 1] as a Linear [Co, Ci].
    void pointwise(vai::node::Linear& lin, const std::string& p) const
    {
        std::vector<float> w = floats(p + ".weight"), b = floats(p + ".bias");
        const uint32_t out = uint32_t(b.size()), in = uint32_t(w.size() / b.size());
        lin["weight"] = vai::Tensor({ out, in }, wDt).setFloats(std::move(w));
        lin["bias"] = vai::Tensor({ out }, wDt).setFloats(std::move(b));
    }

    void conv(vai::node::Convolution& c, const std::string& p) const
    {
        c["weight"] = tensor(p + ".weight", wDt);
        c["bias"] = tensor(p + ".bias", wDt);
    }

    template <typename Norm> void norm(Norm& n, const std::string& p) const
    {
        n["scale"] = tensor(p + ".weight", fp32);
        n["shift"] = tensor(p + ".bias", fp32);
    }

    // A 2 x 2 stride-2 conv [Co, Ci, 2, 2] as a Linear [Co, (kh, kw, Ci)] on space-to-depth rows.
    void patchConv(vai::node::Linear& lin, const std::string& p) const
    {
        const std::vector<float> w = floats(p + ".weight"), b = floats(p + ".bias");
        const uint32_t co = uint32_t(b.size()), ci = uint32_t(w.size() / (4 * co));
        std::vector<float> lw(w.size());
        for (uint32_t o = 0; o < co; ++o)
            for (uint32_t c = 0; c < ci; ++c)
                for (uint32_t k = 0; k < 4; ++k)
                    lw[(size_t(o) * 4 + k) * ci + c] = w[(size_t(o) * ci + c) * 4 + k];
        lin["weight"] = vai::Tensor({ co, 4 * ci }, wDt).setFloats(std::move(lw));
        lin["bias"] = vai::Tensor({ co }, wDt).setFloats(b);
    }

    void mlp(group::Mlp& m, const std::string& p, const std::vector<std::string>& names) const
    {
        for (size_t i = 0; i < names.size(); ++i)
            linear(m.layers[i], p + "." + names[i]);
    }

    void mha(group::Mha& a, const std::string& p, const char* out = "o_proj") const
    {
        linear(a.projQ, p + ".q_proj");
        linear(a.projK, p + ".k_proj");
        linear(a.projV, p + ".v_proj");
        linear(a.projOut, p + "." + out);
    }

    // ConvTranspose2d(k 2, s 2) [Cin, Cout, 2, 2] as UpConv's Linear [(kh, kw, Cout), Cin].
    void upConv(group::UpConv& up, const std::string& p) const
    {
        const std::vector<float> w = floats(p + ".weight"), b = floats(p + ".bias");
        const uint32_t cout = uint32_t(b.size()), cin = uint32_t(w.size() / (4 * cout));
        std::vector<float> lw(size_t(4) * cout * cin), lb(4 * cout);
        for (uint32_t k = 0; k < 4; ++k)
            for (uint32_t co = 0; co < cout; ++co)
            {
                lb[k * cout + co] = b[co];
                for (uint32_t ci = 0; ci < cin; ++ci)
                    lw[(size_t(k) * cout + co) * cin + ci] = w[(size_t(ci) * cout + co) * 4 + k];
            }
        up.proj["weight"] = vai::Tensor({ 4 * cout, cin }, wDt).setFloats(std::move(lw));
        up.proj["bias"] = vai::Tensor({ 4 * cout }, wDt).setFloats(std::move(lb));
    }
};


// HF's ViT inv_freq: 1 / theta ** (arange(0, Dh/2, 2) / (Dh/2)), float32 (Dh/4 values).
inline std::vector<float> vitInvFreq(uint32_t Dh, float theta)
{
    const uint32_t half = Dh / 2;
    std::vector<float> f;
    for (uint32_t k = 0; k < half; k += 2)
        f.push_back(1.0f / std::pow(theta, float(k) / float(half)));
    return f;
}

// q / k rows of one ViT block in vAi's Grid2D order (see the header).
inline void permuteRopeRows(std::vector<float>& w, std::vector<float>& b, uint32_t D, uint32_t Dh)
{
    const uint32_t in = uint32_t(w.size() / b.size()), half = Dh / 2, span = Dh / 4;
    const std::vector<float> w0 = w, b0 = b;
    for (uint32_t h = 0; h < D / Dh; ++h)
        for (uint32_t c = 0; c < Dh; ++c)
        {
            const uint32_t d = c % half;
            const uint32_t pair = d < span ? d + span : d - span;
            const uint32_t src = h * Dh + 2 * pair + (c < half ? 0 : 1), dst = h * Dh + c;
            std::copy_n(w0.begin() + size_t(src) * in, in, w.begin() + size_t(dst) * in);
            b[dst] = b0[src];
        }
}


inline void loadVision(VisionNet& net, const ModelConfig& m, const Loader& ld)
{
    const std::string root = "vision_encoder.backbone.";
    const uint32_t D = m.vision.embedDim, Dh = m.vision.headDim, G = m.grid(), W = m.window;
    auto& bb = net.backbone;

    bb.patchEmbed.project["weight"] =
        vai::Tensor({ D, bb.patchEmbed.K }, ld.wDt).setFloats(ld.floats(root + "embeddings.patch_embeddings.projection.weight"));
    const std::vector<float> pos = ld.floats(root + "embeddings.position_embeddings");   // [W*W, D]
    std::vector<float> bias;
    bias.reserve(size_t(G) * G * D);
    for (uint32_t t = 0; t < (G / W) * (G / W); ++t)
        bias.insert(bias.end(), pos.begin(), pos.end());
    bb.patchEmbed.project["bias"] = vai::Tensor({ G * G, D }, Loader::fp32).setFloats(std::move(bias));
    ld.norm(bb.lnPre, root + "layer_norm");

    const std::vector<float> invFreq = vitInvFreq(Dh, m.vision.ropeCfg->base);
    const float globalScale = float(W) / float(G);   // HF: position_ids * (window / grid)
    for (uint32_t i = 0; i < m.vision.nBlocks; ++i)
    {
        const std::string p = root + "layers." + std::to_string(i) + ".";
        auto& block = bb.blocks[i];
        ld.norm(block.norm1, p + "layer_norm1");
        ld.norm(block.norm2, p + "layer_norm2");
        for (auto [lin, name] : { std::pair{ &block.mhAttn.projQ, "q_proj" }, std::pair{ &block.mhAttn.projK, "k_proj" } })
        {
            std::vector<float> w = ld.floats(p + "attention." + name + ".weight");
            std::vector<float> b = ld.floats(p + "attention." + name + ".bias");
            if (!ld.faults.ropePairs)
                permuteRopeRows(w, b, D, Dh);
            (*lin)["weight"] = vai::Tensor({ D, D }, ld.wDt).setFloats(std::move(w));
            (*lin)["bias"] = vai::Tensor({ D }, ld.wDt).setFloats(std::move(b));
        }
        ld.linear(block.mhAttn.projV, p + "attention.v_proj");
        ld.linear(block.mhAttn.projOut, p + "attention.o_proj");
        ld.linear(block.ffn.fc1, p + "mlp.fc1");
        ld.linear(block.ffn.fc2, p + "mlp.fc2");

        // Dh/2 frequencies, vAi's Grid2D reads freqs[d] for pair d (rows d < Dh/4, then columns).
        std::vector<float> freqs;
        for (uint32_t d = 0; d < Dh / 2; ++d)
            freqs.push_back(bb.isGlobal[i] ? invFreq[d % (Dh / 4)] * globalScale : invFreq[d % (Dh / 4)]);
        block.mhAttn.attn["freqs"] = vai::Tensor({ Dh / 2 }, Loader::fp32).setFloats(freqs);
        (*block.mhAttn.cacheMgr)["freqs"] = vai::Tensor({ Dh / 2 }, Loader::fp32).setFloats(freqs);
    }

    const std::string neck = "vision_encoder.neck.fpn_layers.";
    group::FpnLevel* levels[3] = { &net.fpn0, &net.fpn1, &net.fpn2 };
    for (uint32_t l = 0; l < 3; ++l)
    {
        const std::string p = neck + std::to_string(l) + ".";
        auto& lvl = *levels[l];
        for (size_t u = 0; u < lvl.ups.size(); ++u)
            ld.upConv(lvl.ups[u], p + "scale_layers." + std::to_string(2 * u));   // [1] is the GELU
        ld.pointwise(lvl.proj1, p + "proj1");
        ld.conv(lvl.proj2, p + "proj2");
    }
}

inline void loadText(TextNet& net, const ModelConfig& m, const Loader& ld)
{
    const std::string root = "text_encoder.text_model.";
    net.embedding["weight"] = ld.tensor(root + "embeddings.token_embedding.weight", ld.wDt);
    net.embedding["posWeight"] = ld.tensor(root + "embeddings.position_embedding.weight", ld.wDt);
    for (uint32_t i = 0; i < m.text.nBlocks; ++i)
    {
        const std::string p = root + "encoder.layers." + std::to_string(i) + ".";
        auto& block = net.clip.blocks[i];
        ld.norm(block.norm1, p + "layer_norm1");
        ld.norm(block.norm2, p + "layer_norm2");
        ld.mha(block.mhAttn, p + "self_attn", "out_proj");
        ld.linear(block.ffn.fc1, p + "mlp.fc1");
        ld.linear(block.ffn.fc2, p + "mlp.fc2");
    }
    ld.norm(net.clip.finalNorm, root + "final_layer_norm");
    ld.linear(net.projection, "text_projection");
    ld.linear(net.scoreMlp.fc1, "dot_product_scoring.text_mlp.layer1");
    ld.linear(net.scoreMlp.fc2, "dot_product_scoring.text_mlp.layer2");
    ld.norm(net.scoreNorm, "dot_product_scoring.text_mlp_out_norm");
}

inline void loadEncoder(EncoderNet& net, const ModelConfig& m, const Loader& ld)
{
    for (uint32_t i = 0; i < m.encoderLayers; ++i)
    {
        const std::string p = "detr_encoder.layers." + std::to_string(i) + ".";
        auto& layer = net.layers[i];
        ld.norm(layer.ln1, p + "layer_norm1");
        ld.norm(layer.ln2, p + "layer_norm2");
        ld.norm(layer.ln3, p + "layer_norm3");
        ld.mha(layer.selfAttn, p + "self_attn");
        ld.mha(layer.crossAttn, p + "cross_attn");
        ld.linear(layer.ffn.fc1, p + "mlp.fc1");
        ld.linear(layer.ffn.fc2, p + "mlp.fc2");
    }
    const std::string md = "mask_decoder.";
    ld.norm(net.promptNorm, md + "prompt_cross_attn_norm");
    ld.mha(net.promptAttn, md + "prompt_cross_attn");
    ld.conv(net.conv1, md + "pixel_decoder.conv_layers.0");
    ld.conv(net.conv2, md + "pixel_decoder.conv_layers.1");
    ld.norm(net.norm1, md + "pixel_decoder.norms.0");
    ld.norm(net.norm2, md + "pixel_decoder.norms.1");
    ld.conv(net.semantic, md + "semantic_projection");
    ld.pointwise(net.instance, md + "instance_projection");
}

inline void loadDecoderLayer(DecoderLayerNet& net, const ModelConfig& m, const Loader& ld, uint32_t i)
{
    const std::string d = "detr_decoder.";
    const std::string p = d + "layers." + std::to_string(i) + ".";
    auto& layer = net.layer;
    ld.mha(layer.selfAttn, p + "self_attn");
    ld.norm(layer.ln1, p + "self_attn_layer_norm");
    ld.mha(layer.textAttn, p + "text_cross_attn");
    ld.norm(layer.ln2, p + "text_cross_attn_layer_norm");
    auto& va = layer.visionAttn;
    const float Dh = float(m.headDim()), Dr = float(m.rpbHeadDim());
    ld.scaledLinear(va.projQ, p + "vision_cross_attn.q_proj", std::sqrt(Dr / Dh));
    ld.linear(va.projK, p + "vision_cross_attn.k_proj");
    ld.linear(va.projV, p + "vision_cross_attn.v_proj");
    ld.linear(va.projOut, p + "vision_cross_attn.o_proj");
    ld.norm(layer.ln3, p + "vision_cross_attn_layer_norm");
    ld.linear(layer.ffn.fc1, p + "mlp.fc1");
    ld.linear(layer.ffn.fc2, p + "mlp.fc2");
    ld.norm(layer.ln4, p + "mlp_layer_norm");

    ld.mlp(net.refPointHead, d + "ref_point_head", { "layer1", "layer2" });
    const float rpbScale = ld.faults.noRpb ? 0.0f : std::sqrt(Dr);
    for (auto [mlp, name] : { std::pair{ &net.rpb.mlpY, "box_rpb_embed_y" }, std::pair{ &net.rpb.mlpX, "box_rpb_embed_x" } })
    {
        ld.linear(mlp->layers[0], d + name + ".layer1");
        ld.scaledLinear(mlp->layers[1], d + name + ".layer2", rpbScale);
    }
    ld.norm(net.outputNorm, d + "output_layer_norm");
    ld.norm(net.presenceNorm, d + "presence_layer_norm");
    ld.mlp(net.boxHead, d + "box_head", { "layer1", "layer2", "layer3" });
    ld.mlp(net.presenceHead, d + "presence_head", { "layer1", "layer2", "layer3" });
    if (net.queryProj)
        ld.linear(*net.queryProj, "dot_product_scoring.query_proj");
    if (net.maskEmbedder)
        ld.mlp(*net.maskEmbedder, "mask_decoder.mask_embedder.layers", { "0", "1", "2" });
}

// The geometry encoder (exemplar boxes) --------------------------------------------------

inline bool hasGeometry(const Loader& ld)
{
    return ld.contains("geometry_encoder.cls_embed.weight");
}

inline void loadGeometryImage(GeometryImageNet& net, const Loader& ld)
{
    ld.norm(net.norm, "geometry_encoder.vision_layer_norm");
}

inline void loadGeometry(GeometryNet& net, const ModelConfig& m, const Loader& ld)
{
    const std::string g = "geometry_encoder.";
    const uint32_t D = m.dim, C = m.fpnDim, B = m.roiBins(), K = m.boxFeatures();
    {   // [D, C, R, R] -> [D, (bin, C)]
        const std::vector<float> w = ld.floats(g + "boxes_pool_project.weight");
        std::vector<float> lw(w.size());
        for (uint32_t o = 0; o < D; ++o)
            for (uint32_t c = 0; c < C; ++c)
                for (uint32_t k = 0; k < B; ++k)
                    lw[(size_t(o) * B + k) * C + c] = w[(size_t(o) * C + c) * B + k];
        net.poolProject["weight"] = vai::Tensor({ D, B * C }, ld.wDt).setFloats(std::move(lw));
        net.poolProject["bias"] = ld.tensor(g + "boxes_pool_project.bias", ld.wDt);
    }
    {   // [direct (4) | pos_enc (D + 2) | label (2)]
        const std::vector<float> direct = ld.floats(g + "boxes_direct_project.weight");
        const std::vector<float> pos = ld.floats(g + "boxes_pos_enc_project.weight");
        const std::vector<float> label = ld.floats(g + "label_embed.weight");   // [2, D]
        std::vector<float> b = ld.floats(g + "boxes_direct_project.bias");
        const std::vector<float> posBias = ld.floats(g + "boxes_pos_enc_project.bias");
        std::vector<float> w(size_t(D) * K);
        for (uint32_t o = 0; o < D; ++o)
        {
            float* row = w.data() + size_t(o) * K;
            std::copy_n(direct.begin() + size_t(o) * 4, 4, row);
            std::copy_n(pos.begin() + size_t(o) * (D + 2), D + 2, row + 4);
            row[4 + D + 2] = label[o];       // label 0: negative
            row[4 + D + 3] = label[D + o];   // label 1: positive
            b[o] += posBias[o];
        }
        net.boxProject["weight"] = vai::Tensor({ D, K }, ld.wDt).setFloats(std::move(w));
        net.boxProject["bias"] = vai::Tensor({ D }, ld.wDt).setFloats(std::move(b));
    }
    ld.linear(net.finalProj, g + "final_proj");
    ld.norm(net.promptNorm, g + "prompt_layer_norm");
    for (uint32_t i = 0; i < m.geometryLayers; ++i)
    {
        const std::string p = g + "layers." + std::to_string(i) + ".";
        auto& layer = net.layers[i];
        ld.norm(layer.ln1, p + "layer_norm1");
        ld.norm(layer.ln2, p + "layer_norm2");
        ld.norm(layer.ln3, p + "layer_norm3");
        ld.mha(layer.selfAttn, p + "self_attn");
        ld.mha(layer.crossAttn, p + "cross_attn");
        ld.linear(layer.ffn.fc1, p + "mlp.fc1");
        ld.linear(layer.ffn.fc2, p + "mlp.fc2");
    }
    ld.norm(net.outputNorm, g + "output_layer_norm");
    ld.linear(net.scoreMlp.fc1, "dot_product_scoring.text_mlp.layer1");
    ld.linear(net.scoreMlp.fc2, "dot_product_scoring.text_mlp.layer2");
    ld.norm(net.scoreNorm, "dot_product_scoring.text_mlp_out_norm");
}

// The click head ----------------------------------------------------------------------

inline void loadTrackerNeck(TrackerNeckNet& net, const ModelConfig& m, const Loader& detector)
{
    const Loader ld = detector.unprefixed();
    group::FpnLevel* levels[3] = { &net.fpn0, &net.fpn1, &net.fpn2 };
    for (uint32_t l = 0; l < 3; ++l)
    {
        const std::string p = "tracker_neck.fpn_layers." + std::to_string(l) + ".";
        auto& lvl = *levels[l];
        for (size_t u = 0; u < lvl.ups.size(); ++u)
            ld.upConv(lvl.ups[u], p + "scale_layers." + std::to_string(2 * u));
        ld.pointwise(lvl.proj1, p + "proj1");
        if (l < 2)
            ld.conv(lvl.proj2, p + "proj2");
    }
    // 72 level. Sam3TrackerModel.get_image_embeddings adds no_memory_embedding to
    // feature_maps[-1], but its neck returns four levels (scale_factors 4, 2, 1, 0.5), so the
    // embedding lands on the 0.5x level, which the zip with the three backbone_feature_sizes
    // then drops: in the reference the 72 level carries no no-memory term, and neither does
    // this port. (addNoMemory, a deliberate fault, adds it the way SAM 2 does.)
    std::vector<float> bias = ld.floats("tracker_neck.fpn_layers.2.proj2.bias");
    if (ld.faults.addNoMemory)
    {
        const std::vector<float> noMem = ld.floats("tracker_model.no_memory_embedding");
        for (size_t c = 0; c < bias.size(); ++c)
            bias[c] += noMem[c];
    }
    net.fpn2.proj2["weight"] = ld.tensor("tracker_neck.fpn_layers.2.proj2.weight", ld.wDt);
    net.fpn2.proj2["bias"] = vai::Tensor({ uint32_t(bias.size()) }, ld.wDt).setFloats(std::move(bias));
    ld.pointwise(net.convS0, "tracker_model.mask_decoder.conv_s0");
    ld.pointwise(net.convS1, "tracker_model.mask_decoder.conv_s1");
}

inline void loadClick(ClickNet& net, const ModelConfig& m, const Loader& detector)
{
    const Loader ld = detector.unprefixed();
    const std::string md = "tracker_model.mask_decoder.";
    for (uint32_t i = 0; i < m.trackerLayers; ++i)
    {
        const std::string p = md + "transformer.layers." + std::to_string(i) + ".";
        auto& b = net.blocks[i];
        ld.mha(b.selfAttn, p + "self_attn");
        ld.mha(b.t2i, p + "cross_attn_token_to_image");
        ld.mha(b.i2t, p + "cross_attn_image_to_token");
        ld.norm(b.ln1, p + "layer_norm1");
        ld.norm(b.ln2, p + "layer_norm2");
        ld.norm(b.ln3, p + "layer_norm3");
        ld.norm(b.ln4, p + "layer_norm4");
        ld.linear(b.mlp.fc1, p + "mlp.proj_in");
        ld.linear(b.mlp.fc2, p + "mlp.proj_out");
    }
    ld.mha(net.finalAttn, md + "transformer.final_attn_token_to_image");
    ld.norm(net.finalNorm, md + "transformer.layer_norm_final_attn");
    ld.upConv(net.upscale.up1, md + "upscale_conv1");
    ld.norm(net.upscale.norm, md + "upscale_layer_norm");
    ld.upConv(net.upscale.up2, md + "upscale_conv2");
    const std::vector<std::string> ffn = { "proj_in", "layers.0", "proj_out" };
    for (uint32_t i = 0; i < m.maskTokens; ++i)
        ld.mlp(net.hyper[i], md + "output_hypernetworks_mlps." + std::to_string(i), ffn);
    ld.mlp(net.iouHead, md + "iou_prediction_head", ffn);
    ld.mlp(net.objHead, md + "pred_obj_score_head", ffn);
}

inline void loadMaskEmbed(MaskEmbedNet& net, const Loader& detector)
{
    const Loader ld = detector.unprefixed();
    const std::string p = "tracker_model.prompt_encoder.mask_embed.";
    ld.patchConv(net.embed.conv1, p + "conv1");
    ld.norm(net.embed.norm1, p + "layer_norm1");
    ld.patchConv(net.embed.conv2, p + "conv2");
    ld.norm(net.embed.norm2, p + "layer_norm2");
    ld.pointwise(net.embed.conv3, p + "conv3");
}

}   // namespace model::experimental::sam3::hf

#endif   // EXPERIMENTAL_SAM3_HF_WEIGHTS_H
