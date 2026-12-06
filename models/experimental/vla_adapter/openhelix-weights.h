/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/vla_adapter/openhelix/<ModelConfig::variant>/, which
               openhelix-weights-convertor.py lays out from the official
               VLA-Adapter/<variant> (MIT): model.safetensors (the Prismatic VLM, as
               published), action_head.safetensors and proprio_projector.safetensors
               (the two .pt state dicts, keys prefixed, BF16 untouched), with
               config.json and dataset_statistics.json next to them. Everything
               below (LayerScale folded, the head's RoPE swap and tables, tanh(g)
               folded, the action queries appended to the embeddings) happens here.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_ADAPTER_OPENHELIX_WEIGHTS_H
#define EXPERIMENTAL_VLA_ADAPTER_OPENHELIX_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <cmath>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::vla_adapter::openhelix {

// Deliberate faults, for showing the verification catches them (demo --perturb).
struct Faults
{
    bool standardRope = false;     // the head's RoPE with the usual half-split rotate_half
    bool noGate = false;           // tanh(gating_factor) left off the task scores
    bool skipLayerScale = false;   // DINOv2's ls1 / ls2 left out
};


/////////////////////////////////////////////////////////////////////////////////////////
// The head's RoPE tables: rows 0 .. L-1, every head alike. Channel d of a head turns by
// t * inv_freq[d mod Dh/2], inv_freq[j] = 1 / 10000^(2j / Dh), as RotaryPositionEmbedding
// computes them (float32, cos / sin of cat(freqs, freqs)).
/////////////////////////////////////////////////////////////////////////////////////////
inline std::pair<std::vector<float>, std::vector<float>> headRopeTables(uint32_t L, uint32_t dim, uint32_t heads)
{
    const uint32_t Dh = dim / heads, half = Dh / 2;
    std::vector<float> invFreq(half);
    for (uint32_t j = 0; j < half; ++j)
        invFreq[j] = 1.0f / std::pow(10000.0f, float(2 * j) / float(Dh));
    std::vector<float> cosTable(size_t(L) * dim), sinTable(size_t(L) * dim);
    for (uint32_t t = 0; t < L; ++t)
        for (uint32_t c = 0; c < dim; ++c)
        {
            const float angle = float(t) * invFreq[(c % Dh) % half];
            cosTable[size_t(t) * dim + c] = float(std::cos(double(angle)));
            sinTable[size_t(t) * dim + c] = float(std::sin(double(angle)));
        }
    return { std::move(cosTable), std::move(sinTable) };
}

// The source row of swap(y)[c] and its sign, per head of Dh channels:
//   interleaved (apply_rope's rotate_half): [2j] <- -[2j + 1], [2j + 1] <- [2j]
//   half-split (the usual, a fault here):   [j] <- -[j + Dh/2], [j + Dh/2] <- [j]
inline std::pair<uint32_t, float> swapSource(uint32_t c, uint32_t Dh, bool standard)
{
    const uint32_t base = c - c % Dh, d = c % Dh, half = Dh / 2;
    if (standard)
        return d < half ? std::pair{ base + d + half, -1.0f } : std::pair{ base + d - half, 1.0f };
    return d % 2 == 0 ? std::pair{ c + 1, -1.0f } : std::pair{ c - 1, 1.0f };
}


/////////////////////////////////////////////////////////////////////////////////////////
// One MLPResNetBlock_Pro from tensors named <prefix><name> (the official names).
// T, Ka, Kt: the rows of x, [h_a; p] and h_t, which fix the RoPE tables.
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadHeadBlock(
    group::HeadBlock& block, const vai::Checkpoint& ckpt, const std::string& prefix, vai::Dtype wDt, uint32_t T,
    uint32_t Ka, uint32_t Kt, const Faults& faults = {})
{
    const vai::Dtype fp32 = vai::Dtype::Fp32;
    auto floats = [&](const std::string& key) {
        const vai::Tensor t(ckpt[key], fp32);
        const float* v = static_cast<const float*>(t.hostData());
        return std::vector<float>(v, v + t.numElements());
    };
    auto loadLin = [&](vai::node::Linear& lin, const std::string& name) {
        lin["weight"] = vai::Tensor(ckpt[prefix + name + ".weight"], wDt);
        lin["bias"] = vai::Tensor(ckpt[prefix + name + ".bias"], wDt);
    };

    std::vector<float> gate = floats(prefix + "gating_factor");
    const float ratio = faults.noGate ? 1.0f : std::tanh(gate[0]);

    // RopedLinear: lin = s (W, b), swap = s (P W, P b), the tables for L rows.
    auto loadRoped = [&](group::RopedLinear& roped, const std::string& name, uint32_t L, float s) {
        std::vector<float> w = floats(prefix + name + ".weight"), b = floats(prefix + name + ".bias");
        const uint32_t dim = uint32_t(b.size()), Dh = dim / 8;
        for (float& v : w)
            v *= s;
        for (float& v : b)
            v *= s;
        std::vector<float> pw(w.size()), pb(b.size());
        for (uint32_t c = 0; c < dim; ++c)
        {
            const auto [src, sign] = swapSource(c, Dh, faults.standardRope);
            for (uint32_t i = 0; i < dim; ++i)
                pw[size_t(c) * dim + i] = sign * w[size_t(src) * dim + i];
            pb[c] = sign * b[src];
        }
        roped.lin["weight"] = vai::Tensor({ dim, dim }, wDt).setFloats(std::move(w));
        roped.lin["bias"] = vai::Tensor({ dim }, wDt).setFloats(std::move(b));
        roped.swap["weight"] = vai::Tensor({ dim, dim }, wDt).setFloats(std::move(pw));
        roped.swap["bias"] = vai::Tensor({ dim }, wDt).setFloats(std::move(pb));
        auto [cosTable, sinTable] = headRopeTables(L, dim, 8);
        roped.cosTerm["scale"] = vai::Tensor({ L, dim }, fp32).setFloats(std::move(cosTable));
        roped.sinTerm["scale"] = vai::Tensor({ L, dim }, fp32).setFloats(std::move(sinTable));
    };

    loadRoped(block.projQ, "q_proj", T, 1.0f);
    loadRoped(block.projKSelf, "k_self", T, 1.0f);
    loadRoped(block.projKAdapter, "k_adapter", Ka, 1.0f);
    loadRoped(block.projKTask, "k_task", Kt, ratio);
    loadLin(block.projVSelf, "v_self");
    loadLin(block.projVAdapter, "v_adapter");
    loadLin(block.projVTask, "v_task");
    loadLin(block.projOut, "o_proj");
    block.norm["scale"] = vai::Tensor(ckpt[prefix + "ffn.0.weight"], fp32);
    block.norm["shift"] = vai::Tensor(ckpt[prefix + "ffn.0.bias"], fp32);
    loadLin(block.ffn, "ffn.1");
}


/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps the official state_dict names to model members
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt, const Faults& faults = {})
{
    // Weights at the net's wDefaultDtype; norm coefficients, position biases and the
    // head's RoPE tables at FP32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype fp32 = vai::Dtype::Fp32;
    const auto& cfg = net.modelCfg;

    auto floats = [&](const std::string& key) {
        const vai::Tensor t(ckpt[key], fp32);
        const float* v = static_cast<const float*>(t.hostData());
        return std::vector<float>(v, v + t.numElements());
    };
    auto loadLin = [&](auto& lin, const std::string& prefix, bool bias = true) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        if (bias)
            lin["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };
    auto loadLayerNorm = [&](auto& ln, const std::string& prefix) {
        ln["scale"] = vai::Tensor(ckpt[prefix + ".weight"], fp32);
        ln["shift"] = vai::Tensor(ckpt[prefix + ".bias"], fp32);
    };
    auto loadRmsNorm = [&](auto& rn, const std::string& key) { rn["scale"] = vai::Tensor(ckpt[key], fp32); };
    // A Linear whose output rows LayerScale multiplies: W' = diag(ls) W, b' = ls b.
    auto loadScaledLin = [&](auto& lin, const std::string& prefix, const std::string& lsKey) {
        std::vector<float> w = floats(prefix + ".weight"), b = floats(prefix + ".bias");
        const std::vector<float> ls = faults.skipLayerScale ? std::vector<float>(b.size(), 1.0f) : floats(lsKey);
        const uint32_t outDim = uint32_t(b.size()), inDim = uint32_t(w.size() / b.size());
        for (uint32_t o = 0; o < outDim; ++o)
        {
            for (uint32_t i = 0; i < inDim; ++i)
                w[size_t(o) * inDim + i] *= ls[o];
            b[o] *= ls[o];
        }
        lin["weight"] = vai::Tensor({ outDim, inDim }, wDt).setFloats(std::move(w));
        lin["bias"] = vai::Tensor({ outDim }, wDt).setFloats(std::move(b));
    };
    // The patch projection: the conv kernel [D, 3, P, P] as a [D, 3 P P] matrix, and its
    // bias plus the [N, D] position table as one [N, D] bias.
    auto loadPatchEmbed = [&](group::VisionTower& tower, const std::string& root, uint32_t D) {
        tower.patchEmbed.project["weight"] =
            vai::Tensor({ D, tower.patchEmbed.K }, wDt).setFloats(floats(root + "patch_embed.proj.weight"));
        std::vector<float> pos = floats(root + "pos_embed");   // [1, N, D]
        const std::vector<float> convBias = floats(root + "patch_embed.proj.bias");
        const uint32_t N = uint32_t(pos.size() / D);
        for (uint32_t n = 0; n < N; ++n)
            for (uint32_t d = 0; d < D; ++d)
                pos[size_t(n) * D + d] += convBias[d];
        tower.patchEmbed.project["bias"] = vai::Tensor({ N, D }, fp32).setFloats(std::move(pos));
    };

    // DINOv2 ViT-L/14 reg4 (featurizer)
    {
        const std::string root = "vision_backbone.featurizer.";
        const uint32_t D = cfg.dino.embedDim;
        loadPatchEmbed(net.dino, root, D);
        std::vector<float> prefix = floats(root + "cls_token");      // [1, 1, D], then the registers
        const std::vector<float> reg = floats(root + "reg_token");   // [1, 4, D]
        prefix.insert(prefix.end(), reg.begin(), reg.end());
        (*net.dino.prefix)["weight"] = vai::Tensor({ cfg.dinoPrefix, D }, wDt).setFloats(std::move(prefix));
        for (size_t i = 0; i < net.dino.blocks.size(); ++i)
        {
            const std::string p = root + "blocks." + std::to_string(i) + ".";
            auto& block = net.dino.blocks[i];
            loadLayerNorm(block.norm1, p + "norm1");
            loadLayerNorm(block.norm2, p + "norm2");
            loadLin(block.mhAttn.projQKV, p + "attn.qkv");
            loadScaledLin(block.mhAttn.projOut, p + "attn.proj", p + "ls1.scale_factor");
            loadLin(block.ffn.fc1, p + "mlp.fc1");
            loadScaledLin(block.ffn.fc2, p + "mlp.fc2", p + "ls2.scale_factor");
        }
    }

    // SigLIP So400m/14 (fused_featurizer); attn_pool and norm are not read by the policy
    {
        const std::string root = "vision_backbone.fused_featurizer.";
        loadPatchEmbed(net.siglip, root, cfg.siglip.embedDim);
        for (size_t i = 0; i < net.siglip.blocks.size(); ++i)
        {
            const std::string p = root + "blocks." + std::to_string(i) + ".";
            auto& block = net.siglip.blocks[i];
            loadLayerNorm(block.norm1, p + "norm1");
            loadLayerNorm(block.norm2, p + "norm2");
            loadLin(block.mhAttn.projQKV, p + "attn.qkv");
            loadLin(block.mhAttn.projOut, p + "attn.proj");
            loadLin(block.ffn.fc1, p + "mlp.fc1");
            loadLin(block.ffn.fc2, p + "mlp.fc2");
        }
    }

    // The fused-GELU MLP projector
    loadLin(net.proj1, "projector.fc1");
    loadLin(net.proj2, "projector.fc2");
    loadLin(net.proj3, "projector.fc3");

    // Qwen2.5-0.5B: the embeddings with the 64 action queries as rows vocabSize .. + 63
    {
        const std::string root = "language_model.model.";
        std::vector<float> table = floats(root + "embed_tokens.weight");
        const std::vector<float> queries = floats("action_queries.weight");
        table.insert(table.end(), queries.begin(), queries.end());
        net.embedding["weight"] =
            vai::Tensor({ cfg.vocabSize + cfg.actionQueries, cfg.language.embedDim }, wDt).setFloats(std::move(table));
        for (uint32_t i = 0; i < cfg.language.nBlocks; ++i)
        {
            const std::string p = root + "layers." + std::to_string(i) + ".";
            auto& block = net.decoder.blocks[i];
            loadRmsNorm(block.norm1, p + "input_layernorm.weight");
            loadRmsNorm(block.norm2, p + "post_attention_layernorm.weight");
            loadLin(block.mhAttn.projQ, p + "self_attn.q_proj");
            loadLin(block.mhAttn.projK, p + "self_attn.k_proj");
            loadLin(block.mhAttn.projV, p + "self_attn.v_proj");
            loadLin(block.mhAttn.projOut, p + "self_attn.o_proj", false);

            // SwiGLU: gate and up stacked into one projection, gate first.
            std::vector<float> gateUp = floats(p + "mlp.gate_proj.weight");
            const std::vector<float> up = floats(p + "mlp.up_proj.weight");
            gateUp.insert(gateUp.end(), up.begin(), up.end());
            block.ffn.gateValue["weight"] =
                vai::Tensor({ 2 * cfg.language.ffnHiddenDim, cfg.language.embedDim }, wDt).setFloats(std::move(gateUp));
            loadLin(block.ffn.out, p + "mlp.down_proj", false);
        }
        loadRmsNorm(net.decoder.finalNorm, root + "norm.weight");
    }

    // ProprioProjector
    loadLin(net.proprioProjector.fc1, "proprio_projector.fc1");
    loadLin(net.proprioProjector.fc2, "proprio_projector.fc2");

    // L1RegressionActionHead (MLPResNet, Pro blocks)
    {
        const std::string root = "action_head.model.";
        auto& head = net.head;
        loadLayerNorm(head.norm1, root + "layer_norm1");
        loadLin(head.fc1, root + "fc1");
        for (uint32_t i = 0; i < cfg.headBlocks; ++i)
            loadHeadBlock(
                head.blocks[i],
                ckpt,
                root + "mlp_resnet_blocks." + std::to_string(i) + ".",
                wDt,
                cfg.chunk,
                cfg.actionQueries + 1,
                cfg.taskRows,
                faults);
        loadLayerNorm(head.norm2, root + "layer_norm2");
        loadLin(head.fc2, root + "fc2");
    }
}

}   // namespace model::experimental::vla_adapter::openhelix


// loadWeights<"openhelix">(net) — composes the path and loads it.
template <>
inline void loadWeights<"openhelix", model::experimental::vla_adapter::Net>(model::experimental::vla_adapter::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/vla_adapter/openhelix/") + net.modelCfg.variant;
    model::experimental::vla_adapter::openhelix::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_VLA_ADAPTER_OPENHELIX_WEIGHTS_H
