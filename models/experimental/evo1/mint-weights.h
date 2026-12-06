/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/evo1/mint/<ModelConfig::variant>/model.safetensors, which
               mint-weights-convertor.py makes of the official DeepSpeed checkpoint
               (MINT-SJTU/Evo1_<variant>, mp_rank_00_model_states.pt), with its
               config.json and norm_stats.json next to it. The tensors keep the
               official names and BF16 values; everything below (LayerScale folded,
               nn.MultiheadAttention's in_proj split, the step table) happens here.
               The HF repos MINT-SJTU/Evo1_* carry no license card.
=============================================================================*/

#ifndef EXPERIMENTAL_EVO1_MINT_WEIGHTS_H
#define EXPERIMENTAL_EVO1_MINT_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <string>
#include <vector>


namespace model::experimental::evo1::mint {

// Deliberate faults, for showing the verification catches them (demo --perturb).
struct Faults
{
    bool skipLayerScale = false;   // InternViT's ls1 / ls2 left out
    int timeRowShift = 0;          // the step's time_pos_enc row moved by this much
};


/////////////////////////////////////////////////////////////////////////////////////////
// The time row of Euler step i of n: int(i / n * 999), as get_action computes it.
/////////////////////////////////////////////////////////////////////////////////////////
inline uint32_t timeRow(uint32_t i, uint32_t n, uint32_t rows = 1000)
{
    const double t = double(i) / double(n);
    return std::min(uint32_t(t * double(rows - 1)), rows - 1);
}


/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps the official state_dict names to model members
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt, const Faults& faults = {})
{
    // Weights at the net's wDefaultDtype; norm coefficients, the ViT's position bias and
    // the step table at FP32.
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
    // A Linear whose output rows are scaled by ls (LayerScale): W' = diag(ls) W, b' = ls b.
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

    // InternViT and mlp1
    {
        const std::string root = "embedder.model.vision_model.";
        auto& vision = net.visionEncoder;
        const uint32_t D = cfg.vision.embedDim;
        const uint32_t side = cfg.imageSize / cfg.patchSize, G = side / 2, N = side * side;

        // The conv kernel [D, 3, P, P] is the patch projection's [D, 3 P P] as it stands.
        vision.patchEmbed.project["weight"] =
            vai::Tensor({ D, vision.patchEmbed.K }, wDt).setFloats(floats(root + "embeddings.patch_embedding.weight"));

        // Row m of the projection's bias: the conv bias plus the position of the patch m
        // stands for, m in tile order ((a * G + b) * 4 + dr * 2 + dc).
        const std::vector<float> pos = floats(root + "embeddings.position_embedding");   // [1 + N, D]
        const std::vector<float> convBias = floats(root + "embeddings.patch_embedding.bias");
        std::vector<float> bias(size_t(N) * D);
        for (uint32_t a = 0; a < G; ++a)
            for (uint32_t b = 0; b < G; ++b)
                for (uint32_t t = 0; t < 4; ++t)
                {
                    const uint32_t m = (a * G + b) * 4 + t;
                    const uint32_t raster = (2 * a + t / 2) * side + 2 * b + t % 2;
                    for (uint32_t d = 0; d < D; ++d)
                        bias[size_t(m) * D + d] = convBias[d] + pos[size_t(1 + raster) * D + d];
                }
        vision.patchEmbed.project["bias"] = vai::Tensor({ N, D }, fp32).setFloats(std::move(bias));

        std::vector<float> cls = floats(root + "embeddings.class_embedding");
        for (uint32_t d = 0; d < D; ++d)
            cls[d] += pos[d];
        vision.classToken["weight"] = vai::Tensor({ 1, D }, wDt).setFloats(std::move(cls));

        for (uint32_t i = 0; i < cfg.vision.nBlocks; ++i)
        {
            const std::string prefix = root + "encoder.layers." + std::to_string(i) + ".";
            auto& block = vision.blocks[i];
            loadLayerNorm(block.norm1, prefix + "norm1");
            loadLayerNorm(block.norm2, prefix + "norm2");
            loadLin(block.mhAttn.projQKV, prefix + "attn.qkv");
            loadScaledLin(block.mhAttn.projOut, prefix + "attn.proj", prefix + "ls1");
            loadLin(block.ffn.fc1, prefix + "mlp.fc1");
            loadScaledLin(block.ffn.fc2, prefix + "mlp.fc2", prefix + "ls2");
        }

        loadLayerNorm(vision.projNorm, "embedder.model.mlp1.0");
        loadLin(vision.projector.fc1, "embedder.model.mlp1.1");
        loadLin(vision.projector.fc2, "embedder.model.mlp1.3");
    }

    // Qwen2.5-0.5B, the 14 kept blocks and the final norm
    {
        const std::string root = "embedder.model.language_model.model.";
        net.embedding["weight"] = vai::Tensor(ckpt[root + "embed_tokens.weight"], wDt);
        for (uint32_t i = 0; i < cfg.language.nBlocks; ++i)
        {
            const std::string prefix = root + "layers." + std::to_string(i) + ".";
            auto& block = net.decoder.blocks[i];
            loadRmsNorm(block.norm1, prefix + "input_layernorm.weight");
            loadRmsNorm(block.norm2, prefix + "post_attention_layernorm.weight");
            loadLin(block.mhAttn.projQ, prefix + "self_attn.q_proj");
            loadLin(block.mhAttn.projK, prefix + "self_attn.k_proj");
            loadLin(block.mhAttn.projV, prefix + "self_attn.v_proj");
            loadLin(block.mhAttn.projOut, prefix + "self_attn.o_proj", false);

            // SwiGLU: gate and up stacked into one projection, gate first.
            std::vector<float> gateUp = floats(prefix + "mlp.gate_proj.weight");
            const std::vector<float> up = floats(prefix + "mlp.up_proj.weight");
            gateUp.insert(gateUp.end(), up.begin(), up.end());
            block.ffn.gateValue["weight"] =
                vai::Tensor({ 2 * cfg.language.ffnHiddenDim, cfg.language.embedDim }, wDt).setFloats(std::move(gateUp));
            loadLin(block.ffn.out, prefix + "mlp.down_proj", false);
        }
        loadRmsNorm(net.decoder.finalNorm, root + "norm.weight");
    }

    // The action head
    {
        const std::string root = "action_head.";
        const uint32_t D = cfg.action.embedDim, L = cfg.action.nBlocks;
        auto& head = net.actionHead;

        loadLin(net.stateEncoder.fc1, root + "state_encoder.fc1.linear");
        loadLin(net.stateEncoder.fc2, root + "state_encoder.fc2.linear");

        // nn.MultiheadAttention's in_proj stacks Q, K and V: rows [0, D), [D, 2D), [2D, 3D).
        for (uint32_t j = 0; j < L; ++j)
        {
            const std::string prefix = root + "transformer_blocks." + std::to_string(j) + ".";
            const std::vector<float> w = floats(prefix + "attn.in_proj_weight");
            const std::vector<float> b = floats(prefix + "attn.in_proj_bias");
            auto part = [&](auto& lin, uint32_t k) {
                lin["weight"] =
                    vai::Tensor({ D, D }, wDt)
                        .setFloats(
                            std::vector<float>(w.begin() + size_t(k) * D * D, w.begin() + size_t(k + 1) * D * D));
                lin["bias"] =
                    vai::Tensor({ D }, wDt)
                        .setFloats(std::vector<float>(b.begin() + size_t(k) * D, b.begin() + size_t(k + 1) * D));
            };
            auto& block = head.blocks[j];
            part(block.crossAttn.projQ, 0);
            part(net.crossKv[j].projK, 1);
            part(net.crossKv[j].projV, 2);
            loadLin(block.crossAttn.projOut, prefix + "attn.out_proj");
            loadLayerNorm(block.norm1, prefix + "norm1");
            loadLin(block.ffn.fc1, prefix + "ff.0");
            loadLin(block.ffn.fc2, prefix + "ff.2");
        }

        loadLin(head.actionEncoder.w1, root + "action_encoder.W1.linear");
        loadLin(head.actionEncoder.w2, root + "action_encoder.W2.linear");
        loadLin(head.actionEncoder.w3, root + "action_encoder.W3.linear");
        net.positionTable["table"] =
            vai::Tensor({ 1, cfg.horizon, D }, wDt).setFloats(floats(root + "action_encoder.pos_encoding.pe"));

        loadLayerNorm(head.normOut, root + "norm_out");
        loadLin(head.seqPool, root + "seq_pool_proj");
        loadLin(head.headFc1, root + "mlp_head.fc1.linear");

        // The velocity's rows of the padded action dims are zero: the action mask, which
        // the official loop multiplies into the chunk before and after every step.
        {
            std::vector<float> w = floats(root + "mlp_head.fc2.linear.weight");
            std::vector<float> b = floats(root + "mlp_head.fc2.linear.bias");
            const uint32_t outDim = uint32_t(b.size()), inDim = uint32_t(w.size() / b.size());
            for (uint32_t o = 0; o < outDim; ++o)
                if (o % cfg.actionDim >= cfg.robotActionDim)
                {
                    std::fill_n(w.begin() + size_t(o) * inDim, inDim, 0.0f);
                    b[o] = 0.0f;
                }
            head.velocity["weight"] = vai::Tensor({ outDim, inDim }, wDt).setFloats(std::move(w));
            head.velocity["bias"] = vai::Tensor({ outDim }, wDt).setFloats(std::move(b));
        }

        // Step table: step s, block j: norm2's scale, then its shift plus time row int(s / S * 999).
        const uint32_t S = net.runtimeCfg.denoiseSteps;
        const std::vector<float> pe = floats(root + "time_pos_enc.pe");   // [timeRows, D]
        std::vector<float> table(size_t(S) * 2 * L * D);
        net.timeRows.resize(S);
        for (uint32_t s = 0; s < S; ++s)
            net.timeRows[s] =
                uint32_t(std::clamp(int(timeRow(s, S, cfg.timeRows)) + faults.timeRowShift, 0, int(cfg.timeRows) - 1));
        for (uint32_t j = 0; j < L; ++j)
        {
            const std::string prefix = root + "transformer_blocks." + std::to_string(j) + ".norm2";
            const std::vector<float> scale = floats(prefix + ".weight"), shift = floats(prefix + ".bias");
            for (uint32_t s = 0; s < S; ++s)
            {
                const uint32_t row = net.timeRows[s];
                float* out = table.data() + (size_t(s) * 2 * L + 2 * j) * D;
                for (uint32_t d = 0; d < D; ++d)
                {
                    out[d] = scale[d];
                    out[D + d] = shift[d] + pe[size_t(row) * D + d];
                }
            }
        }
        net.stepTable["table"] = vai::Tensor({ S, 2 * L, D }, fp32).setFloats(std::move(table));
    }
}

}   // namespace model::experimental::evo1::mint


// loadWeights<"mint">(net) - composes the path and loads it.
template <>
inline void loadWeights<"mint", model::experimental::evo1::Net>(model::experimental::evo1::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/evo1/mint/") + net.modelCfg.variant;
    model::experimental::evo1::mint::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_EVO1_MINT_WEIGHTS_H
