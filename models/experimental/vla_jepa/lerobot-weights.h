/*=============================================================================
  Written by   (contributor)
  Checkpoint   Each policy reads every *.safetensors file in
               data/ckpts/vla_jepa/lerobot/<ModelConfig::variant>/, taken from the
               matching LeRobot repo on HuggingFace (Apache-2.0):
                 LIBERO  lerobot/VLA-JEPA-LIBERO
                         model.safetensors, and the normalizer statistics
                         policy_preprocessor_step_3_normalizer_processor.safetensors
               The checkpoint is BF16. It also holds the world model (V-JEPA 2
               encoder, video predictor) and Qwen's lm_head and final norm, which
               inference never reads; they are left on the disk.
=============================================================================*/

#ifndef EXPERIMENTAL_VLA_JEPA_LEROBOT_WEIGHTS_H
#define EXPERIMENTAL_VLA_JEPA_LEROBOT_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>


namespace model::experimental::vla_jepa::lerobot {

/////////////////////////////////////////////////////////////////////////////////////////
// Timestep embeddings - the discretized time t as sinusoids
//
// timestepEmbedding, the DiT's (diffusers Timesteps(256, flip_sin_to_cos, shift 1)):
//   emb[i] = cos(t * f_i),  emb[D/2 + i] = sin(t * f_i),  f_i = 10000^(-i / (D/2 - 1))
// actionTimeEmbedding, the action encoder's (SinusoidalPositionalEncoding):
//   emb[i] = sin(t * f_i),  emb[D/2 + i] = cos(t * f_i),  f_i = 10000^(-i / (D/2))
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> timestepEmbedding(double t, uint32_t embedDim)
{
    const uint32_t half = embedDim / 2;
    std::vector<float> out(embedDim);
    for (uint32_t i = 0; i < half; ++i)
    {
        const double angle = t * std::exp(-std::log(10000.0) * i / (half - 1));
        out[i] = float(std::cos(angle));
        out[half + i] = float(std::sin(angle));
    }
    return out;
}

inline std::vector<float> actionTimeEmbedding(double t, uint32_t embedDim)
{
    const uint32_t half = embedDim / 2;
    std::vector<float> out(embedDim);
    for (uint32_t i = 0; i < half; ++i)
    {
        const double angle = t * std::exp(-std::log(10000.0) * i / half);
        out[i] = float(std::sin(angle));
        out[half + i] = float(std::cos(angle));
    }
    return out;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Step table - every denoise step's DiT condition and action encoder rows, computed
// once on the host
//
// Step k runs at t = int(k / denoiseSteps * timestepBuckets) (0, 250, 500, 750), the
// same for every observation, so all that hangs on t alone is a constant table row per
// step: the timestep MLP and the modulation projections of a fixed t never reach the
// GPU. Each step's rows, in the order Net cuts them:
//   per block 1 + scale and shift of its AdaLayerNorm, then 1 + scale and shift of
//   norm_out (proj_out_1 gives shift first); layer2's timestep half applied to the
//   action sinusoid plus layer2's bias; the first actionChunk position rows.
/////////////////////////////////////////////////////////////////////////////////////////
inline std::vector<float> stepTable(const Net& net, const vai::Checkpoint& ckpt)
{
    const auto& modelCfg = net.modelCfg;
    const uint32_t S = net.runtimeCfg.denoiseSteps;
    const uint32_t D = modelCfg.action.embedDim;
    const uint32_t L = modelCfg.action.nBlocks;
    const uint32_t C = modelCfg.condRows();
    const uint32_t R = net.stepRows();
    const std::string root = "model.action_model.";

    // out[s] = W x[s] + b for every step, W [outDim, inDim] as the checkpoint stores it;
    // inOffset/inCount pick a run of W's columns, which x[s] then covers.
    auto linear = [&](const std::string& prefix, const std::vector<std::vector<float>>& x, uint32_t inOffset = 0,
                      bool withBias = true) {
        vai::Tensor wTen(ckpt[prefix + ".weight"], vai::Dtype::Fp32);
        vai::Tensor bTen(ckpt[prefix + ".bias"], vai::Dtype::Fp32);
        const float* w = static_cast<const float*>(wTen.hostData());
        const float* b = static_cast<const float*>(bTen.hostData());
        const uint32_t outDim = wTen.shape()[0];
        const uint32_t inDim = wTen.shape()[1];

        std::vector<std::vector<float>> out(x.size(), std::vector<float>(outDim));
        for (uint32_t j = 0; j < outDim; ++j)
        {
            const float* row = w + size_t(j) * inDim + inOffset;
            for (size_t s = 0; s < x.size(); ++s)
            {
                double acc = 0.0;
                for (size_t i = 0; i < x[s].size(); ++i)
                    acc += double(row[i]) * x[s][i];
                out[s][j] = float(acc + (withBias ? b[j] : 0.0f));
            }
        }
        return out;
    };
    auto silu = [](std::vector<std::vector<float>>& x) {
        for (auto& v : x)
            for (float& e : v)
                e = e / (1.0f + std::exp(-e));
    };

    std::vector<double> t(S);
    for (uint32_t s = 0; s < S; ++s)
        t[s] = double(uint32_t(double(s) / double(S) * modelCfg.timestepBuckets));

    std::vector<std::vector<float>> cond(S);
    for (uint32_t s = 0; s < S; ++s)
        cond[s] = timestepEmbedding(t[s], 256);
    cond = linear(root + "model.timestep_encoder.timestep_embedder.linear_1", cond);
    silu(cond);
    cond = linear(root + "model.timestep_encoder.timestep_embedder.linear_2", cond);
    silu(cond);   // every modulation reads silu(temb)

    std::vector<float> table(size_t(S) * R * D);
    auto row = [&](uint32_t s, uint32_t r) { return table.data() + (size_t(s) * R + r) * D; };

    // A modulation projection gives [first; second]; scaleFirst says which half scales.
    auto putNorm = [&](const std::string& prefix, uint32_t r, bool scaleFirst) {
        const auto mod = linear(prefix, cond);
        for (uint32_t s = 0; s < S; ++s)
        {
            const float* scale = mod[s].data() + (scaleFirst ? 0 : D);
            const float* shift = mod[s].data() + (scaleFirst ? D : 0);
            for (uint32_t j = 0; j < D; ++j)
            {
                row(s, r)[j] = 1.0f + scale[j];
                row(s, r + 1)[j] = shift[j];
            }
        }
    };

    for (uint32_t i = 0; i < L; ++i)
        putNorm(root + "model.transformer_blocks." + std::to_string(i) + ".norm1.linear", 2 * i, true);
    putNorm(root + "model.proj_out_1", 2 * L, false);

    // layer2 reads [layer1(actions) ; tau]: its second D columns times tau, plus its bias.
    std::vector<std::vector<float>> tau(S);
    for (uint32_t s = 0; s < S; ++s)
        tau[s] = actionTimeEmbedding(t[s], D);
    const auto bias = linear(root + "action_encoder.layer2", tau, D);
    for (uint32_t s = 0; s < S; ++s)
        std::copy(bias[s].begin(), bias[s].end(), row(s, C));

    vai::Tensor posTen(ckpt[root + "position_embedding.weight"], vai::Dtype::Fp32);
    const float* pos = static_cast<const float*>(posTen.hostData());
    VAI_ASSERT(posTen.shape()[0] >= modelCfg.actionChunk && posTen.shape()[1] == D);
    for (uint32_t s = 0; s < S; ++s)
        std::copy(pos, pos + size_t(modelCfg.actionChunk) * D, row(s, C + 1));

    return table;
}


/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps the LeRobot safetensors key names to model members
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    // Weights load at the net's wDefaultDtype, norm coefficients and the step table at Fp32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;
    const auto& modelCfg = net.modelCfg;

    auto loadLin = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        lin["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };
    // Qwen3's projections carry no bias: the "bias" slot stays empty.
    auto loadLinNoBias = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
    };
    auto loadLayerNorm = [&](auto& ln, const std::string& prefix) {
        ln["scale"] = vai::Tensor(ckpt[prefix + ".weight"], normDt);
        ln["shift"] = vai::Tensor(ckpt[prefix + ".bias"], normDt);
    };
    auto loadRMSNorm = [&](auto& rn, const std::string& wKey) { rn["scale"] = vai::Tensor(ckpt[wKey], normDt); };

    // Vision tower
    {
        const vai::TransformerConfig& cfg = modelCfg.vision;
        auto& vision = net.visionEncoder;
        const std::string root = "model.qwen.model.model.visual.";

        const uint32_t D = cfg.embedDim;
        const uint32_t PP = modelCfg.patchSize * modelCfg.patchSize;
        const uint32_t C = vision.patchEmbed.K / PP;

        // The patch projection is a Conv3d over two frames, [D, C, 2, P, P]. An image
        // is its own frame twice, so the two temporal taps sum to one [D, C * P * P]
        // kernel, whose rows carry the (c, kh, kw) order a patch row does.
        {
            const vai::Tensor proj(ckpt[root + "patch_embed.proj.weight"], vai::Dtype::Fp32);
            const float* w = static_cast<const float*>(proj.hostData());

            std::vector<float> kernel(size_t(D) * C * PP);
            for (uint32_t o = 0; o < D; ++o)
                for (uint32_t c = 0; c < C; ++c)
                    for (uint32_t k = 0; k < PP; ++k)
                    {
                        const size_t frame0 = ((size_t(o) * C + c) * 2) * PP + k;
                        kernel[(size_t(o) * C + c) * PP + k] = w[frame0] + w[frame0 + PP];
                    }
            vision.patchEmbed.project["weight"] = vai::Tensor({ D, C * PP }, wDt).setFloats(std::move(kernel));
        }
        vision.patchEmbed.project["bias"] = vai::Tensor(ckpt[root + "patch_embed.proj.bias"], wDt);
        vision.posEmbed["table"] = vai::Tensor(ckpt[root + "pos_embed.weight"], wDt);

        for (uint32_t i = 0; i < cfg.nBlocks; ++i)
        {
            const std::string prefix = root + "blocks." + std::to_string(i) + ".";
            auto& block = vision.encoder.blocks[i];

            loadLayerNorm(block.norm1, prefix + "norm1");
            loadLayerNorm(block.norm2, prefix + "norm2");
            loadLin(block.mhAttn.projQKV, prefix + "attn.qkv");
            loadLin(block.mhAttn.projOut, prefix + "attn.proj");
            loadLin(block.ffn.fc1, prefix + "mlp.linear_fc1");
            loadLin(block.ffn.fc2, prefix + "mlp.linear_fc2");
        }

        // The merger's norm normalizes each patch before the regroup: the ViT's closing norm.
        loadLayerNorm(vision.encoder.finalNorm, root + "merger.norm");
        loadLin(vision.connector.projector.fc1, root + "merger.linear_fc1");
        loadLin(vision.connector.projector.fc2, root + "merger.linear_fc2");

        for (size_t j = 0; j < vision.deepConnectors.size(); ++j)
        {
            const std::string prefix = root + "deepstack_merger_list." + std::to_string(j) + ".";
            auto& connector = vision.deepConnectors[j];

            if (connector.tokenNorm)
                loadLayerNorm(*connector.tokenNorm, prefix + "norm");
            loadLin(connector.projector.fc1, prefix + "linear_fc1");
            loadLin(connector.projector.fc2, prefix + "linear_fc2");
        }
    }

    // Language tower, all its blocks; its final norm and lm_head stay unread.
    {
        const std::string root = "model.qwen.model.model.language_model.";
        net.embedding["weight"] = vai::Tensor(ckpt[root + "embed_tokens.weight"], wDt);

        for (uint32_t i = 0; i < modelCfg.language.nBlocks; ++i)
        {
            const std::string prefix = root + "layers." + std::to_string(i) + ".";
            auto& block = net.decoder.blocks[i];

            loadRMSNorm(block.norm1, prefix + "input_layernorm.weight");
            loadRMSNorm(block.norm2, prefix + "post_attention_layernorm.weight");

            loadLinNoBias(block.mhAttn.projQ, prefix + "self_attn.q_proj");
            loadLinNoBias(block.mhAttn.projK, prefix + "self_attn.k_proj");
            loadLinNoBias(block.mhAttn.projV, prefix + "self_attn.v_proj");
            loadLinNoBias(block.mhAttn.projOut, prefix + "self_attn.o_proj");

            if (block.mhAttn.normQ)
                loadRMSNorm(*block.mhAttn.normQ, prefix + "self_attn.q_norm.weight");
            if (block.mhAttn.normK)
                loadRMSNorm(*block.mhAttn.normK, prefix + "self_attn.k_norm.weight");

            // SwiGLU: gate and up stacked into one projection, gate first.
            block.ffn.gateValue["weight"] =
                vai::concat({ ckpt[prefix + "mlp.gate_proj.weight"], ckpt[prefix + "mlp.up_proj.weight"] }, wDt);
            loadLinNoBias(block.ffn.out, prefix + "mlp.down_proj");
        }
    }

    // DiT. A cross-attention block's keys and values project in the prefill (crossKv);
    // norm2 (our norm3) has no affine, so its scale is ones and the shift stays empty.
    {
        const std::string root = "model.action_model.model.transformer_blocks.";
        const uint32_t D = modelCfg.action.embedDim;

        for (uint32_t i = 0; i < modelCfg.action.nBlocks; ++i)
        {
            const std::string prefix = root + std::to_string(i) + ".";
            auto& block = net.actionDiT.blocks[i];

            if (block.crossAttn)
            {
                auto& kv = net.crossKv[i / 2];
                loadLin(kv.projK, prefix + "attn1.to_k");
                loadLin(kv.projV, prefix + "attn1.to_v");
                loadLin(block.crossAttn->projQ, prefix + "attn1.to_q");
                loadLin(block.crossAttn->projOut, prefix + "attn1.to_out.0");
            }
            else if (block.selfAttn)
            {
                auto& self = *block.selfAttn;
                loadLin(self.projQ, prefix + "attn1.to_q");
                loadLin(self.projK, prefix + "attn1.to_k");
                loadLin(self.projV, prefix + "attn1.to_v");
                loadLin(self.projOut, prefix + "attn1.to_out.0");
            }

            block.norm3["scale"] = vai::Tensor({ D }, normDt).setFloats(std::vector<float>(D, 1.0f));

            loadLin(block.ffn.fc1, prefix + "ff.net.0.proj");
            loadLin(block.ffn.fc2, prefix + "ff.net.2");
        }

        loadLin(net.actionDiT.projOut, "model.action_model.model.proj_out_2");
    }

    // The action head's encoders and decoder. layer2 reads [layer1 out ; tau]: its action
    // half loads, its timestep half goes into the step table with its bias.
    const std::string head = "model.action_model.";
    loadLin(net.stateEncoder.fc1, head + "state_encoder.layer1");
    loadLin(net.stateEncoder.fc2, head + "state_encoder.layer2");
    net.futureTokens["weight"] = vai::Tensor(ckpt[head + "future_tokens.weight"], wDt);

    loadLin(net.actionEncoder.w1, head + "action_encoder.layer1");
    {
        const vai::Tensor w2(ckpt[head + "action_encoder.layer2.weight"], vai::Dtype::Fp32);
        const uint32_t D = w2.shape()[0];
        VAI_ASSERT(w2.shape()[1] == 2 * D);
        const float* w = static_cast<const float*>(w2.hostData());
        std::vector<float> actionHalf(size_t(D) * D);
        for (uint32_t o = 0; o < D; ++o)
            std::copy_n(w + size_t(o) * 2 * D, D, actionHalf.data() + size_t(o) * D);
        net.actionEncoder.w2["weight"] = vai::Tensor({ D, D }, wDt).setFloats(std::move(actionHalf));
    }
    loadLin(net.actionEncoder.w3, head + "action_encoder.layer3");

    loadLin(net.actionDecoder, head + "action_decoder.layer1");
    loadLin(net.velocityHead, head + "action_decoder.layer2");

    net.stepTable["table"] =
        vai::Tensor({ net.runtimeCfg.denoiseSteps, net.stepRows(), modelCfg.action.embedDim }, vai::Dtype::Fp32)
            .setFloats(stepTable(net, ckpt));
}

}   // namespace model::experimental::vla_jepa::lerobot


// loadWeights<"lerobot">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"lerobot", model::experimental::vla_jepa::Net>(model::experimental::vla_jepa::Net& net)
{
    std::string dir = std::string(VAI_DATA_DIR "/ckpts/vla_jepa/lerobot/") + net.modelCfg.variant;
    model::experimental::vla_jepa::lerobot::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_VLA_JEPA_LEROBOT_WEIGHTS_H
