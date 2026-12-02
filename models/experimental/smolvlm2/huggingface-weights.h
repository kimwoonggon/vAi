/*=============================================================================
  Written by   (contributor)
  Checkpoint   Each size reads data/ckpts/smolvlm2/huggingface/<ModelConfig::variant>/model.safetensors,
               taken from the matching repo on HuggingFace:
                 256M  HuggingFaceTB/SmolVLM2-256M-Video-Instruct
                 500M  HuggingFaceTB/SmolVLM2-500M-Video-Instruct
               No conversion.
=============================================================================*/

#ifndef EXPERIMENTAL_SMOLVLM2_HUGGINGFACE_WEIGHTS_H
#define EXPERIMENTAL_SMOLVLM2_HUGGINGFACE_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <string>


namespace model::experimental::smolvlm2::huggingface {

/////////////////////////////////////////////////////////////////////////////////////////
// Weight loading - maps HuggingFace safetensors key names to model members
/////////////////////////////////////////////////////////////////////////////////////////
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    // Weights load at the net's wDefaultDtype, norm coefficients at Fp32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;

    auto loadLin = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
    };
    auto loadBiasedLin = [&](auto& lin, const std::string& prefix) {
        lin["weight"] = vai::Tensor(ckpt[prefix + ".weight"], wDt);
        lin["bias"] = vai::Tensor(ckpt[prefix + ".bias"], wDt);
    };
    auto loadLayerNorm = [&](auto& ln, const std::string& prefix) {
        ln["scale"] = vai::Tensor(ckpt[prefix + ".weight"], normDt);
        ln["shift"] = vai::Tensor(ckpt[prefix + ".bias"], normDt);
    };
    auto loadRmsNorm = [&](auto& rn, const std::string& wKey) { rn["scale"] = vai::Tensor(ckpt[wKey], normDt); };

    // Vision tower (SigLIP)
    {
        const VisionTransformerConfig& vit = net.modelCfg.visionTrf;
        const std::string root = "model.vision_model.";

        // The patch projection is stored as a [D, C, P, P] kernel, whose trailing axes
        // are the (c, kh, kw) order a patch row carries, so it loads as a matrix. A view
        // is always the full 512 x 512, so HF's position ids are 0 .. N-1 and the
        // position table folds into the bias.
        net.patchEmbed.project["weight"] =
            vai::Tensor(ckpt[root + "embeddings.patch_embedding.weight"], wDt)
                .reshape({ vit.embedDim, vit.imageChannels * vit.patchSize * vit.patchSize });
        net.patchEmbed.project["bias"] = vai::sum(
            ckpt[root + "embeddings.position_embedding.weight"], ckpt[root + "embeddings.patch_embedding.bias"], wDt);

        for (uint32_t i = 0; i < vit.nBlocks; ++i)
        {
            const std::string prefix = root + "encoder.layers." + std::to_string(i) + ".";
            auto& block = net.encoder.blocks[i];

            loadLayerNorm(block.norm1, prefix + "layer_norm1");
            loadLayerNorm(block.norm2, prefix + "layer_norm2");

            loadBiasedLin(block.mhAttn.projQ, prefix + "self_attn.q_proj");
            loadBiasedLin(block.mhAttn.projK, prefix + "self_attn.k_proj");
            loadBiasedLin(block.mhAttn.projV, prefix + "self_attn.v_proj");
            loadBiasedLin(block.mhAttn.projOut, prefix + "self_attn.out_proj");

            loadBiasedLin(block.ffn.fc1, prefix + "mlp.fc1");
            loadBiasedLin(block.ffn.fc2, prefix + "mlp.fc2");
        }

        loadLayerNorm(net.encoder.finalNorm, root + "post_layernorm");
    }

    loadLin(net.connector.project, "model.connector.modality_projection.proj");

    // Language model (Llama, no biases)
    {
        const std::string root = "model.text_model.";
        net.embedding["weight"] = vai::Tensor(ckpt[root + "embed_tokens.weight"], wDt);

        for (uint32_t i = 0; i < net.modelCfg.languageTrf.nBlocks; ++i)
        {
            const std::string prefix = root + "layers." + std::to_string(i) + ".";
            auto& block = net.decoder.blocks[i];

            loadRmsNorm(block.norm1, prefix + "input_layernorm.weight");
            loadRmsNorm(block.norm2, prefix + "post_attention_layernorm.weight");

            loadLin(block.mhAttn.projQ, prefix + "self_attn.q_proj");
            loadLin(block.mhAttn.projK, prefix + "self_attn.k_proj");
            loadLin(block.mhAttn.projV, prefix + "self_attn.v_proj");
            loadLin(block.mhAttn.projOut, prefix + "self_attn.o_proj");

            // SwiGLU. gate and value are one projection here, so their rows are
            // stacked: gate first, the half GatedMul activates.
            block.ffn.gateValue["weight"] =
                vai::concat({ ckpt[prefix + "mlp.gate_proj.weight"], ckpt[prefix + "mlp.up_proj.weight"] }, wDt);
            loadLin(block.ffn.out, prefix + "mlp.down_proj");
        }

        loadRmsNorm(net.decoder.finalNorm, root + "norm.weight");
    }

    loadLin(net.lmHead, "lm_head");
}

}   // namespace model::experimental::smolvlm2::huggingface


// loadWeights<"huggingface">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"huggingface", model::experimental::smolvlm2::Net>(model::experimental::smolvlm2::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/smolvlm2/huggingface/") + net.modelCfg.variant;
    model::experimental::smolvlm2::huggingface::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_SMOLVLM2_HUGGINGFACE_WEIGHTS_H
