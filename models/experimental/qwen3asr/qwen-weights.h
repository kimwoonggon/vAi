/*=============================================================================
  Written by   (contributor)
  Checkpoint   data/ckpts/qwen3asr/qwen/0.6B/model.safetensors, the official
               BF16 file of huggingface.co/Qwen/Qwen3-ASR-0.6B (revision
               5eb144179a02acc5e5ba31e748d22b0cf3e303b0), unchanged. BF16 widens
               to FP32 exactly; FP16 is a cast at load time.
               The tokenizer is data/tokenizers/qwen3asr/tokenizer.json, the same
               repo's vocab.json, merges.txt and tokenizer_config.json saved as
               one file by transformers' AutoTokenizer (see the model page).
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN3ASR_QWEN_WEIGHTS_H
#define EXPERIMENTAL_QWEN3ASR_QWEN_WEIGHTS_H

#include "net.h"
#include "vai/engine/weights.h"
#include <string>


namespace model::experimental::qwen3asr::qwen {

// nn.Linear and nn.Conv2d are [out, in] and [out, in, kh, kw] already: nothing is transposed.
inline void loadWeights(Net& net, const vai::Checkpoint& ckpt)
{
    // Weights load at the net's wDefaultDtype, norm coefficients at Fp32.
    const vai::Dtype wDt = net.config().wDefaultDtype;
    const vai::Dtype normDt = vai::Dtype::Fp32;

    // A Linear's bias slot is used only when a tensor is assigned to it.
    auto loadLin = [&](auto& lin, const std::string& key) {
        lin["weight"] = vai::Tensor(ckpt[key + ".weight"], wDt);
        if (ckpt.contains(key + ".bias"))
            lin["bias"] = vai::Tensor(ckpt[key + ".bias"], wDt);
    };
    auto loadLN = [&](auto& ln, const std::string& key) {
        ln["scale"] = vai::Tensor(ckpt[key + ".weight"], normDt);
        ln["shift"] = vai::Tensor(ckpt[key + ".bias"], normDt);
    };
    auto loadRms = [&](auto& rn, const std::string& key) { rn["scale"] = vai::Tensor(ckpt[key + ".weight"], normDt); };

    // Audio encoder
    const std::string audio = "thinker.audio_tower.";
    auto& enc = net.encoder;
    loadLin(enc.conv1, audio + "conv2d1");
    loadLin(enc.conv2, audio + "conv2d2");
    loadLin(enc.conv3, audio + "conv2d3");
    loadLin(enc.convOut, audio + "conv_out");
    for (uint32_t i = 0; i < net.modelCfg.encoder.nBlocks; ++i)
    {
        const std::string p = audio + "layers." + std::to_string(i) + ".";
        auto& block = enc.transformer.blocks[i];
        loadLN(block.norm1, p + "self_attn_layer_norm");
        loadLin(block.mhAttn.projQ, p + "self_attn.q_proj");
        loadLin(block.mhAttn.projK, p + "self_attn.k_proj");
        loadLin(block.mhAttn.projV, p + "self_attn.v_proj");
        loadLin(block.mhAttn.projOut, p + "self_attn.out_proj");
        loadLN(block.norm2, p + "final_layer_norm");
        loadLin(block.ffn.fc1, p + "fc1");
        loadLin(block.ffn.fc2, p + "fc2");
    }
    loadLN(enc.transformer.finalNorm, audio + "ln_post");
    loadLin(enc.proj1, audio + "proj1");
    loadLin(enc.proj2, audio + "proj2");

    // Decoder
    const std::string text = "thinker.model.";
    net.embedding["weight"] = vai::Tensor(ckpt[text + "embed_tokens.weight"], wDt);
    net.embedPrefix["weight"] = net.embedding["weight"];
    for (uint32_t i = 0; i < net.modelCfg.decoder.nBlocks; ++i)
    {
        const std::string p = text + "layers." + std::to_string(i) + ".";
        auto& block = net.decoder.blocks[i];
        loadRms(block.norm1, p + "input_layernorm");
        loadLin(block.mhAttn.projQ, p + "self_attn.q_proj");
        loadLin(block.mhAttn.projK, p + "self_attn.k_proj");
        loadLin(block.mhAttn.projV, p + "self_attn.v_proj");
        loadLin(block.mhAttn.projOut, p + "self_attn.o_proj");
        loadRms(*block.mhAttn.normQ, p + "self_attn.q_norm");
        loadRms(*block.mhAttn.normK, p + "self_attn.k_norm");
        loadRms(block.norm2, p + "post_attention_layernorm");
        // Gate rows, then up rows: the one projection both GLU halves come out of.
        block.ffn.gateValue["weight"] =
            vai::concat({ ckpt[p + "mlp.gate_proj.weight"], ckpt[p + "mlp.up_proj.weight"] }, wDt);
        loadLin(block.ffn.out, p + "mlp.down_proj");
    }
    loadRms(net.decoder.finalNorm, text + "norm");

    // The checkpoint's lm_head equals the embedding (tie_word_embeddings): one copy serves both.
    net.lmHead["weight"] = net.embedding["weight"];
}

}   // namespace model::experimental::qwen3asr::qwen


// loadWeights<"qwen">(net) — composes the path in Checkpoint and loads it.
template <>
inline void loadWeights<"qwen", model::experimental::qwen3asr::Net>(model::experimental::qwen3asr::Net& net)
{
    const std::string dir = std::string(VAI_DATA_DIR "/ckpts/qwen3asr/qwen/") + net.modelCfg.variant;
    model::experimental::qwen3asr::qwen::loadWeights(net, vai::Checkpoint(dir));
}

#endif   // EXPERIMENTAL_QWEN3ASR_QWEN_WEIGHTS_H
