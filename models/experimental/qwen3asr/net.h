/*=============================================================================
  Written by   (contributor)
  Model        Qwen3-ASR (0.6B)

  Audio in, text out: a Whisper-style audio encoder whose tokens stand in for
  the <|audio_pad|> placeholders of a chat prompt read by a Qwen3 decoder.

  mel [128, F] (processing.h) in 1 s chunks of 100 frames, 8 s windows
    conv2d1/2/3   3x3, stride 2, pad 1, exact GELU: [1, 128, 100] -> [480, 16, 13]
    conv_out      [13, 480 * 16] -> [13, 896], no bias, + the chunk's sinusoids
    18 blocks     pre-LayerNorm, 14 heads of 64, GELU MLP 3584, no RoPE;
                  bidirectional within a window, windows apart; ln_post
    projector     proj1 896 -> 896, GELU, proj2 896 -> 1024
  decoder         Qwen3 0.6B: 28 blocks, 16 Q / 8 KV heads of 128, QK-norm,
                  SwiGLU 3072, RoPE 1e6 (MRoPE whose three positions are equal),
                  head tied to the embedding
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN3ASR_NET_H
#define EXPERIMENTAL_QWEN3ASR_NET_H

#include "processing.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/add.h"
#include "vai/nodes/argmax.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace model::experimental::qwen3asr {


// A tensor's values as floats, downloaded if they are on the GPU.
inline std::vector<float> toFloats(vai::Tensor tensor)
{
    const size_t n = tensor.numElements();
    if (tensor.dtype() == vai::Dtype::Fp32)
    {
        const float* values = tensor.getData<float>();
        return { values, values + n };
    }
    if (tensor.dtype() != vai::Dtype::Fp16)
        throw std::invalid_argument("toFloats: FP32 or FP16 only");

    const uint16_t* halves = tensor.getData<uint16_t>();
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
    {
        const uint32_t exponent = (halves[i] >> 10) & 31;
        const uint32_t mantissa = halves[i] & 1023;
        float value;
        if (exponent == 31)
            value = mantissa ? NAN : INFINITY;
        else if (exponent == 0)
            value = std::ldexp(float(mantissa), -24);
        else
            value = std::ldexp(float(mantissa + 1024), int(exponent) - 25);
        out[i] = halves[i] >> 15 ? -value : value;
    }
    return out;
}


using EncoderTransformer = vai::group::Transformer<vai::TransformerType::Classic>;
using DecoderTransformer = vai::group::Transformer<vai::TransformerType::Default>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - Qwen3-ASR 0.6B
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant = "0.6B";   // checkpoint folder under data/ckpts/qwen3asr/qwen/
    uint32_t convChannels = 480;    // downsample_hidden_size
    uint32_t audioDim = 1024;       // the projector's output, the decoder's width
    uint32_t vocabSize = 151936;
    uint32_t maxTrainedContext = 65536;
    uint32_t audioTokenId = 151676;   // <|audio_pad|>
    uint32_t windowChunks = kChunksPerWindow;   // attention window: n_window_infer / (2 n_window)

    vai::TransformerConfig encoder = {
        .nBlocks = 18,
        .embedDim = 896,
        .headDim = 64,
        .ffnHiddenDim = 3584,
        .ffnActType = vai::ActType::Gelu,
    };
    vai::TransformerConfig decoder = {
        .nBlocks = 28,
        .embedDim = 1024,
        .headDim = 128,
        .numQHeads = 16,
        .numKVHeads = 8,
        .ffnHiddenDim = 3072,
        .ffnActType = vai::ActType::Silu,
        .normEps = 1e-6f,
        .withQkNorm = true,
        .ropeCfg = vai::RopeConfig{ .base = 1000000.0f },
    };

    // Mel bins left after the three stride-2 convs: 128 -> 16
    constexpr uint32_t convBins() const { return halve(halve(halve(kNumMels))); }
};


struct RuntimeConfig
{
    vai::Dtype kvCacheDtype = vai::Dtype::Fp16;
    uint32_t maxRuntimeContext = 4096;   // prompt + transcript; 30 s of audio is 390 tokens
};


/////////////////////////////////////////////////////////////////////////////////////////
// AudioEncoder - one attention window of mel chunks -> its audio tokens
// Input:  in0 [C, 1, 128, 100], the window's chunks (the last zero-padded)
//         positions [C * 13, 896], each chunk's sinusoids (no node holds a constant
//                   addend, so it rides in as an input)
// Output: states [T, 896], after ln_post; out0 [T, 1024], the projector's
//
// T, the window's real tokens, is setTokens()'s: the padded tail of the last chunk is
// cut before the blocks, whose attention spans the whole window.
/////////////////////////////////////////////////////////////////////////////////////////
struct AudioEncoder : public vai::NodeGroup
{
    struct Config
    {
        vai::TransformerConfig base;
        uint32_t channels;   // of the conv stack
        uint32_t bins;       // mel bins after it
        uint32_t outDim;
    };

    vai::node::Convolution conv1, conv2, conv3;   // [C, 1, 128, 100] -> [C, 480, 16, 13]
    vai::node::Permute timeMajor;                 //                  -> [C, 13, 480, 16]
    vai::node::Reshape flatten;                   //                  -> [C * 13, 7680]
    vai::node::Linear convOut;                    //                  -> [C * 13, 896]
    vai::node::Add addPositions;
    vai::node::Slice realTokens;   //                  -> [T, 896]
    EncoderTransformer transformer;
    vai::node::Linear proj1, proj2;   // -> [T, 896] -> [T, 1024]

    AudioEncoder(const Config& config)
    : conv1({ .inChannels = 1, .outChannels = config.channels, .kernelSize = 3, .stride = 2, .actType = vai::ActType::Gelu })
    , conv2({ .inChannels = config.channels, .outChannels = config.channels, .kernelSize = 3, .stride = 2, .actType = vai::ActType::Gelu })
    , conv3({ .inChannels = config.channels, .outChannels = config.channels, .kernelSize = 3, .stride = 2, .actType = vai::ActType::Gelu })
    , timeMajor({ 0, 3, 1, 2 })
    , flatten({ -1, int64_t(config.channels) * config.bins })
    , convOut({ .inDim = config.channels * config.bins, .outDim = config.base.embedDim })
    , realTokens({ .axis = 0, .start = 0, .count = kTokensPerChunk })
    , transformer({ .base = config.base })
    , proj1({ .inDim = config.base.embedDim, .outDim = config.base.embedDim, .actType = vai::ActType::Gelu })
    , proj2({ .inDim = config.base.embedDim, .outDim = config.outDim })
    {
        // clang-format off
        conv1 - conv2 - conv3 - timeMajor - flatten - convOut - "in0"/addPositions - realTokens - transformer - proj1 - proj2;
        // clang-format on

        defineSlot("in0", conv1.slot("in0"));
        defineSlot("positions", addPositions.slot("in1"));
        defineSlot("states", transformer.slot("out0"));
        defineSlot("out0", proj2.slot("out0"));
    }

    // The window's real tokens; the caller re-records when it changes.
    void setTokens(uint32_t tokens) { realTokens.config_.count = tokens; }

    void setCausalMask(eva::Buffer buffer) { transformer.setCausalMask(buffer); }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Net - the encoder and the decoder as two graphs in one net
//
// The encoder runs once per window; the windows' audio tokens go back in, in order, as an
// input of the decoder's prefill, between the prompt's text before and after them. A call feeds one side's inputs,
// so only that side runs.
/////////////////////////////////////////////////////////////////////////////////////////
struct Net : public vai::NeuralNet
{
    ModelConfig modelCfg;
    RuntimeConfig runtimeCfg;
    uint32_t maxRuntimeContext;

    AudioEncoder encoder;

    vai::node::TokenEmbedding embedPrefix;   // the text ahead of the audio; embedding's weights
    vai::node::TokenEmbedding embedding;     // the text after it, and each generated token
    vai::node::Concat catTokens;   // [prefix text ; audio tokens ; text], each optional
    DecoderTransformer decoder;
    vai::node::Linear lmHead;   // tied to the embedding
    vai::node::Argmax argmax;

    std::vector<float> chunkPositions;   // [13, 896], every chunk's
    eva::Buffer bidirectionalMask;
    eva::Buffer causalMask;

    Net(const vai::NeuralNetConfig& netCfg, const ModelConfig& modelCfg = {}, const RuntimeConfig& runtimeCfg = {})
    : NeuralNet(netCfg)
    , modelCfg(modelCfg)
    , runtimeCfg(runtimeCfg)
    , maxRuntimeContext(std::min(runtimeCfg.maxRuntimeContext, modelCfg.maxTrainedContext))
    , encoder({
          .base = modelCfg.encoder,
          .channels = modelCfg.convChannels,
          .bins = modelCfg.convBins(),
          .outDim = modelCfg.audioDim,
      })
    , embedPrefix({ .vocabSize = modelCfg.vocabSize, .embedDim = modelCfg.decoder.embedDim })
    , embedding({ .vocabSize = modelCfg.vocabSize, .embedDim = modelCfg.decoder.embedDim })
    , catTokens({ .inputCount = 3, .allowPartialInputs = true })
    , decoder({
          .base = modelCfg.decoder,
          .kvCacheSize = maxRuntimeContext,
          .kvCacheDtype = runtimeCfg.kvCacheDtype,
          .sliceLastRow = true,
          .gatingLastOut = true,
      })
    , lmHead({ .inDim = modelCfg.decoder.embedDim, .outDim = modelCfg.vocabSize })
    , chunkPositions(qwen3asr::chunkPositions(modelCfg.encoder.embedDim))
    {
        VAI_ASSERT(modelCfg.audioDim == modelCfg.decoder.embedDim);
        this->runtimeCfg.maxRuntimeContext = maxRuntimeContext;

        // clang-format off
        input("inMel") - encoder - output("audioFeatures");
        input("inPositions") - "positions"/encoder;
        encoder/"states" - output("encoderStates");

        input("inPrefixIds") - embedPrefix - "in0"/catTokens;
        input("inAudio")                   - "in1"/catTokens;
        input("inTokenIds")  - embedding   - "in2"/catTokens;
        catTokens - decoder - lmHead - argmax - output("nextTokenId");
        lmHead - output("logits");
        // clang-format on

        // Greedy picks from FP32 logits whatever the activations are.
        lmHead.setODtype(vai::Dtype::Fp32, dtypeKey());

        bidirectionalMask = vai::createCausalMask(device(), 0);
        encoder.setCausalMask(bidirectionalMask);
        causalMask = vai::createCausalMask(device(), 1);
        decoder.setCausalMask(causalMask);
    }

    // Input: chunks [C, 1, 128, 100] of one window (windowChunks), tokens its real ones.
    // Output: features [tokens, 1024], the window's audio tokens, on the GPU; states
    //         [tokens, 896] before the projector, if asked for.
    // Leaves the decoder be. The features stay valid until the next encode().
    void encode(const vai::Tensor& chunks, uint32_t tokens, vai::Tensor* features, vai::Tensor* states = nullptr)
    {
        VAI_ASSERT(features);
        const uint32_t C = chunks.shape()[0];
        if (tokens == 0 || tokens > C * kTokensPerChunk || C > modelCfg.windowChunks)
            throw std::invalid_argument("qwen3asr::Net::encode: " + std::to_string(tokens) + " tokens in " +
                                        std::to_string(C) + " chunks");

        sync();   // The previous window's features may still be read.
        if (encoder.realTokens.config_.count != tokens)
        {
            encoder.setTokens(tokens);
            invalidateCommandBuffer();
        }

        const uint32_t D = modelCfg.encoder.embedDim;
        std::vector<float> positions(size_t(C) * kTokensPerChunk * D);
        for (uint32_t c = 0; c < C; ++c)
            std::copy(chunkPositions.begin(), chunkPositions.end(), positions.begin() + size_t(c) * chunkPositions.size());
        // Added to convOut's output, so it takes that tensor's dtype (Add wants both alike).
        positionsTensor_ = vai::Tensor({ C * kTokensPerChunk, D }, config().oDefaultDtype).setFloats(positions);

        vai::TensorRefDict outputs = { { "audioFeatures", features } };
        if (states)
            outputs.emplace("encoderStates", states);
        (*this)({ { "inMel", chunks }, { "inPositions", positionsTensor_ } }, std::move(outputs));
    }

    // One prefill piece after the cached ones, in one forward: text ids, audio tokens, then
    // text ids, any of them left out (an invalid tensor). Output: nextTokenId [1] when asked
    // for, the greedy pick after the piece, and the logits [1, vocab] it came from. A piece
    // without nextTokenId runs no head.
    //
    // One forward rather than one per part: a short run of rows costs about what a long one
    // does on some GPUs, so the prompt's head going in apart would cost a whole pass.
    void prefill(const vai::Tensor& prefixIds, const vai::Tensor& audio, const vai::Tensor& tokenIds,
                 vai::Tensor* nextTokenId, vai::Tensor* logits = nullptr)
    {
        step(prefixIds, audio, tokenIds, rowsOf(prefixIds, audio, tokenIds), nextTokenId, logits, 1);
    }

    // prefill() with the greedy pick after each of the piece's last `rows` rows: picks
    // [rows]. With text ids fed after the prompt, pick i says what greedy decoding would
    // have generated in place of the i-th of them, so a guess at the text is checked in
    // one forward.
    void prefillPicks(const vai::Tensor& prefixIds, const vai::Tensor& audio, const vai::Tensor& tokenIds,
                      uint32_t rows, vai::Tensor* picks)
    {
        VAI_ASSERT(picks);
        const uint32_t n = rowsOf(prefixIds, audio, tokenIds);
        if (rows == 0 || rows > n)
            throw std::invalid_argument("qwen3asr::Net::prefillPicks: " + std::to_string(rows) + " of " +
                                        std::to_string(n) + " rows");
        step(prefixIds, audio, tokenIds, n, picks, nullptr, rows);
    }

    // Input/output: inoutTokenId [1], previous token replaced by the next token.
    void decode(vai::Tensor* inoutTokenId, vai::Tensor* logits = nullptr)
    {
        VAI_ASSERT(inoutTokenId);
        step({}, {}, *inoutTokenId, 1, inoutTokenId, logits, 1);
    }

    void resetCache()
    {
        sync();   // The GPU may still be reading the caches' counts.
        decoder.resetCache();
        tokensSoFar_ = 0;
    }

    // Keeps the first n positions of the KV cache and forgets the rest; the next piece
    // goes in at position n.
    void truncateCache(uint32_t n)
    {
        if (n > tokensSoFar_)
            throw std::invalid_argument("qwen3asr::Net::truncateCache: " + std::to_string(n) + " of " +
                                        std::to_string(tokensSoFar_) + " positions");
        sync();
        for (auto& block : decoder.blocks)
            *(uint32_t*)block.mhAttn.cacheMgr->endPos().map() = n;
        tokensSoFar_ = n;
    }

    uint32_t tokensSoFar() const { return tokensSoFar_; }

private:
    uint32_t tokensSoFar_ = 0;   // in the KV cache
    uint32_t headRows_ = 1;      // the rows the last block carries on to the head
    vai::Tensor positionsTensor_;

    static uint32_t rowsOf(const vai::Tensor& a, const vai::Tensor& b, const vai::Tensor& c)
    {
        auto rows = [](const vai::Tensor& t) { return t.validShape() ? t.shape()[0] : 0u; };
        const uint32_t n = rows(a) + rows(b) + rows(c);
        if (n == 0)
            throw std::invalid_argument("qwen3asr::Net::prefill: an empty piece");
        return n;
    }

    // The caches advance their counts on the GPU, one forward after another.
    void step(const vai::Tensor& prefixIds, const vai::Tensor& audio, const vai::Tensor& tokenIds, uint32_t n,
              vai::Tensor* nextTokenId, vai::Tensor* logits, uint32_t headRows)
    {
        if (headRows != headRows_)
        {
            auto& lastRows = decoder.blocks.back().lastRow->config_;
            lastRows.start = -int64_t(headRows);
            lastRows.count = headRows;
            headRows_ = headRows;
            invalidateCommandBuffer();
        }
        // The cache does not check its bound on the GPU: a row past it lands in another head's.
        if (n > maxRuntimeContext - tokensSoFar_)
            throw std::length_error("qwen3asr::Net: " + std::to_string(n) + " more tokens after " +
                                    std::to_string(tokensSoFar_) + ", the context holds " +
                                    std::to_string(maxRuntimeContext));
        tokensSoFar_ += n;

        decoder.setGateOpen(nextTokenId != nullptr);

        vai::TensorRefDict outputs;
        if (nextTokenId)
            outputs.emplace("nextTokenId", nextTokenId);
        if (logits)
            outputs.emplace("logits", logits);

        vai::TensorDict inputs;
        if (prefixIds.validShape())
            inputs.emplace("inPrefixIds", prefixIds);
        if (audio.validShape())
            inputs.emplace("inAudio", audio);
        if (tokenIds.validShape())
            inputs.emplace("inTokenIds", tokenIds);

        (*this)(std::move(inputs), std::move(outputs), false);
    }
};


}   // namespace model::experimental::qwen3asr

#endif   // EXPERIMENTAL_QWEN3ASR_NET_H
