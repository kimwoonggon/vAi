/*=============================================================================
  Written by   (contributor)
  Model        SAM 3 (Meta, 2025) image detector: text-prompted instance
               segmentation ("segment anything with concepts"). Perception
               Encoder ViT-L+ (window / global attention, 2D axial RoPE) with an
               FPN neck, a CLIP text encoder, a 6-layer DETR encoder fusing the
               image with the prompt, a 6-layer DETR decoder (200 queries and a
               presence token, BoxRPB cross-attention, box refinement), a pixel
               decoder and dot-product scoring; exemplar boxes (positive / negative)
               join the text prompt through a 3-layer geometry encoder (ROI-aligned
               image features, box coordinates, labels, a CLS token). Reference: Hugging Face
               transformers' Sam3Model (Apache-2.0).
=============================================================================*/

#ifndef EXPERIMENTAL_SAM3_NET_H
#define EXPERIMENTAL_SAM3_NET_H

#include "groups/detr.h"
#include "groups/two-way.h"
#include "groups/vision.h"
#include "vai/groups/transformer.h"
#include "vai/nodes/add.h"
#include "vai/nodes/concat.h"
#include "vai/nodes/convolution.h"
#include "vai/nodes/group-norm.h"
#include "vai/nodes/layer-norm.h"
#include "vai/nodes/linear.h"
#include "vai/nodes/nearest-upsample.h"
#include "vai/nodes/permute.h"
#include "vai/nodes/reshape.h"
#include "vai/nodes/slice.h"
#include "vai/nodes/token-embedding.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>


namespace model::experimental::sam3 {

using TextModel = vai::group::Transformer<vai::TransformerType::Classic>;


/////////////////////////////////////////////////////////////////////////////////////////
// ModelConfig - SAM 3 (facebook/sam3), and tiny-random/sam3 (the same architecture at
// tiny widths, random weights) for testing without the gated checkpoint
/////////////////////////////////////////////////////////////////////////////////////////
struct ModelConfig
{
    const char* variant;                       // checkpoint folder under data/ckpts/sam3/
    uint32_t imageSize = 1008;                 // input side, squashed to it
    uint32_t patchSize = 14;                   // ViT patch
    uint32_t window = 24;                      // ViT attention window, in patches
    std::vector<uint32_t> globalBlocks = { 7, 15, 23, 31 };   // ViT global-attention blocks
    uint32_t fpnDim = 256;                     // FPN channels
    uint32_t dim = 256;                        // DETR encoder / decoder width
    uint32_t heads = 8;                        // DETR heads
    uint32_t detrHidden = 2048;                // DETR MLP hidden
    uint32_t encoderLayers = 6;                // DETR encoder
    uint32_t decoderLayers = 6;                // DETR decoder
    uint32_t queries = 200;                    // object queries (and one presence token)
    uint32_t vocabSize = 49408;                // CLIP
    uint32_t maxTokens = 32;                   // CLIP context
    uint32_t gnGroups = 8;                     // pixel decoder GroupNorm
    uint32_t geometryLayers = 3;               // the exemplar (box) prompt's encoder
    uint32_t roiSize = 7;                      // its roi_align output side
    // The interactive (point / box) head: Sam3TrackerModel's prompt encoder and mask decoder
    uint32_t trackerLayers = 2;                // two-way transformer blocks
    uint32_t trackerHidden = 2048;             // their MLP
    uint32_t maskTokens = 4;                   // single-mask token, then the 3 multimask ones
    uint32_t maskInChannels = 16;              // the mask prompt's embedding width

    vai::TransformerConfig vision = vm(32, 1024, 16, 4736);   // Perception Encoder ViT
    vai::TransformerConfig text = lm(24, 1024, 16, 4096);     // CLIP text

    constexpr uint32_t grid() const { return imageSize / patchSize; }   // 72
    constexpr uint32_t tokens() const { return grid() * grid(); }       // 5184
    constexpr uint32_t maskSize() const { return 4 * grid(); }          // 288
    constexpr uint32_t headDim() const { return dim / heads; }
    constexpr uint32_t rpbHeadDim() const { return headDim() + 2 * grid(); }   // the RPB attention's width
    constexpr uint32_t roiBins() const { return roiSize * roiSize; }
    // An exemplar's host row (see GeometryNet): cx cy w h, the centre's sine (D), h w, the label one-hot.
    constexpr uint32_t boxFeatures() const { return 4 + dim + 2 + 2; }

    static ModelConfig sam3() { return { .variant = "facebook-sam3.1" }; }   // facebook-sam3 loads too: same shapes
    static ModelConfig tinyRandom()
    {
        return {
            .variant = "tiny-random-sam3",
            .globalBlocks = { 1, 3, 5, 7 },
            .fpnDim = 16,
            .dim = 16,
            .heads = 2,
            .detrHidden = 32,
            .trackerHidden = 32,
            .vision = vm(8, 16, 2, 32),
            .text = lm(2, 16, 2, 32),
        };
    }

private:
    static vai::TransformerConfig vm(uint32_t L, uint32_t D, uint32_t H, uint32_t ffn)
    {
        return {
            .nBlocks = L,
            .embedDim = D,
            .headDim = D / H,
            .ffnHiddenDim = ffn,
            .ffnActType = vai::ActType::Gelu,
            .normEps = 1e-6f,
            .ropeCfg = vai::RopeConfig{ .posType = vai::RopePosType::Grid2D, .base = 10000.0f },
        };
    }
    static vai::TransformerConfig lm(uint32_t L, uint32_t D, uint32_t H, uint32_t ffn)
    {
        return {
            .nBlocks = L,
            .embedDim = D,
            .headDim = D / H,
            .ffnHiddenDim = ffn,
            .ffnActType = vai::ActType::Gelu,
            .normEps = 1e-5f,
            .ropeCfg = std::nullopt,
        };
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// VisionNet - pixels to the three FPN levels the detector reads
// Input : inPixels [3, S, S]
// Output: outFpn0 [F, 4G, 4G], outFpn1 [F, 2G, 2G], outFpn2 [F, G, G] (CHW),
//         outFpn2Hwc [G*G, F]
// debug : outVit [G*G, D] (raster), outLnPre, outBlock<i> (window order) for the blocks
//         in debugBlocks
/////////////////////////////////////////////////////////////////////////////////////////
struct VisionNet : public vai::NeuralNet
{
    group::VisionBackbone backbone;
    group::FpnLevel fpn0, fpn1, fpn2;

    VisionNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m, const std::vector<uint32_t>& debugBlocks = {})
    : NeuralNet(netCfg)
    , backbone({
          .imageSize = m.imageSize,
          .patchSize = m.patchSize,
          .window = m.window,
          .globalBlocks = m.globalBlocks,
          .trf = m.vision,
      })
    , fpn0(m.grid(), m.vision.embedDim, m.fpnDim, 4, false)
    , fpn1(m.grid(), m.vision.embedDim, m.fpnDim, 2, false)
    , fpn2(m.grid(), m.vision.embedDim, m.fpnDim, 1, true)
    {
        // clang-format off
        input("inPixels") - backbone;
        backbone - fpn0 - output("outFpn0");
        backbone - fpn1 - output("outFpn1");
        backbone - fpn2 - output("outFpn2");
        fpn2/"hwc" - output("outFpn2Hwc");

        backbone - output("outVit");
        backbone.lnPre - output("outLnPre");
        for (uint32_t i : debugBlocks)
            backbone.blocks[i] - output("outBlock" + std::to_string(i));
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// TextNet - the prompt's valid tokens to the detector's text features
// Input : inIds [n] (BOS .. EOS, no padding: CLIP is causal, so the valid rows are
//         those of the padded forward)
// Output: outText [n, 256] (text_projection of CLIP's last_hidden_state),
//         outScoreText [n, 256] (the scoring head's text_mlp + residual + norm; the
//         host mean-pools it and applies text_proj)
// debug : outTextHidden [n, 1024]
/////////////////////////////////////////////////////////////////////////////////////////
struct TextNet : public vai::NeuralNet
{
    vai::node::TokenEmbedding embedding;
    TextModel clip;
    vai::node::Linear projection;
    vai::group::FeedForward scoreMlp;
    vai::node::LayerNorm scoreNorm;

    vai::OwnedBuffer causalMask, zeroCount;

    TextNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m)
    : NeuralNet(netCfg)
    , embedding({ .vocabSize = m.vocabSize, .embedDim = m.text.embedDim, .posTableSize = m.maxTokens })
    , clip({ .base = m.text })
    , projection({ .inDim = m.text.embedDim, .outDim = m.dim })
    , scoreMlp({ .inDim = m.dim, .hiddenDim = m.detrHidden, .outDim = m.dim, .actType = vai::ActType::Relu,
                 .acceptResidual = true })
    , scoreNorm({})
    {
        // clang-format off
        input("inIds") - embedding - clip - projection - output("outText");
        projection - scoreMlp - scoreNorm - output("outScoreText");
        projection - "residual"/scoreMlp;
        clip - output("outTextHidden");
        // clang-format on

        causalMask = vai::createCausalMask(device(), 1);
        clip.setCausalMask(causalMask);
        zeroCount = device().createBuffer({
            .size = sizeof(uint32_t),
            .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
            .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
        });
        *(uint32_t*)zeroCount.map() = 0;   // positions 0 .. n-1
        embedding.setKvCacheCounter(zeroCount);
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// EncoderNet - the image fused with the prompt, and everything after it that does not
// depend on the decoder's queries
// Input : inFpn2 [T, F] (channels last), inPos [T, F] (its sine encoding), inText [n, D],
//         inFpn1 [F, 2G, 2G], inFpn0 [F, 4G, 4G]
// Output: outMemory [T, D], outMemPos [T, D] (memory + pos: the decoder's keys),
//         outPixelEmbed [F, 4G, 4G], outInstance [(4G)^2, F] (instance_projection, channels
//         last: the mask product's right side), outSemantic [1, 4G, 4G]
// debug : outEnc0 (encoder layer 0), outMaskEnc (after the prompt cross-attention)
//
// Mask decoder: m = memory + prompt_cross_attn(norm(memory), text); then from 72 to 288:
// nearest x2, + the FPN level, conv 3 x 3, GroupNorm(8) + ReLU, twice.
/////////////////////////////////////////////////////////////////////////////////////////
struct EncoderNet : public vai::NeuralNet
{
    vai::node::Identity text, pos;
    std::vector<group::EncoderLayer> layers;
    vai::node::Add memPos;
    vai::node::LayerNorm promptNorm;
    group::Mha promptAttn;
    vai::node::Reshape toMap;
    vai::node::Permute toChw;
    vai::node::NearestUpsample up1, up2;
    vai::node::Add skip1, skip2;
    vai::node::Convolution conv1, conv2;
    vai::node::GroupNorm norm1, norm2;
    vai::node::Convolution semantic;
    vai::node::Permute pixelHwc;
    vai::node::Reshape pixelRows;
    vai::node::Linear instance;

    EncoderNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m)
    : NeuralNet(netCfg)
    , promptNorm({})
    , promptAttn(group::crossMha(m.dim, m.heads))
    , toMap({ m.grid(), m.grid(), m.dim }, 0)
    , toChw({ 2, 0, 1 })
    , up1(2)
    , up2(2)
    , conv1({ .inChannels = m.dim, .outChannels = m.dim, .kernelSize = 3, .stride = 1 })
    , conv2({ .inChannels = m.dim, .outChannels = m.dim, .kernelSize = 3, .stride = 1 })
    , norm1({ .groups = m.gnGroups, .actType = vai::ActType::Relu })
    , norm2({ .groups = m.gnGroups, .actType = vai::ActType::Relu })
    , semantic({ .inChannels = m.dim, .outChannels = 1, .kernelSize = 1, .stride = 1 })
    , pixelHwc({ 1, 2, 0 })
    , pixelRows({ m.maskSize() * m.maskSize(), m.dim }, 0)
    , instance({ .inDim = m.dim, .outDim = m.dim })
    {
        layers.reserve(m.encoderLayers);
        for (uint32_t i = 0; i < m.encoderLayers; ++i)
            layers.emplace_back(m.dim, m.heads, m.detrHidden);

        // clang-format off
        input("inText") - text;
        input("inPos") - pos;
        input("inFpn2") - layers[0];
        for (uint32_t i = 0; i < m.encoderLayers; ++i)
        {
            if (i > 0)
                layers[i - 1] - layers[i];
            text - "text"/layers[i];
            pos -  "pos"/layers[i];
        }
        auto& memory = layers.back();
        memory - output("outMemory");
        memory - "in0"/memPos;
        pos -    "in1"/memPos;
        memPos - output("outMemPos");

        memory - promptNorm - "Q"/promptAttn;
        text -                "K"/promptAttn;
        text -                "V"/promptAttn;
        memory -              "residual"/promptAttn;
        promptAttn - output("outMaskEnc");
        promptAttn - toMap - toChw - up1 - "in0"/skip1;
        input("inFpn1") -                  "in1"/skip1;
        skip1 - conv1 - norm1 - up2 - "in0"/skip2;
        input("inFpn0") -             "in1"/skip2;
        skip2 - conv2 - norm2 - output("outPixelEmbed");
        norm2 - semantic - output("outSemantic");
        norm2 - pixelHwc - pixelRows - instance - output("outInstance");
        layers[0] - output("outEnc0");
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// GeometryImageNet - what the exemplar prompt reads of the image, once per image
// Input : inFpn2 [T, F] (channels last), inPos [T, F] (its sine encoding)
// Output: outNormChw [F, T] (vision_layer_norm over the channels, then channels first: the
//         weight GeometryNet's ROI product binds), outImagePos [T, F] (fpn2 + pos: the
//         geometry layers' cross-attention keys)
/////////////////////////////////////////////////////////////////////////////////////////
struct GeometryImageNet : public vai::NeuralNet
{
    vai::node::LayerNorm norm;
    vai::node::Permute toChw;
    vai::node::Add imagePos;

    GeometryImageNet(const vai::NeuralNetConfig& netCfg)
    : NeuralNet(netCfg)
    , norm({})
    , toChw({ 1, 0 })
    {
        // clang-format off
        input("inFpn2") - norm - toChw - output("outNormChw");
        input("inFpn2") - "in0"/imagePos;
        input("inPos") -  "in1"/imagePos;
        imagePos - output("outImagePos");
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// GeometryNet - Sam3GeometryEncoder: N exemplar boxes to N + 1 prompt tokens, joined to the
// text's
// Input : inBoxRows [N, 4 + D + 4] (host, per box: cx cy w h normalized, the centre's sine
//         encoding pos_y | pos_x (D), h w, then the label one-hot neg | pos), inRoi [N*R*R, T]
//         (host: roi_align's bilinear weights, one row per (box, bin), over the 72 level),
//         inCls [1, D] (cls_embed), inImage [T, D] (fpn2, channels last), inImagePos [T, D]
//         (GeometryImageNet's), inText [n, D] (TextNet's outText)
// Output: outGeo [N + 1, D] (the geometry encoder's last_hidden_state), outPrompt [n + N + 1,
//         D] (text then geometry: what the DETR encoder, decoder and mask decoder read),
//         outScoreGeo [N + 1, D] (the scoring head's text_mlp + residual + norm on the
//         geometry rows; row-wise, so the text's rows are TextNet's outScoreText)
// debug : outRoi [N*R*R, F] (the ROI-aligned normed features)
//
//   roi    = W_roi x norm(fpn2)                     roi_align as a product (MaskNet's bound
//                                                   weight: outNormChw); aligned=False,
//                                                   adaptive sampling, built on the host
//   tokens = box_rows x [direct | pos_enc | label]^T + pool_project(roi)   (one Linear: the
//            direct projection, the centre's encoding projection and the label embedding share
//            it, their columns side by side; the 7 x 7 conv as a Linear over (bin, channel))
//   x      = prompt_norm(final_proj([tokens; cls]))
//   x      = output_norm(3 x GeometryLayer(x, fpn2 + pos, fpn2))
/////////////////////////////////////////////////////////////////////////////////////////
struct GeometryNet : public vai::NeuralNet
{
    vai::node::Linear roi;           // weight: GeometryImageNet's outNormChw (bind)
    vai::node::Reshape roiRows;      // [N, R*R*F]
    vai::node::Linear poolProject;   // boxes_pool_project (7 x 7 conv)
    vai::node::Linear boxProject;    // direct + pos_enc + label, + the pooled term
    vai::node::Concat withCls;
    vai::node::Linear finalProj;
    vai::node::LayerNorm promptNorm;
    vai::node::Identity image, imagePos;
    std::vector<group::GeometryLayer> layers;
    vai::node::LayerNorm outputNorm;
    vai::node::Concat prompt;
    vai::group::FeedForward scoreMlp;
    vai::node::LayerNorm scoreNorm;

    GeometryNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m)
    : NeuralNet(netCfg)
    , roi({ .inDim = m.tokens(), .outDim = m.fpnDim })
    , roiRows({ -1, int64_t(m.roiBins()) * m.fpnDim }, 0)
    , poolProject({ .inDim = m.roiBins() * m.fpnDim, .outDim = m.dim })
    , boxProject({ .inDim = m.boxFeatures(), .outDim = m.dim, .acceptResidual = true })
    , withCls({ .axis = 0 })
    , finalProj({ .inDim = m.dim, .outDim = m.dim })
    , promptNorm({})
    , outputNorm({})
    , prompt({ .axis = 0 })
    , scoreMlp({ .inDim = m.dim, .hiddenDim = m.detrHidden, .outDim = m.dim, .actType = vai::ActType::Relu,
                 .acceptResidual = true })
    , scoreNorm({})
    {
        layers.reserve(m.geometryLayers);
        for (uint32_t i = 0; i < m.geometryLayers; ++i)
            layers.emplace_back(m.dim, m.heads, m.detrHidden);

        // clang-format off
        input("inRoi") - roi - roiRows - poolProject - "residual"/boxProject;
        input("inBoxRows") - boxProject - "in0"/withCls;
        input("inCls") -                  "in1"/withCls;
        withCls - finalProj - promptNorm - layers[0];
        input("inImage") - image;
        input("inImagePos") - imagePos;
        for (uint32_t i = 0; i < m.geometryLayers; ++i)
        {
            if (i > 0)
                layers[i - 1] - layers[i];
            image -    "image"/layers[i];
            imagePos - "imagePos"/layers[i];
        }
        layers.back() - outputNorm - output("outGeo");
        input("inText") - "in0"/prompt;
        outputNorm -      "in1"/prompt;
        prompt - output("outPrompt");
        outputNorm - scoreMlp - scoreNorm - output("outScoreGeo");
        outputNorm - "residual"/scoreMlp;
        roi - output("outRoi");
        // clang-format on
    }

    void bind(const vai::Tensor& normChw) { roi["weight"] = normChw; }
};


/////////////////////////////////////////////////////////////////////////////////////////
// DecoderLayerNet - one DETR decoder layer and the heads that read it
// Input : inHidden [Q+1, D] (presence token first), inSine [Q, 2D] (the boxes' sine
//         embedding), inDy / inDx [Q*G, 2] (the RPB deltas), inZeroRow [1, D],
//         inZeroBias [H, 1, 2G], inOnehot [H, T, 2G], inText [n, D], inMemory [T, D],
//         inMemPos [T, D]
// Output: outHidden [Q+1, D], outDelta [Q, 4] (box_head of the normed queries),
//         outPresence [1, 1] (unclamped); the last layer also outProjQueries [Q, D]
//         (the scoring head's query_proj) and outMaskEmbed [Q, D] (mask_embedder)
// debug : outQueryPos [Q+1, D], outNormed [Q, D] (output_layer_norm of the queries)
//
// One net per layer: between two layers the host refines the boxes and turns them into
// the next layer's sine embedding and RPB deltas (sin / cos / log2 / sign, which vAi's
// activations do not have; a few hundred values a layer).
/////////////////////////////////////////////////////////////////////////////////////////
struct DecoderLayerNet : public vai::NeuralNet
{
    group::Mlp refPointHead;   // 2D -> D -> D
    vai::node::Concat catQpos;
    group::RpbBias rpb;
    group::DecoderLayer layer;
    vai::node::Slice queryRows, presenceRow;
    vai::node::LayerNorm outputNorm, presenceNorm;
    group::Mlp boxHead, presenceHead;
    std::optional<vai::node::Linear> queryProj;
    std::optional<group::Mlp> maskEmbedder;

    DecoderLayerNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m, bool last)
    : NeuralNet(netCfg)
    , refPointHead({ 2 * m.dim, m.dim, m.dim })
    , catQpos({ .axis = 0 })
    , rpb(m.dim, m.heads, m.queries, m.grid())
    , layer(m.dim, m.heads, m.detrHidden, m.grid())
    , queryRows({ .axis = 0, .start = 1, .count = m.queries })
    , presenceRow({ .axis = 0, .start = 0, .count = 1 })
    , outputNorm({})
    , presenceNorm({})
    , boxHead({ m.dim, m.dim, m.dim, 4 })
    , presenceHead({ m.dim, m.dim, m.dim, 1 })
    {
        if (last)
        {
            queryProj.emplace(vai::node::Linear::Config{ .inDim = m.dim, .outDim = m.dim });
            maskEmbedder.emplace(std::vector<uint32_t>{ m.dim, m.dim, m.dim, m.dim });
        }

        // clang-format off
        input("inZeroRow") -                 "in0"/catQpos;
        input("inSine") - refPointHead -     "in1"/catQpos;
        catQpos - output("outQueryPos");

        input("inDy") -       "dy"/rpb;
        input("inDx") -       "dx"/rpb;
        input("inZeroBias") - "zeros"/rpb;

        input("inHidden") - layer;
        catQpos -               "qpos"/layer;
        rpb -                   "bias"/layer;
        input("inOnehot") -     "onehot"/layer;
        input("inText") -       "text"/layer;
        input("inMemory") -     "memory"/layer;
        input("inMemPos") -     "memPos"/layer;
        layer - output("outHidden");

        layer - queryRows - outputNorm - boxHead - output("outDelta");
        outputNorm - output("outNormed");
        layer - presenceRow - presenceNorm - presenceHead - output("outPresence");
        if (last)
        {
            outputNorm - *queryProj - output("outProjQueries");
            outputNorm - *maskEmbedder - output("outMaskEmbed");
        }
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// MaskNet - pred_masks = einsum("qc,chw->qhw", mask_embed, instance_embeds)
// Input : inMaskEmbed [Q, F]
// Output: outMasks [Q, (4G)^2]
//
// A Linear whose weight is EncoderNet's outInstance [(4G)^2, F]: an activation, bound to
// the "weight" slot as the GPU tensor it already is (bind() before the first forward;
// the buffer is EncoderNet's, rewritten by each of its forwards, so this net reads
// whatever the last encoder forward wrote). The weight is read as plain rows, the layout
// every Linear path but AMD's / Intel's packed ones keeps.
/////////////////////////////////////////////////////////////////////////////////////////
struct MaskNet : public vai::NeuralNet
{
    vai::node::Linear product;

    // inDim: the detector's D, or the click decoder's D / 8 (hypernetwork outputs against the
    // upscaled embedding, the same product).
    MaskNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m, uint32_t inDim = 0)
    : NeuralNet(netCfg)
    , product({ .inDim = inDim ? inDim : m.dim, .outDim = m.maskSize() * m.maskSize() })
    {
        // clang-format off
        input("inMaskEmbed") - product - output("outMasks");
        // clang-format on
    }

    void bind(const vai::Tensor& instance) { product["weight"] = instance; }
};


/////////////////////////////////////////////////////////////////////////////////////////
// TrackerNeckNet - the interactive head's own FPN on the shared ViT output, once per image
// Input : inVit [G*G, D] (VisionNet's outVit, raster)
// Output: outS0 [(4G)^2, F/8] (conv_s0 of the 288 level), outS1 [(2G)^2, F/4] (conv_s1 of
//         the 144 level), outEmbed [G*G, F] (the 72 level), all channels last
//
// Sam3TrackerModel.get_image_embeddings: the vision encoder's neck is the tracker's
// (interactive_convs in sam3.1, sam2_convs in sam3), not the detector's; the mask decoder's
// conv_s0 / conv_s1 run once here, as HF precomputes them. No no-memory term: HF adds it
// to the 0.5x level it then drops (see hf::loadTrackerNeck).
/////////////////////////////////////////////////////////////////////////////////////////
struct TrackerNeckNet : public vai::NeuralNet
{
    group::FpnLevel fpn0, fpn1, fpn2;
    vai::node::Linear convS0, convS1;

    TrackerNeckNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m)
    : NeuralNet(netCfg)
    , fpn0(m.grid(), m.vision.embedDim, m.fpnDim, 4, true)
    , fpn1(m.grid(), m.vision.embedDim, m.fpnDim, 2, true)
    , fpn2(m.grid(), m.vision.embedDim, m.fpnDim, 1, true)
    , convS0({ .inDim = m.fpnDim, .outDim = m.fpnDim / 8 })
    , convS1({ .inDim = m.fpnDim, .outDim = m.fpnDim / 4 })
    {
        // clang-format off
        input("inVit") - fpn0;
        input("inVit") - fpn1;
        input("inVit") - fpn2;
        fpn0/"hwc" - convS0 - output("outS0");
        fpn1/"hwc" - convS1 - output("outS1");
        fpn2/"hwc" - output("outEmbed");
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ClickNet - one click: the two-way transformer, the upscaling and the heads
// Input : inTokens [N, D] (host: obj_score, iou, 4 mask tokens, then the prompt's sparse
//         embeddings; also the queries' positional term), inImage [G*G, D] (outEmbed),
//         inDense [G*G, D] (no_mask_embed broadcast, or MaskEmbedNet's output), inPe
//         [G*G, D] (the image-wide positional encoding), inS0, inS1 (TrackerNeckNet)
// Output: outUpscaled [(4G)^2, D/8], outHyper [4, D/8] (the 4 mask tokens' hypernetwork
//         MLPs), outIou [1, 4] (before the sigmoid), outObj [1, 1]
// debug : outQueries [N, D], outKeys [G*G, D] (the transformer's outputs)
//
// The mask logits are outHyper x outUpscaled^T: MaskNet, bound to outUpscaled. N follows
// the prompt (6 + points + 1 pad, or + 3 per box), so a new count re-records the net.
/////////////////////////////////////////////////////////////////////////////////////////
struct ClickNet : public vai::NeuralNet
{
    vai::node::Identity tokens, pe;
    vai::node::Add dense;
    std::vector<group::TwoWayBlock> blocks;
    vai::node::Add qPe, kPe;
    group::Mha finalAttn;
    vai::node::LayerNorm finalNorm;
    group::Upscale upscale;
    vai::node::Slice objRow, iouRow;
    std::vector<vai::node::Slice> maskRows;
    std::vector<group::Mlp> hyper;
    vai::node::Concat hyperCat;
    group::Mlp iouHead, objHead;

    ClickNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m)
    : NeuralNet(netCfg)
    , finalAttn(group::trackerMha(m.fpnDim, m.heads, 2, true))
    , finalNorm({})
    , upscale(m.grid(), m.fpnDim)
    , objRow({ .axis = 0, .start = 0, .count = 1 })
    , iouRow({ .axis = 0, .start = 1, .count = 1 })
    , hyperCat({ .axis = 0, .inputCount = m.maskTokens })
    , iouHead({ m.fpnDim, m.fpnDim, m.fpnDim, m.maskTokens })
    , objHead({ m.fpnDim, m.fpnDim, m.fpnDim, 1 })
    {
        const uint32_t D = m.fpnDim;
        blocks.reserve(m.trackerLayers);
        for (uint32_t i = 0; i < m.trackerLayers; ++i)
            blocks.emplace_back(D, m.heads, m.trackerHidden, i == 0);
        maskRows.reserve(m.maskTokens);
        hyper.reserve(m.maskTokens);
        for (uint32_t i = 0; i < m.maskTokens; ++i)
        {
            maskRows.emplace_back(vai::node::Slice::Config{ .axis = 0, .start = int64_t(2 + i), .count = 1 });
            hyper.emplace_back(std::vector<uint32_t>{ D, D, D, D / 8 });
        }

        // clang-format off
        input("inTokens") - tokens;
        input("inPe") - pe;
        input("inImage") - "in0"/dense;
        input("inDense") - "in1"/dense;
        tokens - blocks[0];
        dense -  "keys"/blocks[0];
        for (uint32_t i = 0; i < m.trackerLayers; ++i)
        {
            if (i > 0)
            {
                blocks[i - 1] -           blocks[i];
                blocks[i - 1]/"keysOut" - "keys"/blocks[i];
            }
            tokens - "qpe"/blocks[i];
            pe -     "kpe"/blocks[i];
        }
        auto& last = blocks.back();
        last -            "in0"/qPe;  tokens - "in1"/qPe;
        last/"keysOut" -  "in0"/kPe;  pe -     "in1"/kPe;
        qPe -            "Q"/finalAttn;
        kPe -            "K"/finalAttn;
        last/"keysOut" - "V"/finalAttn;
        last -           "residual"/finalAttn;
        finalAttn - finalNorm - output("outQueries");
        last/"keysOut" - output("outKeys");

        last/"keysOut" - upscale - output("outUpscaled");
        input("inS1") - "s1"/upscale;
        input("inS0") - "s0"/upscale;

        for (uint32_t i = 0; i < m.maskTokens; ++i)
            finalNorm - maskRows[i] - hyper[i] - ("in" + std::to_string(i))/hyperCat;
        hyperCat - output("outHyper");
        finalNorm - iouRow - iouHead - output("outIou");
        finalNorm - objRow - objHead - output("outObj");
        // clang-format on
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// ConstNet - a host constant put on the GPU once, in a buffer of its own
// Input : in [any]   Output: out (the same values)
//
// A precaution for the click head's constants (the image-wide encoding, the no-mask dense
// prompt): a host tensor fed to a net lives in that net's buffer pool and is left out of
// some of its recordings (the no-mask prompt during a refinement). A ConstNet runs once
// and never again, so its output stays as written.
/////////////////////////////////////////////////////////////////////////////////////////
struct ConstNet : public vai::NeuralNet
{
    vai::node::Identity id;

    ConstNet(const vai::NeuralNetConfig& netCfg)
    : NeuralNet(netCfg)
    {
        // clang-format off
        input("in") - id - output("out");
        // clang-format on
    }

    vai::Tensor operator()(const vai::Tensor& host)
    {
        vai::Tensor out;
        NeuralNet::operator()({ { "in", host } }, { { "out", &out } });
        sync();
        return out;
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// MaskEmbedNet - a previous mask's 288 x 288 logits as the dense prompt (refinement)
// Input : inMask [4G, 4G]   Output: outDense [G*G, D]
/////////////////////////////////////////////////////////////////////////////////////////
struct MaskEmbedNet : public vai::NeuralNet
{
    group::MaskEmbed embed;

    MaskEmbedNet(const vai::NeuralNetConfig& netCfg, const ModelConfig& m)
    : NeuralNet(netCfg)
    , embed(m.grid(), m.maskInChannels, m.fpnDim)
    {
        // clang-format off
        input("inMask") - embed - output("outDense");
        // clang-format on
    }
};

}   // namespace model::experimental::sam3

#endif   // EXPERIMENTAL_SAM3_NET_H
