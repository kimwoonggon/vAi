#ifndef VAI_NODES_BILINEAR_UPSAMPLE_H
#define VAI_NODES_BILINEAR_UPSAMPLE_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  BilinearUpsample - bilinear resize of CHW maps by an integer scale factor
  Input:  in0  [..., C, H, W]
  Output: out0 [..., C, H*scale, W*scale]

  torch's F.interpolate(mode="bilinear", scale_factor=scale):
  - alignCorners false (torch's default): output pixel o samples the input at
    (o + 0.5) / scale - 0.5, clamped at 0; the far edge repeats the last pixel.
  - alignCorners true: o samples o * (H - 1) / (Ho - 1), so the corner pixels
    of input and output coincide.
=============================================================================*/
class BilinearUpsample : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t scale = 2;   // >= 2
        bool alignCorners = false;
    } config_;

    BilinearUpsample();
    BilinearUpsample(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
};


inline BilinearUpsample::BilinearUpsample()
: BilinearUpsample(Config())
{
}

inline BilinearUpsample::BilinearUpsample(Config config)
: config_(config)
{
    VAI_ASSERT(config_.scale > 1u);

    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
}

inline void BilinearUpsample::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.shape().size() >= 3);

    const PipeParams p = { .iDtype = inTen.dtype() };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("bilinear-upsample", {
            eva::constant_id<0>(config_.alignCorners ? 1u : 0u),   // alignCorners
            eva::constant_id<SPEC_ID_TYPE_O>(oDtype),              // typeO
            eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype)             // typeI
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    auto shape = inTen.shape();
    shape[shape.size() - 2] *= config_.scale;
    shape.back() *= config_.scale;
    (*this)["out0"] = Tensor(shape, oDtype);
}

inline void BilinearUpsample::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();

    descSet.write({ outBuf, inBuf });

    const auto& s = (*this)["in0"].shape();
    const uint32_t C = outerSize(s, 2);
    const uint32_t Hi = s[s.size() - 2];
    const uint32_t Wi = s.back();
    const uint32_t Ho = Hi * config_.scale;
    const uint32_t Wo = Wi * config_.scale;

    VAI_ASSERT(C <= device().maxComputeWorkGroupCount()[2]);

    // Input step per output pixel along each axis.
    const float stepH = config_.alignCorners ? float(Hi - 1u) / float(Ho - 1u) : 1.0f / float(config_.scale);
    const float stepW = config_.alignCorners ? float(Wi - 1u) / float(Wo - 1u) : 1.0f / float(config_.scale);

    struct
    {
        uint32_t C, Hi, Wi, Ho, Wo;
        float stepH, stepW;
    } constants = { C, Hi, Wi, Ho, Wo, stepH, stepW };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(Wo, Ho, C)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_BILINEAR_UPSAMPLE_H
