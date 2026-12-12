#ifndef VAI_NODES_MEAN_STD_H
#define VAI_NODES_MEAN_STD_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  MeanStd - statistics pooling over rows: each channel's mean and standard deviation
  Input : in0  [..., T, C]     T >= 2
  Output: out0 [..., 2C]       [mean(in0[:, c]) for c] then [std(in0[:, c]) for c]

  The standard deviation is the unbiased one (torch's x.std(), divisor T - 1), as
  x-vector style speaker embedders pool frames (CAM++, ECAPA's plain stats pooling).
  Two passes over each column, fp32: the mean, then the squared deviations from it.
  One thread per (batch, channel).
=============================================================================*/
class MeanStd : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype oDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    MeanStd();
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
    uint32_t batch_ = 0, rows_ = 0, channels_ = 0;
};


inline MeanStd::MeanStd()
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
}

inline void MeanStd::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape() && inTen.shape().size() >= 2);
    const auto& shape = inTen.shape();
    rows_ = shape[shape.size() - 2];
    channels_ = shape.back();
    batch_ = outerSize(shape, 2);
    VAI_ASSERT(rows_ >= 2 && channels_ > 0);

    const PipeParams p = { .iDtype = inTen.dtype(), .oDtype = oDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        pipe = pipelinePool().request(
            "mean-std",
            {
                eva::constant_id<SPEC_ID_TYPE_O>(oDtype),
                eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype),
            });
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }
    std::vector<uint32_t> outShape(shape.begin(), shape.end() - 1);
    outShape.back() = 2 * channels_;
    (*this)["out0"] = Tensor(outShape, oDtype);
}

inline void MeanStd::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    descSet.write({ outBuf, inBuf });

    struct
    {
        uint32_t B, T, C;
    } constants = { batch_, rows_, channels_ };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(batch_ * channels_)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_MEAN_STD_H
