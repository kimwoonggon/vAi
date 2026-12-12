#ifndef VAI_NODES_SEGMENT_MEAN_H
#define VAI_NODES_SEGMENT_MEAN_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  SegmentMean - each row replaced by the mean of its segment of rows
  Input : in0  [..., T, C]
  Output: out0 [..., T, C]
          out0[t, c] = mean(in0[s0 .. s1 - 1, c]) (+ mean(in0[0 .. T - 1, c]) with plusWhole)
          where [s0, s1) is t's segment: rows split into runs of `segment` from the
          first one, the last run as long as what is left (segment 0: one run, all T)

  The segment mean is torch's avg_pool1d(kernel = stride = segment, ceil_mode=True)
  over T, expanded back to T rows; with plusWhole, the mean over all rows is added
  (CAM++'s context-aware masking takes x.mean(-1) + seg_pooling(x)). Sums in fp32.
  One thread per (batch, channel) walks T: consecutive threads read consecutive
  addresses. For channels-last sequences of a few thousand rows.
=============================================================================*/
class SegmentMean : public vai::Node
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

    struct Config
    {
        uint32_t segment = 0;     // rows per segment; 0: the whole sequence
        bool plusWhole = false;   // add the mean over all rows
    } config_;

    SegmentMean();
    SegmentMean(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
    uint32_t batch_ = 0, rows_ = 0, channels_ = 0;
};


inline SegmentMean::SegmentMean()
: SegmentMean(Config{})
{
}

inline SegmentMean::SegmentMean(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
}

inline void SegmentMean::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape() && inTen.shape().size() >= 2);
    const auto& shape = inTen.shape();
    rows_ = shape[shape.size() - 2];
    channels_ = shape.back();
    batch_ = outerSize(shape, 2);
    VAI_ASSERT(rows_ > 0 && channels_ > 0);

    const PipeParams p = { .iDtype = inTen.dtype(), .oDtype = oDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        pipe = pipelinePool().request(
            "segment-mean",
            {
                eva::constant_id<SPEC_ID_TYPE_O>(oDtype),
                eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype),
            });
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }
    (*this)["out0"] = Tensor(shape, oDtype);
}

inline void SegmentMean::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    descSet.write({ outBuf, inBuf });

    struct
    {
        uint32_t B, T, C, segment, plusWhole;
    } constants = { batch_, rows_, channels_, config_.segment == 0 ? rows_ : config_.segment,
                    config_.plusWhole ? 1u : 0u };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(batch_ * channels_)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_SEGMENT_MEAN_H
