#ifndef VAI_NODES_COMPLEX_MAGNITUDE_H
#define VAI_NODES_COMPLEX_MAGNITUDE_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  ComplexMagnitude - |re + i im| where the two halves of an axis are re and im
  Input : in0  [..., 2F, T]   rows 0 .. F-1 the real parts, rows F .. 2F-1 the
                              imaginary parts (an STFT done as a Conv1d with
                              stacked cos / sin kernels, e.g. Silero VAD's)
  Output: out0 [..., F, T]    sqrt(re^2 + im^2), computed in fp32
=============================================================================*/
class ComplexMagnitude : public vai::Node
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

    ComplexMagnitude();
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
    uint32_t batch_ = 0, bins_ = 0, length_ = 0;
};


inline ComplexMagnitude::ComplexMagnitude()
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
}

inline void ComplexMagnitude::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.validShape() && inTen.shape().size() >= 2);
    const auto& shape = inTen.shape();
    VAI_ASSERT(shape[shape.size() - 2] % 2 == 0);
    bins_ = shape[shape.size() - 2] / 2;
    length_ = shape.back();
    batch_ = outerSize(shape, 2);

    const PipeParams p = { .iDtype = inTen.dtype(), .oDtype = oDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        pipe = pipelinePool().request(
            "complex-magnitude",
            {
                eva::constant_id<SPEC_ID_TYPE_O>(oDtype),
                eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype),
            });
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    std::vector<uint32_t> outShape = shape;
    outShape[outShape.size() - 2] = bins_;
    (*this)["out0"] = Tensor(outShape, oDtype);
}

inline void ComplexMagnitude::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    descSet.write({ outBuf, inBuf });

    struct
    {
        uint32_t B, F, T;
    } constants = { batch_, bins_, length_ };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(batch_ * bins_ * length_)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_COMPLEX_MAGNITUDE_H
