#ifndef VAI_NODES_CONV1D_H
#define VAI_NODES_CONV1D_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  Conv1d - a 1-D convolution over the last axis, torch.nn.Conv1d with groups 1
  Input : in0    [..., inChannels, T]
  Params: weight [outChannels, inChannels, kernelSize]
          bias   [outChannels], applied when the loader filled it
  Output: out0   [..., outChannels, To],  To = (T + padLeft + padRight - span) / stride + 1,
                                          span = dilation * (kernelSize - 1) + 1

  out0[b, co, t] = activation( sum_{ci, k} weight[co, ci, k] * pad(in0)[b, ci, t * stride + k * dilation]
                               + bias[co] )

  The padding is zeros (torch's padding=) or a reflection that excludes the edge
  sample (F.pad(mode="reflect"), which needs every pad < T); the two sides may differ.
  Every leading axis is a batch. One thread per output element, the sum in fp32:
  this is the node for short sequences and small channel counts (an audio
  front-end, a VAD), not a tuned GEMM.
=============================================================================*/
class Conv1d : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    enum class PadMode : uint32_t { Zeros = 0, Reflect = 1 };

    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype wDtype = vai::Dtype::None;
        vai::Dtype oDtype = vai::Dtype::None;
        bool hasBias = false;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t inChannels;
        uint32_t outChannels;
        uint32_t kernelSize;
        uint32_t stride = 1;
        uint32_t dilation = 1;   // taps dilation apart (torch's dilation=)
        uint32_t padLeft = 0;
        uint32_t padRight = 0;
        PadMode padMode = PadMode::Zeros;
        vai::ActType actType = vai::ActType::None;
    } config_;

    Conv1d(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

    bool hasBias() const { return (*this)["bias"].validShape(); }

private:
    PipeParams pipeParams;
    uint32_t batch_ = 0, inLength_ = 0, outLength_ = 0;
};


inline Conv1d::Conv1d(Config config)
: config_(config)
{
    VAI_ASSERT(config_.inChannels > 0 && config_.outChannels > 0);
    VAI_ASSERT(config_.kernelSize > 0 && config_.stride > 0 && config_.dilation > 0);
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("weight", NodeSlot::persistent);
    addSlot("bias", NodeSlot::persistent);
}

inline void Conv1d::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    const Tensor& wTen = (*this)["weight"];
    VAI_ASSERT(inTen.validShape() && inTen.shape().size() >= 2);
    VAI_ASSERT(wTen.validShape());
    VAI_ASSERT(wTen.numElements() == size_t(config_.outChannels) * config_.inChannels * config_.kernelSize);

    const auto& shape = inTen.shape();
    VAI_ASSERT(shape[shape.size() - 2] == config_.inChannels);
    inLength_ = shape.back();
    batch_ = outerSize(shape, 2);
    if (config_.padMode == PadMode::Reflect)
        VAI_ASSERT(config_.padLeft < inLength_ && config_.padRight < inLength_);
    const uint32_t padded = inLength_ + config_.padLeft + config_.padRight;
    const uint32_t span = config_.dilation * (config_.kernelSize - 1) + 1;
    VAI_ASSERT(padded >= span);
    outLength_ = (padded - span) / config_.stride + 1;

    const bool bias = hasBias();
    if (bias)
    {
        const Tensor& bTen = (*this)["bias"];
        VAI_ASSERT(bTen.numElements() == config_.outChannels);
        VAI_ASSERT(bTen.dtype() == wTen.dtype());
    }

    const PipeParams p = { .iDtype = inTen.dtype(), .wDtype = wTen.dtype(), .oDtype = oDtype, .hasBias = bias };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("conv1d", {
            eva::constant_id<SPEC_ID_TYPE_O>(oDtype),                            // typeO
            eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype),                          // typeI
            eva::constant_id<SPEC_ID_TYPE_W>(p.wDtype),                          // typeW (weight & bias)
            eva::constant_id<SPEC_ID_HAS_BIAS>(bias ? 1u : 0u),                  // hasBias
            eva::constant_id<SPEC_ID_ACT_TYPE>((uint32_t)config_.actType)        // actType
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    std::vector<uint32_t> outShape = shape;
    outShape[outShape.size() - 2] = config_.outChannels;
    outShape.back() = outLength_;
    (*this)["out0"] = Tensor(outShape, oDtype);
}

inline void Conv1d::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    auto wBuf = (*this)["weight"].buffer();
    auto bBuf = pipeParams.hasBias ? (*this)["bias"].buffer() : wBuf;

    descSet.write({ outBuf, inBuf, wBuf, bBuf });

    struct
    {
        uint32_t B, Ci, T, Co, To, K, stride, padL, padMode, dilation;
    } constants = {
        batch_,
        config_.inChannels,
        inLength_,
        config_.outChannels,
        outLength_,
        config_.kernelSize,
        config_.stride,
        config_.padLeft,
        (uint32_t)config_.padMode,
        config_.dilation
    };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(batch_ * config_.outChannels * outLength_)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_CONV1D_H
