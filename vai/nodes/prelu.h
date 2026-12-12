#ifndef VAI_NODES_PRELU_H
#define VAI_NODES_PRELU_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  PReLU - parametric ReLU, O = I > 0 ? I : weight * I
  Input:  in0    [...]
  Params: weight [1] (one slope for every element) or [C] (one per channel,
          the axis config_.axis of in0)
  Output: out0   in0's shape

  axis counts from the end when negative: -3 is the C of [..., C, H, W] (the
  default), -1 the D of [T, D]. torch.nn.PReLU's weight loads as it is; its
  channel axis is 1, so a [N, C, H, W] input is axis -3 and a [N, C] one -1.
=============================================================================*/
class PReLU : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    struct PipeParams
    {
        uint32_t inner = 1;      // elements after the channel axis
        uint32_t channels = 0;   // 0: one slope for all
        bool aligned = false;
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype wDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        int32_t axis = -3;   // the channel axis of a [C] weight; negative counts from the end
    } config_;

    PReLU();
    PReLU(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
};


inline PReLU::PReLU()
: PReLU(Config())
{
}

inline PReLU::PReLU(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("weight", NodeSlot::persistent);
}

inline void PReLU::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    const Tensor& wTen = (*this)["weight"];
    VAI_ASSERT(inTen.validShape());
    VAI_ASSERT(wTen.validShape());

    const auto& s = inTen.shape();
    const uint32_t N = inTen.numElements();
    const uint32_t slopes = wTen.numElements();

    PipeParams p = { .iDtype = inTen.dtype(), .wDtype = wTen.dtype() };
    if (slopes != 1u)
    {
        const int32_t rank = int32_t(s.size());
        const int32_t axis = config_.axis < 0 ? config_.axis + rank : config_.axis;
        VAI_ASSERT(axis >= 0 && axis < rank);
        VAI_ASSERT(s[size_t(axis)] == slopes);
        p.channels = slopes;
        for (int32_t d = axis + 1; d < rank; ++d)
            p.inner *= s[size_t(d)];
    }
    // vec4 threads when one slope covers each vec4: a scalar weight, or a channel
    // whose run of elements is a multiple of 4.
    p.aligned =
        N % 4u == 0 && (p.channels == 0u || p.inner % 4u == 0) &&
        inTen.byteOffset() % (4u * bytesPerElement(inTen.dtype())) == 0;

    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("prelu", {
            eva::constant_id<0>(p.inner),                           // inner
            eva::constant_id<1>(p.channels),                        // channels
            eva::constant_id<SPEC_ID_TYPE_O>(oDtype),               // typeO
            eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype),             // typeI
            eva::constant_id<SPEC_ID_TYPE_W>(p.wDtype),             // typeW
            eva::constant_id<SPEC_ID_ALIGNED>(p.aligned ? 1u : 0u)  // aligned (vec4)
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    (*this)["out0"] = Tensor(s, oDtype);
}

inline void PReLU::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();
    auto wBuf = (*this)["weight"].buffer();

    descSet.write({ outBuf, inBuf, wBuf });

    // One thread per element (vec4 when aligned), workgroups folded over grid x/y.
    constexpr uint32_t wgSize = 256;   // = local_size_x of prelu
    const uint32_t N = (*this)["in0"].numElements();
    const uint32_t items = pipeParams.aligned ? N / 4u : N;
    const uint32_t groups = CEIL_DIV(items, wgSize);
    const uint32_t limX = device().maxComputeWorkGroupCount()[0];
    const uint32_t gy = std::max(1u, CEIL_DIV(groups, limX));
    const uint32_t gx = CEIL_DIV(groups, gy);

    struct
    {
        uint32_t items;
        uint32_t gridX;
    } constants = { items, gx };

    cmdBuff.bindPipeline(pipe)
        .setPushConstants(0, sizeof(constants), &constants)
        .bindDescSets({ descSet })
        .dispatch(gx, gy)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_PRELU_H
