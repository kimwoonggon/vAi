#ifndef VAI_NODES_PAD2D_H
#define VAI_NODES_PAD2D_H

#include "common.h"

namespace vai {

// What Pad2d puts in the new border; values match pad2d.comp's MODE_*.
enum class PadMode : uint32_t {
    Constant,    // config_.value
    Reflect,     // mirrored without repeating the edge (torch's "reflect")
    Replicate,   // the edge pixel repeated
};

}   // namespace vai

namespace vai::node {


/*=============================================================================
  Pad2d - pads or crops the two last axes of [..., C, H, W]
  Input:  in0  [..., C, H, W]
  Output: out0 [..., C, H + top + bottom, W + left + right]

  Each side is signed: a positive count adds that many pixels by `mode`
  (torch's F.pad(x, (left, right, top, bottom), mode)), a negative one removes
  them. Reflect needs every positive count below its axis' size.

  A convolution with no padding is a same-padded Convolution followed by a
  crop of k / 2 on each side (the cropped-away pixels are the only ones that
  saw the zeros), and torch's ReflectionPad2d(p) + Conv2d(k, padding=0) is
  Pad2d(p, Reflect) - Convolution(k) - Pad2d(-(k / 2)).
=============================================================================*/
class Pad2d : public vai::Node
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
        int32_t left = 0;
        int32_t right = 0;
        int32_t top = 0;
        int32_t bottom = 0;
        vai::PadMode mode = vai::PadMode::Constant;
        float value = 0.0f;   // the border under PadMode::Constant
    } config_;

    Pad2d(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
};


inline Pad2d::Pad2d(Config config)
: config_(config)
{
    addSlot("out0", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
}

inline void Pad2d::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const Tensor& inTen = (*this)["in0"];
    VAI_ASSERT(inTen.shape().size() >= 2);

    auto shape = inTen.shape();
    const int32_t Hi = int32_t(shape[shape.size() - 2]);
    const int32_t Wi = int32_t(shape.back());
    const int32_t Ho = Hi + config_.top + config_.bottom;
    const int32_t Wo = Wi + config_.left + config_.right;
    VAI_ASSERT(Ho > 0 && Wo > 0);
    if (config_.mode == vai::PadMode::Reflect)
    {
        VAI_ASSERT(config_.top < Hi && config_.bottom < Hi);
        VAI_ASSERT(config_.left < Wi && config_.right < Wi);
    }

    const PipeParams p = { .iDtype = inTen.dtype() };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        // clang-format off
        pipe = pipelinePool().request("pad2d", {
            eva::constant_id<0>(uint32_t(config_.mode)),   // mode
            eva::constant_id<SPEC_ID_TYPE_O>(oDtype),      // typeO
            eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype)     // typeI
        });
        // clang-format on
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    shape[shape.size() - 2] = uint32_t(Ho);
    shape.back() = uint32_t(Wo);
    (*this)["out0"] = Tensor(shape, oDtype);
}

inline void Pad2d::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto inBuf = (*this)["in0"].buffer();

    descSet.write({ outBuf, inBuf });

    const auto& s = (*this)["in0"].shape();
    const uint32_t C = outerSize(s, 2);
    const uint32_t Hi = s[s.size() - 2];
    const uint32_t Wi = s.back();
    const auto& so = (*this)["out0"].shape();
    const uint32_t Ho = so[so.size() - 2];
    const uint32_t Wo = so.back();

    VAI_ASSERT(C <= device().maxComputeWorkGroupCount()[2]);

    struct
    {
        uint32_t C, Hi, Wi, Ho, Wo;
        int32_t top, left;
        float value;
    } constants = { C, Hi, Wi, Ho, Wo, config_.top, config_.left, config_.value };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch2(Wo, Ho, C)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_PAD2D_H
