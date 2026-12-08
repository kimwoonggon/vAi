#ifndef VAI_NODES_LSTM_H
#define VAI_NODES_LSTM_H

#include "common.h"

namespace vai::node {


/*=============================================================================
  Lstm - one unidirectional LSTM layer over a sequence, torch.nn.LSTM's math
  Input : in0       [T, inputSize]        x_1 .. x_T
          state     [2, hiddenSize] fp32  h_0, then c_0
  Params: weight_ih [4 * hiddenSize, inputSize]    rows: gates i, f, g, o
          weight_hh [4 * hiddenSize, hiddenSize]   (PyTorch's order, not ONNX's i, o, f, c)
          bias_ih, bias_hh [4 * hiddenSize]
  Output: out0      [T, hiddenSize]       h_1 .. h_T
          stateN    [2, hiddenSize] fp32  h_T, then c_T

  i, f, g, o = split(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh)
  c_t = sigmoid(f) c_{t-1} + sigmoid(i) tanh(g),  h_t = sigmoid(o) tanh(c_t)

  One workgroup runs the steps in order (they depend on one another), keeping x,
  h, c and the gates in shared memory, every sum and the state in fp32. Built
  for small recurrent heads (Silero VAD's 128-wide decoder); inputSize <= 512 and
  hiddenSize <= 256. stateN may be fed back as the next call's state, even as the
  same tensor: the kernel reads state whole before it writes stateN.
=============================================================================*/
class Lstm : public vai::Node
{
    eva::ComputePipeline pipe;
    eva::DescriptorSet descSet;

public:
    static constexpr uint32_t kMaxInput = 512;
    static constexpr uint32_t kMaxHidden = 256;

    struct PipeParams
    {
        vai::Dtype iDtype = vai::Dtype::None;
        vai::Dtype wDtype = vai::Dtype::None;
        vai::Dtype oDtype = vai::Dtype::None;

        bool operator==(const PipeParams&) const = default;
    };

    struct Config
    {
        uint32_t inputSize;
        uint32_t hiddenSize;
    } config_;

    Lstm(Config config);
    void prepare() override;
    void run(eva::CommandBuffer cmdBuff) override;

private:
    PipeParams pipeParams;
    uint32_t steps_ = 0;
};


inline Lstm::Lstm(Config config)
: config_(config)
{
    VAI_ASSERT(config_.inputSize > 0 && config_.inputSize <= kMaxInput);
    VAI_ASSERT(config_.hiddenSize > 0 && config_.hiddenSize <= kMaxHidden);
    addSlot("out0", NodeSlot::output);
    addSlot("stateN", NodeSlot::output);
    addSlot("in0", NodeSlot::input);
    addSlot("state", NodeSlot::input);
    addSlot("weight_ih", NodeSlot::persistent);
    addSlot("weight_hh", NodeSlot::persistent);
    addSlot("bias_ih", NodeSlot::persistent);
    addSlot("bias_hh", NodeSlot::persistent);
}

inline void Lstm::prepare()
{
    const Dtype oDtype = (oDtype_ == Dtype::None) ? oDefaultDtype() : oDtype_;
    const uint32_t I = config_.inputSize, H = config_.hiddenSize;
    const Tensor& inTen = (*this)["in0"];
    const Tensor& stateTen = (*this)["state"];
    VAI_ASSERT(inTen.validShape() && inTen.shape().back() == I);
    VAI_ASSERT(stateTen.validShape() && stateTen.numElements() == 2u * H);
    VAI_ASSERT(stateTen.dtype() == Dtype::Fp32);

    const Dtype wDtype = (*this)["weight_ih"].dtype();
    VAI_ASSERT((*this)["weight_ih"].numElements() == size_t(4) * H * I);
    VAI_ASSERT((*this)["weight_hh"].numElements() == size_t(4) * H * H);
    for (const char* name : { "weight_hh", "bias_ih", "bias_hh" })
        VAI_ASSERT((*this)[name].dtype() == wDtype);
    VAI_ASSERT((*this)["bias_ih"].numElements() == 4u * H);
    VAI_ASSERT((*this)["bias_hh"].numElements() == 4u * H);

    steps_ = uint32_t(inTen.numElements() / I);

    const PipeParams p = { .iDtype = inTen.dtype(), .wDtype = wDtype, .oDtype = oDtype };
    if (!pipe || p != pipeParams)
    {
        pipeParams = p;
        pipe = pipelinePool().request(
            "lstm",
            {
                eva::constant_id<SPEC_ID_TYPE_O>(oDtype),
                eva::constant_id<SPEC_ID_TYPE_I>(p.iDtype),
                eva::constant_id<SPEC_ID_TYPE_W>(wDtype),
            });
        if (!descSet)
            descSet = gVaiDestSetPool(pipe.descSetLayout(0));
    }

    (*this)["out0"] = Tensor({ steps_, H }, oDtype);
    (*this)["stateN"] = Tensor({ 2u, H }, Dtype::Fp32);
}

inline void Lstm::run(eva::CommandBuffer cmdBuff)
{
    auto outBuf = (*this)["out0"].buffer();
    auto stateNBuf = (*this)["stateN"].buffer();
    descSet.write(
        { outBuf,
          stateNBuf,
          (*this)["in0"].buffer(),
          (*this)["state"].buffer(),
          (*this)["weight_ih"].buffer(),
          (*this)["weight_hh"].buffer(),
          (*this)["bias_ih"].buffer(),
          (*this)["bias_hh"].buffer() });

    struct
    {
        uint32_t T, In, H;
    } constants = { steps_, config_.inputSize, config_.hiddenSize };

    cmdBuff.bindPipeline(pipe)
        .bindDescSets({ descSet })
        .setPushConstants(0, sizeof(constants), &constants)
        .dispatch(1u)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / outBuf / eva::SYNC_SCOPE::COMPUTE_READ)
        .barrier(eva::SYNC_SCOPE::COMPUTE_WRITE / stateNBuf / eva::SYNC_SCOPE::COMPUTE_READ);
}

}   // namespace vai::node

#endif   // VAI_NODES_LSTM_H
