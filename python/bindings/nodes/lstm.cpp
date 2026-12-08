#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/lstm.h"
#include <cstdint>

namespace pyvai {

static void bindLstm(nb::module_& m)
{
    using N = vai::node::Lstm;
    using C = N::Config;
    bindNode<N>(
        m,
        "LstmNode",
        "One torch.nn.LSTM layer over in0 [T, input_size], from `state` [2, hidden_size] fp32 "
        "(h_0, then c_0). out0 [T, hidden_size] is every h_t; `stateN` [2, hidden_size] fp32 is "
        "h_T, c_T. Parameters weight_ih [4H, input_size], weight_hh [4H, H], bias_ih, bias_hh [4H], "
        "gate rows i, f, g, o as PyTorch stores them. One workgroup runs the steps in order.",
        required("input_size", &C::inputSize)
            .check([](uint32_t v) { return v >= 1 && v <= N::kMaxInput; }, "must be in [1, 512]"),
        required("hidden_size", &C::hiddenSize)
            .check([](uint32_t v) { return v >= 1 && v <= N::kMaxHidden; }, "must be in [1, 256]"));
}
PYVAI_NODE_BINDING(bindLstm);

}   // namespace pyvai
