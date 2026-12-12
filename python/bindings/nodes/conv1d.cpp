#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/conv1d.h"
#include <cstdint>

namespace pyvai {

static void bindConv1d(nb::module_& m)
{
    using N = vai::node::Conv1d;
    using C = N::Config;
    // Bound before Conv1dNode, whose signature refers to it.
    nb::enum_<N::PadMode>(m, "Conv1dPadMode", "How Conv1dNode pads: ZEROS, or REFLECT (torch's F.pad mode='reflect').")
        .value("ZEROS", N::PadMode::Zeros)
        .value("REFLECT", N::PadMode::Reflect);

    bindNode<N>(
        m,
        "Conv1dNode",
        "torch.nn.Conv1d (groups 1) over in0 [..., in_channels, T]: out0 [..., out_channels, To] = "
        "activation(conv(pad(in0)) + bias), To = (T + pad_left + pad_right - span) // stride + 1, "
        "span = dilation * (kernel_size - 1) + 1. "
        "`weight` is [out_channels, in_channels, kernel_size]; `bias` [out_channels] applies when set. "
        "pad_mode REFLECT needs both pads < T. The sum runs in fp32, one thread per output.",
        required("in_channels", &C::inChannels).check(atLeast(1u), "must be >= 1"),
        required("out_channels", &C::outChannels).check(atLeast(1u), "must be >= 1"),
        required("kernel_size", &C::kernelSize).check(atLeast(1u), "must be >= 1"),
        field("stride", &C::stride).check(atLeast(1u), "must be >= 1"),
        field("dilation", &C::dilation).check(atLeast(1u), "must be >= 1"),
        field("pad_left", &C::padLeft),
        field("pad_right", &C::padRight),
        field("pad_mode", &C::padMode),
        field("act_type", &C::actType));
}
PYVAI_NODE_BINDING(bindConv1d);

}   // namespace pyvai
