#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/pad2d.h"

namespace pyvai {

static void bindPad2d(nb::module_& m)
{
    nb::enum_<vai::PadMode>(m, "PadMode")
        .value("CONSTANT", vai::PadMode::Constant)
        .value("REFLECT", vai::PadMode::Reflect, "Mirrored without repeating the edge (torch's 'reflect').")
        .value("REPLICATE", vai::PadMode::Replicate);

    using C = vai::node::Pad2d::Config;
    bindNode<vai::node::Pad2d>(
        m,
        "Pad2dNode",
        "Pad or crop the last two axes of [..., C, H, W], as F.pad(x, (left, right, "
        "top, bottom), mode). A negative count crops. REFLECT needs each positive "
        "count below its axis' size.",
        field("left", &C::left),
        field("right", &C::right),
        field("top", &C::top),
        field("bottom", &C::bottom),
        field("mode", &C::mode),
        field("value", &C::value));
}
PYVAI_NODE_BINDING(bindPad2d);

}   // namespace pyvai
