#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/prelu.h"

namespace pyvai {

static void bindPReLU(nb::module_& m)
{
    using C = vai::node::PReLU::Config;
    bindNode<vai::node::PReLU>(
        m,
        "PReLUNode",
        "out0 = in0 > 0 ? in0 : weight * in0. `weight` is [1], one slope for all, "
        "or [C], one per channel of axis `axis` (negative counts from the end: "
        "-3 is the C of [..., C, H, W], -1 the D of [T, D]).",
        field("axis", &C::axis));
}
PYVAI_NODE_BINDING(bindPReLU);

}   // namespace pyvai
