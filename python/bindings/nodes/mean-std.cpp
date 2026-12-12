#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/mean-std.h"

namespace pyvai {

static void bindMeanStd(nb::module_& m)
{
    bindNode<vai::node::MeanStd>(
        m,
        "MeanStdNode",
        "Statistics pooling: in0 [..., T, C] (T >= 2) -> out0 [..., 2C] = each channel's mean over T, "
        "then its unbiased standard deviation (torch's x.std(), divisor T - 1). Two passes, fp32.");
}
PYVAI_NODE_BINDING(bindMeanStd);

}   // namespace pyvai
