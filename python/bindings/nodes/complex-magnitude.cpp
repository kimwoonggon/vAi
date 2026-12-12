#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/complex-magnitude.h"

namespace pyvai {

static void bindComplexMagnitude(nb::module_& m)
{
    bindNode<vai::node::ComplexMagnitude>(
        m,
        "ComplexMagnitudeNode",
        "in0 [..., 2F, T] holds F rows of real parts, then F rows of imaginary parts (an STFT "
        "done as a Conv1d with stacked cos / sin kernels); out0 [..., F, T] = sqrt(re^2 + im^2).");
}
PYVAI_NODE_BINDING(bindComplexMagnitude);

}   // namespace pyvai
