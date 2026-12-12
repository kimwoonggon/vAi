#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/segment-mean.h"

namespace pyvai {

static void bindSegmentMean(nb::module_& m)
{
    using N = vai::node::SegmentMean;
    using C = N::Config;
    bindNode<N>(
        m,
        "SegmentMeanNode",
        "in0 [..., T, C] -> out0 [..., T, C]: each row replaced by the mean of its run of `segment` rows "
        "(runs from row 0, the last one what is left; segment 0: all T), plus the mean over all rows "
        "with plus_whole. torch: avg_pool1d(kernel = stride = segment, ceil_mode=True) over T expanded "
        "back (CAM++'s seg_pooling), + x.mean over T. Sums in fp32.",
        field("segment", &C::segment),
        field("plus_whole", &C::plusWhole));
}
PYVAI_NODE_BINDING(bindSegmentMean);

}   // namespace pyvai
