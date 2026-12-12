#include "python/bindings/nodes/bind-node.h"
#include "vai/nodes/bilinear-upsample.h"

namespace pyvai {

static void bindBilinearUpsample(nb::module_& m)
{
    using C = vai::node::BilinearUpsample::Config;
    bindNode<vai::node::BilinearUpsample>(
        m,
        "BilinearUpsampleNode",
        "Bilinear resize of [..., C, H, W] to [..., C, H*scale, W*scale] "
        "(scale >= 2), as F.interpolate(mode='bilinear', "
        "scale_factor=scale, align_corners=align_corners).",
        field("scale", &C::scale).check(atLeast(2u), "must be >= 2"),
        field("align_corners", &C::alignCorners));
}
PYVAI_NODE_BINDING(bindBilinearUpsample);

}   // namespace pyvai
