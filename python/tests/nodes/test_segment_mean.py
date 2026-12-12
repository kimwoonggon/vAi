import pytest
import torch.nn.functional as F
from node_check import FP32, check_node

from pyvai import nodes


def _segment_ref(x, segment):
    """CAM++'s seg_pooling over T of a [..., T, C] tensor: avg_pool1d (ceil_mode) expanded back."""
    t = x.shape[-2]
    if segment == 0:
        segment = t
    y = x.movedim(-2, -1).reshape(-1, x.shape[-1], t)
    seg = F.avg_pool1d(y, kernel_size=segment, stride=segment, ceil_mode=True)
    seg = seg.unsqueeze(-1).expand(*seg.shape, segment).reshape(*seg.shape[:-1], -1)[..., :t]
    return seg.reshape(*x.shape[:-2], x.shape[-1], t).movedim(-1, -2)


# A last run shorter than the others (T 23, runs of 10: 10, 10, 3); runs that divide T;
# segment 0 (one run); CAM++'s own use (runs of 100 plus the whole mean, T 230).
@pytest.mark.parametrize(
    "segment, plus_whole, shape",
    [
        pytest.param(10, False, (23, 6), id="tail_run"),
        pytest.param(4, False, (2, 12, 5), id="even_runs"),
        pytest.param(0, False, (17, 3), id="whole"),
        pytest.param(100, True, (230, 64), id="cam_context"),
        pytest.param(7, True, (3, 1, 9), id="batch_t1"),
    ],
)
def test_segment_mean(segment, plus_whole, shape):
    def ref(in0):
        out = _segment_ref(in0, segment)
        if plus_whole:
            out = out + in0.mean(dim=-2, keepdim=True)
        return out

    check_node(
        lambda: nodes.SegmentMeanNode(segment=segment, plus_whole=plus_whole),
        {"in0": shape},
        ref,
        tol=FP32,
        alt_inputs={"in0": (*shape[:-2], shape[-2] + 11, shape[-1])},
    )
