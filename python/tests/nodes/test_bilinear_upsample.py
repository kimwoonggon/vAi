import pytest
import torch.nn.functional as F
from node_check import FP32, check_fp16, check_node

from pyvai import nodes


@pytest.mark.parametrize("scale", [2, 3])
@pytest.mark.parametrize("align_corners", [False, True])
def test_bilinear_upsample(scale, align_corners):
    check_node(
        lambda: nodes.BilinearUpsampleNode(scale=scale, align_corners=align_corners),
        {"in0": (3, 5, 7)},
        lambda in0: F.interpolate(
            in0.reshape(-1, *in0.shape[-3:]),
            scale_factor=scale,
            mode="bilinear",
            align_corners=align_corners,
        ).reshape(*in0.shape[:-2], in0.shape[-2] * scale, in0.shape[-1] * scale),
        tol=FP32,
        alt_inputs={"in0": (2, 4, 6, 9)},
    )


def test_bilinear_upsample_fp16():
    check_fp16(
        lambda: nodes.BilinearUpsampleNode(scale=2),
        (3, 5, 7),
        lambda in0: F.interpolate(in0[None], scale_factor=2, mode="bilinear")[0],
    )
