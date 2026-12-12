import pytest
import torch.nn.functional as F
from node_check import FP32, check_fp16, check_node, normal

from pyvai import nodes


# torch.nn.PReLU's channel axis is 1: [C, H, W] runs as [1, C, H, W], [T, D] as is.
@pytest.mark.parametrize(
    "shape, axis, slopes",
    [
        pytest.param((6, 5, 8), -3, 1, id="chw_scalar"),
        pytest.param((6, 5, 8), -3, 6, id="chw_channel"),
        pytest.param((6, 5, 7), -3, 6, id="chw_channel_odd"),
        pytest.param((2, 6, 3, 5), -3, 6, id="nchw_channel"),
        pytest.param((7, 32), -1, 32, id="td_channel"),
        pytest.param((7, 30), -1, 1, id="td_scalar_odd"),
    ],
)
def test_prelu(shape, axis, slopes):
    def ref(in0, weight):
        x = in0[None] if axis == -3 and in0.dim() == 3 else in0
        if axis == -1:
            x = x.reshape(-1, shape[-1])
        return F.prelu(x, weight).reshape(in0.shape)

    check_node(
        lambda: nodes.PReLUNode(axis=axis),
        {"in0": normal(shape, 2.0)},
        ref,
        params={"weight": normal((slopes,), 0.5)},
        tol=FP32,
    )


def test_prelu_fp16():
    check_fp16(
        lambda: nodes.PReLUNode(axis=-3),
        (6, 5, 8),
        lambda in0, weight: F.prelu(in0[None], weight)[0],
        params={"weight": normal((6,), 0.5)},
    )
