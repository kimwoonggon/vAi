import pytest
import torch
from node_check import FP32, check_node

from pyvai import nodes


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((50, 8), id="frames"),
        pytest.param((3, 2, 7), id="batch_t2"),
        pytest.param((300, 512), id="campplus"),
    ],
)
def test_mean_std(shape):
    def ref(in0):
        return torch.cat([in0.mean(dim=-2), in0.std(dim=-2, unbiased=True)], dim=-1)

    check_node(
        nodes.MeanStdNode,
        {"in0": shape},
        ref,
        tol=FP32,
        alt_inputs={"in0": (*shape[:-2], shape[-2] + 5, shape[-1])},
    )
