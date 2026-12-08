import torch
from node_check import FP32, check_node

from pyvai import nodes


def test_complex_magnitude():
    def ref(in0):
        f = in0.shape[-2] // 2
        return torch.sqrt(in0[..., :f, :] ** 2 + in0[..., f:, :] ** 2)

    check_node(
        nodes.ComplexMagnitudeNode,
        {"in0": (3, 2 * 7, 5)},
        ref,
        tol=FP32,
        alt_inputs={"in0": (2 * 129, 4)},
    )
