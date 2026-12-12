import numpy as np
import pytest
import torch.nn.functional as F
from node_check import ACTIVATIONS, FP32, check_node, normal

import pyvai
from pyvai import nodes


# Zero padding on both sides (torch's padding=), and the right-only reflection Silero
# VAD's STFT uses (k 16 s 8 here, k 256 s 128 there); a leading batch axis. Dilation 2 with
# its "same" padding, as CAM++'s dense TDNN layers use it; and a strided k 5 (its first layer).
@pytest.mark.parametrize(
    "ci, co, k, stride, pads, mode, t, activation, bias, batch, dilation",
    [
        pytest.param(5, 7, 3, 1, (1, 1), "ZEROS", 9, "RELU", True, (), 1, id="k3s1_relu"),
        pytest.param(6, 4, 3, 2, (1, 1), "ZEROS", 10, "NONE", True, (3,), 1, id="k3s2_batch"),
        pytest.param(4, 3, 3, 2, (1, 1), "ZEROS", 2, "RELU", True, (2,), 1, id="k3s2_t2"),
        pytest.param(1, 10, 16, 8, (0, 4), "REFLECT", 40, "NONE", False, (2,), 1, id="stft_like"),
        pytest.param(3, 5, 5, 1, (2, 3), "REFLECT", 11, "SIGMOID", True, (), 1, id="reflect_both"),
        pytest.param(8, 2, 1, 1, (0, 0), "ZEROS", 6, "SIGMOID", True, (), 1, id="k1"),
        pytest.param(6, 5, 3, 1, (2, 2), "ZEROS", 13, "NONE", False, (2,), 2, id="k3d2_same"),
        pytest.param(4, 3, 3, 1, (3, 1), "REFLECT", 9, "RELU", True, (), 3, id="k3d3_reflect"),
        pytest.param(10, 6, 5, 2, (2, 2), "ZEROS", 15, "RELU", True, (), 1, id="k5s2_tdnn"),
    ],
)
def test_conv1d(ci, co, k, stride, pads, mode, t, activation, bias, batch, dilation):
    params = {"weight": normal((co, ci, k), 1.0 / np.sqrt(ci * k))}
    if bias:
        params["bias"] = (co,)

    def ref(in0, weight, bias=None):
        x = in0.reshape(-1, ci, in0.shape[-1])
        x = F.pad(x, pads, mode="reflect" if mode == "REFLECT" else "constant")
        out = ACTIVATIONS[activation](F.conv1d(x, weight, bias, stride=stride, dilation=dilation))
        return out.reshape(*batch, co, out.shape[-1])

    check_node(
        lambda: nodes.Conv1dNode(
            in_channels=ci,
            out_channels=co,
            kernel_size=k,
            stride=stride,
            dilation=dilation,
            pad_left=pads[0],
            pad_right=pads[1],
            pad_mode=getattr(pyvai.Conv1dPadMode, mode),
            act_type=getattr(pyvai.ActType, activation),
        ),
        {"in0": (*batch, ci, t)},
        ref,
        params=params,
        tol=FP32,
        alt_inputs={"in0": (*batch, ci, t + 3)},
    )
