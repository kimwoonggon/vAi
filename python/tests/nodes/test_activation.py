import numpy as np
import pytest
from node_check import ACTIVATIONS, TRANS, check_fp16, check_node, normal

import pyvai
from pyvai import nodes


@pytest.mark.parametrize("activation", ["RELU", "GELU", "GELU_TANH", "SILU", "SIGMOID", "TANH"])
def test_activation(activation):
    check_node(
        lambda: nodes.ActivationNode(act_type=getattr(pyvai.ActType, activation)),
        {"in0": normal((5, 33), 3.0)},
        lambda in0: ACTIVATIONS[activation](in0),
        tol=TRANS,
    )


def test_gelu_tanh_large_inputs_stay_finite():
    # tanh's argument grows as x^3: a driver that evaluates tanh through e^2u gives NaN past
    # |u| ~ 44 unless the shader clamps it. GELU-tanh is x (or 0) out there, never NaN.
    big = np.array([20.0, -20.0, 100.0, -100.0, 1e4, -1e4, 7.5, -7.5], dtype=np.float32)
    check_node(
        lambda: nodes.ActivationNode(act_type=pyvai.ActType.GELU_TANH),
        {"in0": lambda rng: np.concatenate([np.tile(big, (3, 1)), rng.standard_normal((3, 8)) * 3.0])},
        lambda in0: ACTIVATIONS["GELU_TANH"](in0),
        tol=TRANS,
    )


def test_tanh_large_inputs_stay_finite():
    # The same driver hazard as GELU-tanh: tanh through e^2x is NaN past |x| ~ 44 unless clamped.
    big = np.array([20.0, -20.0, 100.0, -100.0, 1e4, -1e4, 9.5, -9.5], dtype=np.float32)
    check_node(
        lambda: nodes.ActivationNode(act_type=pyvai.ActType.TANH),
        {
            "in0": lambda rng: np.concatenate(
                [np.tile(big, (3, 1)), rng.standard_normal((3, 8)) * 3.0]
            )
        },
        lambda in0: ACTIVATIONS["TANH"](in0),
        tol=TRANS,
    )


def test_tanh_fp16():
    check_fp16(
        lambda: nodes.ActivationNode(act_type=pyvai.ActType.TANH),
        normal((5, 33), 3.0),
        lambda in0: ACTIVATIONS["TANH"](in0),
    )
