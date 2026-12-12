import numpy as np
import pytest
import torch
from node_check import TRANS, check_node, normal

import pyvai
from pyvai import nodes


def _lstm(in0, state, weight_ih, weight_hh, bias_ih, bias_hh):
    """torch.nn.LSTM, one layer, from (h_0, c_0) = state; every h_t and (h_T, c_T)."""
    hidden = weight_hh.shape[1]
    lstm = torch.nn.LSTM(in0.shape[-1], hidden).double()
    with torch.no_grad():
        lstm.weight_ih_l0.copy_(weight_ih)
        lstm.weight_hh_l0.copy_(weight_hh)
        lstm.bias_ih_l0.copy_(bias_ih)
        lstm.bias_hh_l0.copy_(bias_hh)
        out, (h, c) = lstm(in0[:, None], (state[0][None, None], state[1][None, None]))
    return out[:, 0], torch.stack([h[0, 0], c[0, 0]])


def _params(i, h):
    s = 1.0 / np.sqrt(h)
    return {
        "weight_ih": normal((4 * h, i), s),
        "weight_hh": normal((4 * h, h), s),
        "bias_ih": normal((4 * h,), s),
        "bias_hh": normal((4 * h,), s),
    }


# Silero VAD's 128 x 128; 4 * 150 gate rows > the 256-thread workgroup, so a lane owns
# several.
@pytest.mark.parametrize("i, h, t", [(16, 8, 5), (128, 128, 7), (40, 150, 3)])
def test_lstm(i, h, t):
    check_node(
        lambda: nodes.LstmNode(input_size=i, hidden_size=h),
        {"in0": (t, i), "state": normal((2, h), 0.5)},
        lambda **a: _lstm(**a)[0],
        params=_params(i, h),
        tol=TRANS,
        alt_inputs={"in0": (t + 4, i), "state": normal((2, h), 0.5)},
    )


def test_lstm_state_out_and_feedback():
    """stateN is (h_T, c_T); fed back as the next call's state (the same tensor), two calls
    of T steps equal one call of 2T."""
    i, h, t = 12, 10, 4
    rng = np.random.default_rng(1)
    params = {k: gen(rng).astype(np.float32) for k, gen in _params(i, h).items()}
    x = rng.standard_normal((2 * t, i)).astype(np.float32)
    s0 = (0.5 * rng.standard_normal((2, h))).astype(np.float32)

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
            self.node = nodes.LstmNode(input_size=i, hidden_size=h)
            self.input("in0") - self.node - self.output("out0")
            self.input("state") - "state" / self.node
            self.node / "stateN" - self.output("stateN")

    net = Net()
    for k, v in params.items():
        net.node[k] = pyvai.Tensor.from_numpy(v)
    t64 = {k: torch.from_numpy(v.astype(np.float64)) for k, v in params.items()}
    want_out, want_state = _lstm(
        torch.from_numpy(x.astype(np.float64)), torch.from_numpy(s0.astype(np.float64)), **t64
    )

    first = net(in0=pyvai.Tensor.from_numpy(x[:t]), state=pyvai.Tensor.from_numpy(s0))
    head = first["out0"].to_numpy()  # the next call writes the same buffer
    second = net(in0=pyvai.Tensor.from_numpy(x[t:]), state=first["stateN"])
    out = np.concatenate([head, second["out0"].to_numpy()])
    np.testing.assert_allclose(out, want_out.numpy(), rtol=TRANS[0], atol=TRANS[1])
    np.testing.assert_allclose(
        second["stateN"].to_numpy(), want_state.numpy(), rtol=TRANS[0], atol=TRANS[1]
    )
