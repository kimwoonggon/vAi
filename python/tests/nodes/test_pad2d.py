import pytest
import torch
import torch.nn.functional as F
from node_check import EXACT, FP16, check_fp16, check_node

import pyvai
from pyvai import nodes

TORCH_MODE = {"CONSTANT": "constant", "REFLECT": "reflect", "REPLICATE": "replicate"}


@pytest.mark.parametrize("mode", ["CONSTANT", "REFLECT", "REPLICATE"])
@pytest.mark.parametrize(
    "pads", [(3, 3, 3, 3), (1, 2, 0, 3), (2, 0, 1, 1)], ids=["sym3", "uneven", "one_side"]
)
def test_pad2d(mode, pads):
    left, right, top, bottom = pads
    check_node(
        lambda: nodes.Pad2dNode(
            left=left,
            right=right,
            top=top,
            bottom=bottom,
            mode=getattr(pyvai.PadMode, mode),
            value=0.5,
        ),
        {"in0": (3, 5, 7)},
        lambda in0: F.pad(
            in0.reshape(-1, *in0.shape[-3:]),
            pads,
            mode=TORCH_MODE[mode],
            **({"value": 0.5} if mode == "CONSTANT" else {}),
        ).reshape(*in0.shape[:-2], in0.shape[-2] + top + bottom, in0.shape[-1] + left + right),
        tol=EXACT,
        alt_inputs={"in0": (2, 2, 6, 4)},
    )


def test_pad2d_crop():
    check_node(
        lambda: nodes.Pad2dNode(left=-1, right=-2, top=-3, bottom=0),
        {"in0": (3, 6, 7)},
        lambda in0: in0[:, 3:, 1:-2],
        tol=EXACT,
    )


def test_reflection_pad_conv_valid():
    # torch's ReflectionPad2d(3) + Conv2d(k=7, padding=0), SimSwap's first and last layer:
    # Pad2d(3, reflect) - Convolution(7, same) - Pad2d(-3).
    ci, co, k, hw = 4, 6, 7, 12

    class Net(pyvai.NeuralNet):
        def __init__(self):
            super().__init__(w_default_dtype=pyvai.Dtype.F32, o_default_dtype=pyvai.Dtype.F32)
            self.pad = nodes.Pad2dNode(left=3, right=3, top=3, bottom=3, mode=pyvai.PadMode.REFLECT)
            self.conv = nodes.ConvolutionNode(
                in_channels=ci, out_channels=co, kernel_size=k, stride=1
            )
            self.crop = nodes.Pad2dNode(left=-3, right=-3, top=-3, bottom=-3)
            self.input("in0") - self.pad - self.conv - self.crop - self.output("out0")

    rng = torch.Generator().manual_seed(0)
    x = torch.randn(ci, hw, hw, generator=rng)
    w = torch.randn(co, ci, k, k, generator=rng) * 0.1
    b = torch.randn(co, generator=rng)
    net = Net()
    net.conv["weight"] = pyvai.Tensor.from_numpy(w.numpy())
    net.conv["bias"] = pyvai.Tensor.from_numpy(b.numpy())
    got = net(in0=pyvai.Tensor.from_numpy(x.numpy())).to_numpy()
    want = F.conv2d(F.pad(x[None].double(), (3,) * 4, mode="reflect"), w.double(), b.double())[0]
    assert got.shape == tuple(want.shape)
    torch.testing.assert_close(torch.from_numpy(got).double(), want, rtol=FP16[0], atol=FP16[1])


def test_pad2d_fp16():
    check_fp16(
        lambda: nodes.Pad2dNode(left=3, right=3, top=3, bottom=3, mode=pyvai.PadMode.REFLECT),
        (3, 5, 7),
        lambda in0: F.pad(in0[None], (3, 3, 3, 3), mode="reflect")[0],
        tol=EXACT,
    )
