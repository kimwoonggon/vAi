"""processing.h's bicubic-AA resize against torchvision's (independent verifier).

    python models/experimental/evo1/tests/resize_check.py IMAGE [--size 448]

Builds the resize's tap matrices in float64 the way processing.h computes them (PIL's
kernel, a = -0.5, normalized over the taps inside the image) and prints the largest
difference to torchvision's FP32 and FP64 resize(antialias=True) of the same image.
"""

import argparse

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms.functional import InterpolationMode


def taps(n_in, n_out):
    a = -0.5

    def f(x):
        x = abs(x)
        if x < 1:
            return ((a + 2) * x - (a + 3)) * x * x + 1
        if x < 2:
            return (((x - 5) * x + 8) * x - 4) * a
        return 0.0

    scale = n_in / n_out
    support = 2 * max(scale, 1)
    inv = 1 / scale if scale >= 1 else 1
    W = np.zeros((n_out, n_in))
    for i in range(n_out):
        c = scale * (i + 0.5)
        xmin = max(int(c - support + 0.5), 0)
        xs = min(int(c + support + 0.5), n_in) - xmin
        w = np.array([f((j + xmin - c + 0.5) * inv) for j in range(xs)])
        w /= w.sum()
        W[i, xmin : xmin + xs] = w
    return W


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--size", type=int, default=448)
    args = parser.parse_args()
    size = args.size

    im = (
        np.array(Image.open(args.image).convert("RGB")).astype(np.float32).transpose(2, 0, 1)
        / 255.0
    )
    t = torch.from_numpy(im)
    bicubic = InterpolationMode.BICUBIC
    ref = TF.resize(t, [size, size], interpolation=bicubic, antialias=True).numpy()
    Wx = taps(im.shape[2], size)
    Wy = taps(im.shape[1], size)
    mine = np.stack([Wy @ c @ Wx.T for c in im.astype(np.float64)])
    d = np.abs(mine - ref)
    i = np.unravel_index(d.argmax(), d.shape)
    print(
        "max |diff| in [0,1] units",
        d.max(),
        "at",
        i,
        "normalized",
        d.max() / 0.225,
        "mean",
        d.mean(),
    )
    ref64 = TF.resize(t.double(), [size, size], interpolation=bicubic, antialias=True).numpy()
    print(
        "torch fp32 vs torch fp64 max",
        np.abs(ref64 - ref).max(),
        " mine vs torch fp64",
        np.abs(mine - ref64).max(),
    )


if __name__ == "__main__":
    main()
