"""SimSwap golden dumps: the original netArc and Generator (faceswap-reference.py's definitions of
SimSwap's arcface_models.py / fs_networks.py) in PyTorch, FP32 on the CPU, stage by stage.

    python simswap-reference.py --out DIR --source IMG --target IMG [--target-face N]
                                [--rotate 0|90|180|270] [--floor] [--weights DIR]

The faces are found and aligned as faceswap-reference.py does (SCRFD-10G turned four ways,
SimSwap's 224 templates, warpAffine bilinear with border replicate): the source's largest face,
the target's face N (eye distance order, largest first). --rotate turns the target photo
clockwise before detection.

DIR/reference.safetensors (FP32), every tensor with a batch axis of 1:
  src.crop      [1, 3, 224, 224]  the aligned source crop, RGB / 255
  arc.in        [1, 3, 112, 112]  ImageNet mean / std, F.interpolate to 112 (nearest)
  arc.stem      [1, 64, 55, 55]   conv1 - bn1 - prelu - maxpool
  arc.layer1-4  [1, C, H, W]      after each IR-SE stage (64@55, 128@28, 256@14, 512@7)
  arc.out       [1, 512]          bn3's output, before the L2 normalisation
  latent        [1, 512]          F.normalize(arc.out): the identity the generator gets
  gen.in        [1, 3, 224, 224]  the aligned target crop, RGB / 255
  gen.first     [1, 64, 224, 224] reflect pad - conv7 - bn - relu
  gen.down1-3   [1, C, H, W]      128@112, 256@56, 512@28
  gen.block0-8  [1, 512, 28, 28]  after each AdaIN residual block
  gen.up3-1     [1, C, H, W]      256@56, 128@112, 64@224
  gen.out       [1, 3, 224, 224]  (tanh + 1) / 2, the swapped face
plus DIR/src.png, tgt.png and out.png (the crops and the result, for a look).

--floor also writes DIR/floor.json: per stage, the rel L2 (||a - b|| / ||b||) and max |a - b|
against the FP32 dump of the same models run
  fp64             in FP64 on the CPU;
  fp16_mps         in float16 on MPS, PyTorch's own FP16 throughout;
  fp16_mps_f32norm in float16 on MPS with InstanceNorm's mean and variance taken in FP32.
verify.h's limits are 2x fp64 (FP32) and 2x fp16_mps_f32norm (FP16), on the calibration cases
only. fp16_mps is kept for the record: its float16 instance norm loses the generator's AdaIN
blocks (cal-a: rel L2 0.37 at block 8, 31.8 dB at the output), while with FP32 statistics the
output is 74 dB from FP32. vAi's GroupNorm accumulates its statistics in FP32 whatever the
I/O dtype (vai/nodes/group-norm.h), so FP16 is judged against the second.
Every model runs on the same inputs as the dump (the FP64 run on the FP32 inputs; the FP16
runs get the inputs cast to float16 and their own netArc output).

SimSwap (neuralchen/SimSwap) is CC BY-NC 4.0; the insightface detector is non-commercial.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def reference_module():
    spec = importlib.util.spec_from_file_location(
        "faceswap_reference", HERE / "faceswap-reference.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def arc_stages(arc, x):
    s = {}
    x = arc.maxpool(arc.prelu(arc.bn1(arc.conv1(x))))
    s["arc.stem"] = x
    for i in range(1, 5):
        x = getattr(arc, f"layer{i}")(x)
        s[f"arc.layer{i}"] = x
    x = arc.dropout(arc.bn2(x)).view(x.size(0), -1)
    s["arc.out"] = arc.bn3(arc.fc(x))
    return s


def gen_stages(G, x, latent):
    s = {}
    x = G.first_layer(x)
    s["gen.first"] = x
    for name in ("down1", "down2", "down3"):
        x = getattr(G, name)(x)
        s[f"gen.{name}"] = x
    for i, block in enumerate(G.BottleNeck):
        x = block(x, latent)
        s[f"gen.block{i}"] = x
    for name in ("up3", "up2", "up1"):
        x = getattr(G, name)(x)
        s[f"gen.{name}"] = x
    s["gen.out"] = (G.last_layer(x) + 1) / 2
    return s


@torch.no_grad()
def run(arc, G, src_crop, tgt_crop, mean, std):
    """Every stage from the two crops (float tensors [1, 3, 224, 224], RGB / 255)."""
    s = {"src.crop": src_crop}
    s["arc.in"] = F.interpolate((src_crop - mean) / std, size=(112, 112))
    s.update(arc_stages(arc, s["arc.in"]))
    s["latent"] = F.normalize(s["arc.out"], dim=1)
    s["gen.in"] = tgt_crop
    s.update(gen_stages(G, tgt_crop, s["latent"]))
    return s


class F32Stats:
    """InstanceNorm with its mean and variance in FP32, for an FP16 model."""

    def __init__(self, ref):
        self.cls, self.orig = ref.InstanceNorm, ref.InstanceNorm.forward

    def __enter__(self):
        def forward(norm, x):
            xf = x.float()
            xf = xf - xf.mean((2, 3), True)
            return (xf * torch.rsqrt((xf * xf).mean((2, 3), True) + norm.epsilon)).to(x.dtype)

        self.cls.forward = forward

    def __exit__(self, *exc):
        self.cls.forward = self.orig


def compare(got, ref):
    out = {}
    for k, r in ref.items():
        g = got[k].float().cpu().double()
        r = r.double()
        out[k] = dict(
            rel_l2=float((g - r).norm() / r.norm().clamp_min(1e-30)),
            max_abs=float((g - r).abs().max()),
        )
    return out


def png(t):
    a = (t[0].permute(1, 2, 0).clamp(0, 1).numpy()[:, :, ::-1] * 255).round().astype(np.uint8)
    return a


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--target", type=Path, required=True)
    ap.add_argument("--target-face", type=int, default=0)
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--weights", type=Path, default=REPO / "data/ckpts/faceswap/downloads")
    a = ap.parse_args()

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    ref = reference_module()
    fs = ref.FaceSwapper(a.weights)

    src = cv2.imread(str(a.source))
    tgt = cv2.imread(str(a.target))
    if a.rotate:
        tgt = cv2.rotate(tgt, ROTATE[a.rotate])
    _, skps, _, _ = ref.detect_robust(fs.det, src)
    if len(skps) == 0:
        raise SystemExit(f"no face in {a.source}")
    sk = max(skps, key=lambda k: np.linalg.norm(k[1] - k[0]))
    _, tkps, _, _ = ref.detect_robust(fs.det, tgt)
    order = sorted(range(len(tkps)), key=lambda i: -np.linalg.norm(tkps[i][1] - tkps[i][0]))
    if a.target_face >= len(order):
        raise SystemExit(f"{a.target} has {len(order)} faces, no face {a.target_face}")
    tk = tkps[order[a.target_face]]

    src_crop = fs.to_tensor(fs.crop(src, sk, "simswap")[0])
    tgt_crop = fs.to_tensor(fs.crop(tgt, tk, "simswap")[0])
    s = run(fs.arc, fs.G, src_crop, tgt_crop, fs.mean, fs.std)

    a.out.mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.float().contiguous() for k, v in s.items()},
        str(a.out / "reference.safetensors"),
        metadata={
            "source": a.source.name,
            "target": a.target.name,
            "target_face": str(a.target_face),
            "rotate": str(a.rotate),
            "torch": torch.__version__,
        },
    )
    cv2.imwrite(str(a.out / "src.png"), png(src_crop))
    cv2.imwrite(str(a.out / "tgt.png"), png(tgt_crop))
    cv2.imwrite(str(a.out / "out.png"), png(s["gen.out"]))
    with torch.no_grad():
        result = F.interpolate((s["gen.out"] - fs.mean) / fs.std, size=(112, 112))
        cos = float(F.normalize(fs.arc(result), dim=1) @ s["latent"].T)
    print(f"{a.out}: {len(s)} tensors; netArc cosine of the result to the source {cos:.3f}")

    if a.floor:
        floor = {}
        arc64, g64 = fs.arc.double(), fs.G.double()
        floor["fp64"] = compare(
            run(
                arc64, g64, src_crop.double(), tgt_crop.double(), fs.mean.double(), fs.std.double()
            ),
            s,
        )
        fs.arc.float()
        fs.G.float()
        if torch.backends.mps.is_available():
            dev = torch.device("mps")
            arc16, g16 = fs.arc.to(dev).half(), fs.G.to(dev).half()
            args16 = (
                src_crop.to(dev).half(),
                tgt_crop.to(dev).half(),
                fs.mean.to(dev).half(),
                fs.std.to(dev).half(),
            )
            floor["fp16_mps"] = compare(run(arc16, g16, *args16), s)
            with F32Stats(ref):
                floor["fp16_mps_f32norm"] = compare(run(arc16, g16, *args16), s)
        (a.out / "floor.json").write_text(json.dumps(floor, indent=1))
        for kind, f in floor.items():
            worst = {
                k: f"{v['rel_l2']:.1e}"
                for k, v in f.items()
                if k in ("arc.out", "latent", "gen.block8", "gen.out")
            }
            print(f"  floor {kind}: {worst}")


if __name__ == "__main__":
    main()
