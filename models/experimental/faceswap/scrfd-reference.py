"""SCRFD-10G golden dumps: insightface's scrfd_10g_bnkps.onnx (antelopev2) in ONNX Runtime, FP32
on the CPU, stage by stage, and faceswap-reference.py's four-turn detection of the whole photo.

    python scrfd-reference.py --out DIR --image IMG [--rotate-photo DEG] [--turn 0|1|2|3] [--pad]
                              [--floor] [--weights DIR]

--rotate-photo turns the photo itself clockwise first (90 / 180 / 270), so that detect_robust
has to find its faces at another turn.

The network sees one 640 x 640 blob made as insightface's SCRFD.detect makes it: the photo turned
--turn times clockwise (and with --pad put on a black canvas twice its size, centred), resized
aspect-kept (cv2.resize, bilinear) into the top-left corner, RGB, (x - 127.5) / 128.

DIR/reference.safetensors (FP32):
  blob                 [1, 3, 640, 640]
  c8, c16, c32         backbone outputs (88@80, 88@40, 224@20; ONNX 338, 355, 379)
  p8, p16, p32         PAFPN outputs (56 each; ONNX 423, 430, 431)
  cls8 / reg8 / kps8   the head's maps at stride 8: sigmoid scores [2, 80, 80], distances
  ... 16, 32           times the level's scale [8, ...], landmark offsets [20, ...]; the
                       anchor a of a cell owns channels a (cls), 4a..4a+3 (reg), 10a..10a+9 (kps)
  det.boxes / kps / scores   this blob's detections (score 0.5, NMS 0.4), photo pixels of the
                       turned (padded) photo
  robust.boxes / kps / scores / turns   detect_robust on the photo: four turns, the pad retry,
                       upright landmarks, one NMS; photo pixels
DIR/photo.png: the photo as OpenCV decoded it, lossless, for the port to start from (JPEG
decoders differ by a few levels: libjpeg here, stb_image in the demo, Android's on the phone;
that is not the port's to match).
DIR/meta.json: image, turn, pad, the resize's scale and size.

--floor writes DIR/floor.json: per stage, the rel L2 and max |d| against the ORT dump of the same
network rebuilt in PyTorch (ScrfdTorch, from the ONNX initializers; checked to match ORT) in FP64
on the CPU and in float16 on MPS. verify.h's SCRFD limits are 2x these, on calibration cases only.

The insightface models are for non-commercial research only.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnx import numpy_helper
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ONNX = "insightface/antelopev2/scrfd_10g_bnkps.onnx"
STAGES = {"c8": "338", "c16": "355", "c32": "379", "p8": "423", "p16": "430", "p32": "431"}
HEADS = {8: ("441", "443", "444"), 16: ("464", "466", "467"), 32: ("487", "489", "490")}


def reference_module():
    spec = importlib.util.spec_from_file_location(
        "faceswap_reference", HERE / "faceswap-reference.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def onnx_convs(model):
    """The Conv nodes' weights and biases in graph order, and the head's three scales."""
    init = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    convs, scales = [], []
    for n in model.graph.node:
        if n.op_type == "Conv":
            convs.append((init[n.input[1]], init[n.input[2]]))
        elif n.op_type == "Mul":
            scales.append(float(init[n.input[1]]))
    assert len(convs) == 58 and len(scales) == 3
    return convs, scales


class ScrfdTorch(nn.Module):
    """scrfd_10g_bnkps rebuilt from its ONNX graph (58 convs in graph order, BN already folded):
    a ResNet-like backbone (stem 3 convs + maxpool; stages of basic blocks 3 / 4 / 2 / 3, the
    first block of stages 2-4 downsampling with a 2x2 ceil-mode avgpool + 1x1 conv shortcut),
    a PAFPN neck and one head per stride (3 convs + ReLU, then cls / reg x scale / kps)."""

    def __init__(self, convs, scales):
        super().__init__()
        self.w = nn.ParameterList(
            [nn.Parameter(torch.from_numpy(w.copy()), requires_grad=False) for w, _ in convs]
        )
        self.b = nn.ParameterList(
            [nn.Parameter(torch.from_numpy(b.copy()), requires_grad=False) for _, b in convs]
        )
        self.scales = scales

    def conv(self, i, x, stride=1, relu=False, res=None):
        k = self.w[i].shape[-1]
        y = F.conv2d(x, self.w[i], self.b[i], stride=stride, padding=k // 2)
        if res is not None:
            y = y + res
        return F.relu(y) if relu else y

    def block(self, i, x, down=None):
        y = self.conv(i, x, stride=2 if down is not None else 1, relu=True)
        sc = x if down is None else self.conv(down, F.avg_pool2d(x, 2, 2, ceil_mode=True))
        return self.conv(i + 1, y, res=sc, relu=True)

    def forward(self, x):
        s = {}
        x = self.conv(0, x, stride=2, relu=True)
        x = self.conv(1, x, relu=True)
        x = F.max_pool2d(self.conv(2, x, relu=True), 2, 2)
        for i in (3, 5, 7):
            x = self.block(i, x)
        x = self.block(9, x, down=11)
        for i in (12, 14, 16):
            x = self.block(i, x)
        s["c8"] = x
        x = self.block(18, x, down=20)
        x = self.block(21, x)
        s["c16"] = x
        x = self.block(23, x, down=25)
        for i in (26, 28):
            x = self.block(i, x)
        s["c32"] = x
        l2 = self.conv(32, s["c32"])
        l1 = self.conv(31, s["c16"], res=F.interpolate(l2, scale_factor=2, mode="nearest"))
        l0 = self.conv(30, s["c8"], res=F.interpolate(l1, scale_factor=2, mode="nearest"))
        f0, f1, f2 = self.conv(33, l0), self.conv(34, l1), self.conv(35, l2)
        p1 = self.conv(36, f0, stride=2, res=f1)
        p2 = self.conv(37, p1, stride=2, res=f2)
        s["p8"], s["p16"], s["p32"] = f0, self.conv(38, p1), self.conv(39, p2)
        for lvl, (stride, base) in enumerate(((8, 40), (16, 46), (32, 52))):
            h = s[f"p{stride}"]
            for j in range(3):
                h = self.conv(base + j, h, relu=True)
            s[f"cls{stride}"] = torch.sigmoid(self.conv(base + 3, h))
            s[f"reg{stride}"] = self.conv(base + 4, h) * self.scales[lvl]
            s[f"kps{stride}"] = self.conv(base + 5, h)
        return s


def make_blob(img, size=640):
    """insightface SCRFD.detect's input: aspect-kept resize into the top-left corner."""
    h, w = img.shape[:2]
    if h / w > 1:
        nh, nw = size, int(size * w / h)
    else:
        nw, nh = size, int(size * h / w)
    det = np.zeros((size, size, 3), np.uint8)
    det[:nh, :nw] = cv2.resize(img, (nw, nh))
    blob = ((det[:, :, ::-1].astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(blob), nh / h, (nw, nh)


def ort_stages(sess, blob):
    names = list(STAGES.values()) + [n for v in HEADS.values() for n in v]
    outs = dict(zip(names, sess.run(names, {sess.get_inputs()[0].name: blob})))
    s = {k: outs[v] for k, v in STAGES.items()}
    for stride, (c, r, k) in HEADS.items():
        s[f"cls{stride}"] = 1.0 / (1.0 + np.exp(-outs[c].astype(np.float64)))
        s[f"reg{stride}"] = outs[r]
        s[f"kps{stride}"] = outs[k]
    return {k: np.asarray(v, np.float32) for k, v in s.items()}


def session_with_stages(path):
    model = onnx.load(str(path))
    have = {o.name for o in model.graph.output}
    for name in list(STAGES.values()) + [n for v in HEADS.values() for n in v]:
        if name not in have:
            model.graph.output.append(onnx.helper.make_empty_tensor_value_info(name))
    opt = ort.SessionOptions()
    opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(
        model.SerializeToString(), opt, providers=["CPUExecutionProvider"]
    ), model


def compare(got, ref):
    out = {}
    for k, r in ref.items():
        g = got[k].float().cpu().double().numpy()
        r = np.asarray(r, np.float64)
        out[k] = dict(
            rel_l2=float(np.linalg.norm(g - r) / max(np.linalg.norm(r), 1e-30)),
            max_abs=float(np.abs(g - r).max()),
        )
    return out


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--turn", type=int, choices=[0, 1, 2, 3], default=0)
    ap.add_argument("--pad", action="store_true")
    ap.add_argument("--rotate-photo", type=int, choices=[0, 90, 180, 270], default=0)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--weights", type=Path, default=REPO / "data/ckpts/faceswap/downloads")
    a = ap.parse_args()

    ref = reference_module()
    img = cv2.imread(str(a.image))
    if a.rotate_photo:
        img = np.ascontiguousarray(np.rot90(img, -a.rotate_photo // 90))
    turned = np.ascontiguousarray(np.rot90(img, -a.turn)) if a.turn else img
    if a.pad:
        rh, rw = turned.shape[:2]
        turned = cv2.copyMakeBorder(
            turned, rh // 2, rh // 2, rw // 2, rw // 2, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )
    blob, scale, (nw, nh) = make_blob(turned)

    sess, model = session_with_stages(a.weights / ONNX)
    s = ort_stages(sess, blob)
    plain = ort.InferenceSession(str(a.weights / ONNX), providers=["CPUExecutionProvider"])
    db, dk, ds = ref.scrfd_detect(plain, turned)
    rb, rk, rs, rt = ref.detect_robust(plain, img)

    tensors = {
        "blob": blob,
        **s,
        "det.boxes": np.asarray(db, np.float32).reshape(-1, 4),
        "det.kps": np.asarray(dk, np.float32).reshape(-1, 5, 2),
        "det.scores": np.asarray(ds, np.float32).reshape(-1),
        "robust.boxes": np.asarray(rb, np.float32).reshape(-1, 4),
        "robust.kps": np.asarray(rk, np.float32).reshape(-1, 5, 2),
        "robust.scores": np.asarray(rs, np.float32).reshape(-1),
        "robust.turns": np.asarray(rt, np.float32).reshape(-1),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out / "photo.png"), img)
    save_file(
        {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in tensors.items()},
        str(a.out / "reference.safetensors"),
        metadata={
            "image": a.image.name,
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
        },
    )
    (a.out / "meta.json").write_text(
        json.dumps(
            dict(
                image=str(a.image.relative_to(REPO))
                if a.image.is_absolute() and REPO in a.image.parents
                else str(a.image),
                rotate_photo=a.rotate_photo,
                turn=a.turn,
                pad=a.pad,
                scale=scale,
                resized=[nw, nh],
            ),
            indent=1,
        )
    )

    net = ScrfdTorch(*onnx_convs(model)).eval()
    with torch.no_grad():
        mine = net(torch.from_numpy(blob))
    worst = max(compare(mine, s).values(), key=lambda v: v["rel_l2"])
    assert worst["rel_l2"] < 1e-4, (
        f"ScrfdTorch does not match ORT: {worst}"
    )  # a wrong layer: > 1e-2
    print(
        f"{a.out}: {len(ds)} detections on the blob, {len(rs)} on the photo (turns {rt}); "
        f"ScrfdTorch vs ORT worst rel L2 {worst['rel_l2']:.1e}"
    )

    if a.floor:
        floor = {}
        with torch.no_grad():
            floor["fp64"] = compare(net.double()(torch.from_numpy(blob).double()), s)
            net.float()
            if torch.backends.mps.is_available():
                dev = torch.device("mps")
                floor["fp16_mps"] = compare(
                    net.to(dev).half()(torch.from_numpy(blob).to(dev).half()), s
                )
        (a.out / "floor.json").write_text(json.dumps(floor, indent=1))
        for kind, f in floor.items():
            print(f"  floor {kind}: " + " ".join(f"{k}={v['rel_l2']:.1e}" for k, v in f.items()))


if __name__ == "__main__":
    main()
