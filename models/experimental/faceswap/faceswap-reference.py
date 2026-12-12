"""Face swap reference: the original models in PyTorch / ONNX Runtime, FP32 on the CPU.

  detect  insightface SCRFD-10G (scrfd_10g_bnkps.onnx, antelopev2): RGB (x - 127.5) / 128,
          aspect-kept resize into 640 x 640 at the top left, strides 8 / 16 / 32 with 2 anchors,
          distance2bbox / distance2kps, score 0.5, NMS 0.4 (insightface model_zoo/scrfd.py)
  align   5 landmarks -> a 224 crop: 'simswap' (default; SimSwap's 224 model: the five legacy
          pose templates src_map, the one with the least error) or 'ffhq' (vivefaceswap);
          Umeyama similarity, warpAffine bilinear, border replicate
  id      SimSwap netArc (arcface_checkpoint.tar, IR-SE ResNet-101): the aligned source crop,
          ImageNet mean / std, F.interpolate to 112 (nearest), L2-normalised
  swap    SimSwap Generator_Adain_Upsample 224 (people/latest_net_G.pth): target crop RGB
          [0, 1], (tanh + 1) / 2 (SimSwap test_wholeimage_swapsingle.py / fs_networks.py)
  paste   as processing.h: the crop's white square warped back, > 20 -> 255, erode
          max(size // 10, 10), blur 2 max(size // 20, 5) + 1 (insightface inswapper); several
          faces smallest first, each mask times (1 - core) of the faces pasted before it, the
          core being the face ellipse on the crop mapped back (overlapping cores: no cut)

SimSwap (neuralchen/SimSwap) and the insightface models are for non-commercial research only.
The network definitions below follow SimSwap's models/fs_networks.py and arcface_models.py.

Usage: python faceswap-reference.py --source a.jpg --target b.jpg --out result.png
       [--faces all|largest] [--align simswap|ffhq] [--weights data/ckpts/faceswap/downloads]
"""

import argparse
import collections
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------- networks


class InstanceNorm(nn.Module):
    def __init__(self, epsilon=1e-8):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, x):
        x = x - torch.mean(x, (2, 3), True)
        return x * torch.rsqrt(torch.mean(x * x, (2, 3), True) + self.epsilon)


class ApplyStyle(nn.Module):
    def __init__(self, latent_size, channels):
        super().__init__()
        self.linear = nn.Linear(latent_size, channels * 2)

    def forward(self, x, latent):
        style = self.linear(latent).view(-1, 2, x.size(1), 1, 1)
        return x * (style[:, 0] * 1 + 1.0) + style[:, 1] * 1


class ResnetBlockAdain(nn.Module):
    def __init__(self, dim, latent_size):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, padding=0), InstanceNorm()
        )
        self.style1 = ApplyStyle(latent_size, dim)
        self.act1 = nn.ReLU(True)
        self.conv2 = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3, padding=0), InstanceNorm()
        )
        self.style2 = ApplyStyle(latent_size, dim)

    def forward(self, x, dlatents_in_slice):
        y = self.conv1(x)
        y = self.style1(y, dlatents_in_slice)
        y = self.act1(y)
        y = self.conv2(y)
        y = self.style2(y, dlatents_in_slice)
        return x + y


class Generator(nn.Module):
    """SimSwap Generator_Adain_Upsample(input_nc=3, output_nc=3, latent_size=512, n_blocks=9, deep=False)."""

    def __init__(self, latent_size=512, n_blocks=9):
        super().__init__()
        bn, act = nn.BatchNorm2d, nn.ReLU(True)
        self.first_layer = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(3, 64, 7, padding=0), bn(64), act
        )
        self.down1 = nn.Sequential(nn.Conv2d(64, 128, 3, stride=2, padding=1), bn(128), act)
        self.down2 = nn.Sequential(nn.Conv2d(128, 256, 3, stride=2, padding=1), bn(256), act)
        self.down3 = nn.Sequential(nn.Conv2d(256, 512, 3, stride=2, padding=1), bn(512), act)
        self.BottleNeck = nn.Sequential(
            *[ResnetBlockAdain(512, latent_size) for _ in range(n_blocks)]
        )

        def up(cin, cout):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear"),
                nn.Conv2d(cin, cout, 3, padding=1),
                bn(cout),
                act,
            )

        self.up3, self.up2, self.up1 = up(512, 256), up(256, 128), up(128, 64)
        self.last_layer = nn.Sequential(
            nn.ReflectionPad2d(3), nn.Conv2d(64, 3, 7, padding=0), nn.Tanh()
        )

    def forward(self, x, dlatents):
        x = self.down3(self.down2(self.down1(self.first_layer(x))))
        for block in self.BottleNeck:
            x = block(x, dlatents)
        x = self.last_layer(self.up1(self.up2(self.up3(x))))
        return (x + 1) / 2


def load_netarc(path):
    """arcface_checkpoint.tar pickles the whole module (models.arcface_models.ResNet). Load it with
    weights_only=True and only these classes allow-listed, and keep its state dict."""

    class SEBlock(nn.Module):
        pass

    class IRBlock(nn.Module):
        pass

    class ResNet(nn.Module):
        pass

    mod = types.ModuleType("models.arcface_models")
    for c in (SEBlock, IRBlock, ResNet):
        c.__module__ = "models.arcface_models"
        c.__qualname__ = c.__name__
        setattr(mod, c.__name__, c)
    pkg = types.ModuleType("models")
    pkg.arcface_models = mod
    sys.modules.setdefault("models", pkg)
    sys.modules["models.arcface_models"] = mod
    torch.serialization.add_safe_globals(
        [
            ResNet,
            IRBlock,
            SEBlock,
            nn.Conv2d,
            nn.BatchNorm2d,
            nn.BatchNorm1d,
            nn.PReLU,
            nn.MaxPool2d,
            nn.Sequential,
            nn.AdaptiveAvgPool2d,
            nn.Linear,
            nn.Sigmoid,
            nn.Dropout,
            set,
            collections.OrderedDict,
        ]
    )
    obj = torch.load(path, map_location="cpu", weights_only=True)
    net = NetArc()
    net.load_state_dict(obj.state_dict(), strict=True)
    return net.eval()


class SE(nn.Module):
    def __init__(self, c, r=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c, c // r), nn.PReLU(), nn.Linear(c // r, c), nn.Sigmoid()
        )

    def forward(self, x):
        b, c = x.shape[:2]
        return x * self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)


class IR(nn.Module):
    def __init__(self, cin, cout, stride=1, downsample=None):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cin, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.prelu = nn.PReLU()
        self.conv2 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = downsample
        self.se = SE(cout)

    def forward(self, x):
        out = self.prelu(self.bn1(self.conv1(self.bn0(x))))
        out = self.se(self.bn2(self.conv2(out)))
        res = self.downsample(x) if self.downsample is not None else x
        return self.prelu(out + res)


class NetArc(nn.Module):
    """SimSwap arcface_models.ResNet(IRBlock, [3, 4, 23, 3], use_se=True)."""

    def __init__(self, layers=(3, 4, 23, 3)):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, 1, bias=False)  # no padding: 112 -> 110
        self.bn1 = nn.BatchNorm2d(64)
        self.prelu = nn.PReLU()
        self.maxpool = nn.MaxPool2d(2, 2)
        cin = 64
        for i, (c, n) in enumerate(zip((64, 128, 256, 512), layers)):
            stride = 1 if i == 0 else 2
            ds = (
                nn.Sequential(nn.Conv2d(cin, c, 1, stride, bias=False), nn.BatchNorm2d(c))
                if stride != 1 or cin != c
                else None
            )
            blocks = [IR(cin, c, stride, ds)] + [IR(c, c) for _ in range(n - 1)]
            setattr(self, f"layer{i + 1}", nn.Sequential(*blocks))
            cin = c
        self.bn2 = nn.BatchNorm2d(512)
        self.dropout = nn.Dropout()
        self.fc = nn.Linear(512 * 7 * 7, 512)
        self.bn3 = nn.BatchNorm1d(512)

    def forward(self, x):
        x = self.maxpool(self.prelu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.dropout(self.bn2(x)).view(x.size(0), -1)
        return self.bn3(self.fc(x))


# ----------------------------------------------------------------------------- detection


def scrfd_detect(sess, img_bgr, size=640, thresh=0.5, nms=0.4):
    h, w = img_bgr.shape[:2]
    if h / w > 1:
        nh, nw = size, int(size * w / h)
    else:
        nw, nh = size, int(size * h / w)
    scale = nh / h
    det = np.zeros((size, size, 3), np.uint8)
    det[:nh, :nw] = cv2.resize(img_bgr, (nw, nh))
    blob = ((det[:, :, ::-1].astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
    outs = sess.run(None, {sess.get_inputs()[0].name: blob})
    boxes, kpss, scores = [], [], []
    for i, stride in enumerate((8, 16, 32)):
        sc, bb, kp = outs[i][:, 0], outs[i + 3] * stride, outs[i + 6] * stride
        fh, fw = size // stride, size // stride
        centers = (np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32) * stride).reshape(
            -1, 2
        )
        centers = np.repeat(centers, 2, axis=0)
        keep = np.where(sc >= thresh)[0]
        c = centers[keep]
        b = np.stack(
            [
                c[:, 0] - bb[keep, 0],
                c[:, 1] - bb[keep, 1],
                c[:, 0] + bb[keep, 2],
                c[:, 1] + bb[keep, 3],
            ],
            1,
        )
        k = np.stack([c[:, j % 2] + kp[keep, j] for j in range(10)], 1).reshape(-1, 5, 2)
        boxes.append(b), kpss.append(k), scores.append(sc[keep])
    boxes, kpss, scores = (
        np.concatenate(boxes) / scale,
        np.concatenate(kpss) / scale,
        np.concatenate(scores),
    )
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        area = lambda j: (boxes[j, 2] - boxes[j, 0] + 1) * (boxes[j, 3] - boxes[j, 1] + 1)
        iou = inter / (area(i) + area(order[1:]) - inter)
        order = order[1:][iou <= nms]
    return boxes[keep], kpss[keep], scores[keep]


def nms_order(boxes, scores, thr):
    order, keep = scores.argsort()[::-1], []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        area = lambda j: (boxes[j, 2] - boxes[j, 0]) * (boxes[j, 3] - boxes[j, 1])
        order = order[1:][inter / (area(i) + area(order[1:]) - inter) <= thr]
    return keep


def upright(k, b):
    """Landmarks laid out as an upright face in the frame they were detected in: eyes above the
    nose above the mouth, left eye and left mouth corner on the left, eye distance 25-65 % of
    the box width. SCRFD scores a face upside down or on its side high, but its landmarks then
    come out wrong; this tells them apart."""
    le, re, no, lm, rm = k[:, 0], k[:, 1], k[:, 2], k[:, 3], k[:, 4]
    eye_y = (le[:, 1] + re[:, 1]) / 2
    mouth_y = (lm[:, 1] + rm[:, 1]) / 2
    ratio = np.linalg.norm(re - le, axis=1) / np.maximum(b[:, 2] - b[:, 0], 1e-6)
    return (
        (eye_y < no[:, 1])
        & (no[:, 1] < mouth_y)
        & (le[:, 0] < re[:, 0])
        & (lm[:, 0] < rm[:, 0])
        & (ratio > 0.25)
        & (ratio < 0.65)
    )


def detect_robust(sess, img, size=640, turns=(0, 1, 2, 3)):
    """SCRFD on the photo turned 0 / 90 / 180 / 270 degrees clockwise (SCRFD saw upright faces;
    one lying on its side scores low and its landmarks go wrong), each turn retried on a canvas
    twice the size when it finds nothing (a face filling the frame is larger than SCRFD saw);
    detections whose landmarks are not laid out upright in their own frame dropped (upright()),
    the rest mapped back to the photo, then one NMS over all by score. Returns (boxes, kps, scores, turn of each face)."""
    h, w = img.shape[:2]
    allb, allk, alls, allt = [], [], [], []
    for t in turns:
        r = np.ascontiguousarray(np.rot90(img, -t)) if t else img
        b, k, s = scrfd_detect(sess, r, size)
        if not len(k):
            rh, rw = r.shape[:2]
            pad = cv2.copyMakeBorder(
                r, rh // 2, rh // 2, rw // 2, rw // 2, cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            b, k, s = scrfd_detect(sess, pad, size)
            off = np.array([rw // 2, rh // 2], np.float32)
            k, b = k - off, b - np.tile(off, 2)
        ok = upright(k, b) if len(k) else np.zeros(0, bool)
        b, k, s = b[ok], k[ok], s[ok]
        if not len(k):
            continue
        # The landmarks and the box's four corners, back through the turns: one clockwise turn of
        # an H-high image maps (x, y) -> (H - 1 - y, x); undo them last first, each with the
        # height the image had before it.
        corners = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1)
        pts = np.concatenate([k, corners], 1)
        heights = [h if i % 2 == 0 else w for i in range(t)]
        x, y = pts[..., 0].copy(), pts[..., 1].copy()
        for i in reversed(range(t)):
            x, y = y, heights[i] - 1 - x
        pts = np.stack([x, y], -1)
        k, c = pts[:, :5], pts[:, 5:]
        b = np.stack([c[..., 0].min(1), c[..., 1].min(1), c[..., 0].max(1), c[..., 1].max(1)], 1)
        allb.append(b)
        allk.append(k)
        alls.append(s)
        allt += [90 * t] * len(s)
    if not allk:
        return np.zeros((0, 4)), np.zeros((0, 5, 2)), np.zeros(0), []
    b, k, s = np.concatenate(allb), np.concatenate(allk), np.concatenate(alls)
    keep = nms_order(b, s, 0.4)
    return b[keep], k[keep], s[keep], [allt[i] for i in keep]


# ----------------------------------------------------------------------------- alignment

FFHQ_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ]
)
SRC_MAP_112 = np.array(
    [
        [[51.642, 50.115], [57.617, 49.990], [35.740, 69.007], [51.157, 89.050], [57.025, 89.702]],
        [[45.031, 50.118], [65.568, 50.872], [39.677, 68.111], [45.177, 86.190], [64.246, 86.758]],
        [[39.730, 51.138], [72.270, 51.138], [56.000, 68.493], [42.463, 87.010], [69.537, 87.010]],
        [[46.845, 50.872], [67.382, 50.118], [72.737, 68.111], [48.167, 86.758], [67.236, 86.190]],
        [[54.796, 49.990], [60.771, 50.115], [76.673, 69.007], [55.388, 89.702], [61.257, 89.050]],
    ]
)


def umeyama(src, dst):
    n = src.shape[0]
    sm, dm = src.mean(0), dst.mean(0)
    sd, dd = src - sm, dst - dm
    A = dd.T @ sd / n
    d = np.ones(2)
    if np.linalg.det(A) < 0:
        d[1] = -1
    U, S, V = np.linalg.svd(A)
    R = U @ np.diag(d) @ V
    scale = (S @ d) / sd.var(0).sum()
    M = np.zeros((2, 3))
    M[:, :2] = scale * R
    M[:, 2] = dm - scale * R @ sm
    return M


def align(kps, size=224, mode="simswap"):
    if mode == "ffhq":
        return umeyama(kps, FFHQ_512 * size / 512)
    best, best_err = None, np.inf
    for t in SRC_MAP_112 * size / 112:
        M = umeyama(kps, t)
        err = np.sqrt(((kps @ M[:, :2].T + M[:, 2] - t) ** 2).sum(1)).sum()
        if err < best_err:
            best, best_err = M, err
    return best


# ----------------------------------------------------------------------------- paste


def face_masks(M, crop, shape):
    H, W = shape
    IM = cv2.invertAffineTransform(M)
    m = cv2.warpAffine(np.full((crop, crop), 255.0, np.float32), IM, (W, H), borderValue=0.0)
    m[m > 20] = 255.0
    ys, xs = np.where(m == 255)
    size = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
    k, b = max(size // 10, 10), 2 * max(size // 20, 5) + 1
    soft = cv2.GaussianBlur(cv2.erode(m, np.ones((k, k), np.uint8)), (b, b), 0) / 255.0
    # the core: the face ellipse on the crop (processing.h FaceEllipse), feathered, mapped back
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    qx, qy = M[0, 0] * xx + M[0, 1] * yy + M[0, 2], M[1, 0] * xx + M[1, 1] * yy + M[1, 2]
    d = np.sqrt(((qx / crop - 0.5) / 0.26) ** 2 + ((qy / crop - 0.58) / 0.33) ** 2)
    t = np.clip((1 - d) / 0.15, 0, 1)
    return soft.astype(np.float32), (t * t * (3 - 2 * t)).astype(np.float32)


def composite(photo, crops, Ms, areas, crop=224, max_overlap=0.1):
    out = photo.astype(np.float32)
    H, W = photo.shape[:2]
    masks = [face_masks(M, crop, (H, W)) for M in Ms]
    order = sorted(range(len(crops)), key=lambda i: areas[i])
    overlapping = []
    for n, i in enumerate(order):
        soft = masks[i][0].copy()
        for j in order[:n]:
            ci, cj = masks[i][1] > 0.5, masks[j][1] > 0.5
            if (ci & cj).sum() / max(1, min(ci.sum(), cj.sum())) > max_overlap:
                overlapping.append((j, i))
                continue
            soft *= 1 - masks[j][1]
        warped = cv2.warpAffine(crops[i], cv2.invertAffineTransform(Ms[i]), (W, H), borderValue=0.0)
        out = soft[..., None] * warped.astype(np.float32) + (1 - soft[..., None]) * out
    return np.clip(np.round(out), 0, 255).astype(np.uint8), order, overlapping


# ----------------------------------------------------------------------------- pipeline


class FaceSwapper:
    def __init__(self, weights):
        w = Path(weights)
        self.det = ort.InferenceSession(
            str(w / "insightface/antelopev2/scrfd_10g_bnkps.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.G = Generator()
        self.G.load_state_dict(
            torch.load(w / "simswap/people/latest_net_G.pth", map_location="cpu", weights_only=True)
        )
        self.G.eval()
        self.arc = load_netarc(w / "simswap/arcface_checkpoint.tar")
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @staticmethod
    def to_tensor(crop_bgr):
        return torch.from_numpy(crop_bgr[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255

    def crop(self, img, kps, mode):
        M = align(kps, 224, mode)
        return cv2.warpAffine(
            img, M, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        ), M

    @torch.no_grad()
    def identity(self, crops_bgr):
        x = torch.cat([self.to_tensor(c) for c in crops_bgr])
        lat = F.normalize(
            self.arc(F.interpolate((x - self.mean) / self.std, size=(112, 112))), dim=1
        )
        return lat.mean(0, keepdim=True)

    @torch.no_grad()
    def swap(self, crops_bgr, latent, batch=4):
        outs = []
        for i in range(0, len(crops_bgr), batch):
            x = torch.cat([self.to_tensor(c) for c in crops_bgr[i : i + batch]])
            y = self.G(x, latent.expand(x.size(0), -1))
            outs += [
                (t.permute(1, 2, 0).clamp(0, 1).numpy()[:, :, ::-1] * 255).round().astype(np.uint8)
                for t in y
            ]
        return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--faces", choices=["all", "largest"], default="all")
    ap.add_argument("--align", choices=["simswap", "ffhq"], default="simswap")
    ap.add_argument("--det-size", type=int, default=640)
    ap.add_argument(
        "--min-eye", type=float, default=20.0, help="skip faces whose eyes are closer (px)"
    )
    ap.add_argument("--weights", default="data/ckpts/faceswap/downloads")
    ap.add_argument(
        "--golden", action="store_true", help="also write reference.safetensors next to --out"
    )
    a = ap.parse_args()

    fs = FaceSwapper(a.weights)
    src, tgt = cv2.imread(a.source), cv2.imread(a.target)
    _, skps, _, how = detect_robust(fs.det, src, a.det_size)
    print(f"source: {len(skps)} faces (turns {how})")
    if len(skps) == 0:
        sys.exit("no face in the source")
    sk = max(skps, key=lambda k: np.linalg.norm(k[1] - k[0]))
    latent = fs.identity([fs.crop(src, sk, a.align)[0]])

    boxes, kpss, scores, how = detect_robust(fs.det, tgt, a.det_size)
    eyes = [float(np.linalg.norm(k[1] - k[0])) for k in kpss]
    sel = [i for i in range(len(kpss)) if eyes[i] >= a.min_eye]
    if a.faces == "largest" and sel:
        sel = [max(sel, key=lambda i: eyes[i])]
    print(
        f"target: {len(kpss)} faces (turns {how}), swapping {len(sel)} (eye distances {[round(e) for e in eyes]})"
    )
    crops, Ms = zip(*[fs.crop(tgt, kpss[i], a.align) for i in sel]) if sel else ([], [])
    swapped = fs.swap(list(crops), latent)
    out, order, overlapping = composite(tgt, swapped, list(Ms), [eyes[i] ** 2 for i in sel])
    print(f"pasted in order {[sel[i] for i in order]}, overlapping cores {overlapping}")
    cv2.imwrite(a.out, out)
    if a.golden:
        # A conformance golden (conformance.py e2e-*): the result's pixels and the target's faces
        # next to the PNG, so the shared checker sees a dump.
        from safetensors.numpy import save_file

        save_file(
            {
                "swapped": np.ascontiguousarray(out[:, :, ::-1]),
                "target.kps": np.asarray(kpss, np.float32).reshape(-1, 5, 2),
                "target.scores": np.asarray(scores, np.float32).reshape(-1),
            },
            str(Path(a.out).parent / "reference.safetensors"),
        )


if __name__ == "__main__":
    main()
