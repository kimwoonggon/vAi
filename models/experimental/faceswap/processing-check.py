"""Face swap's host processing (processing.h) against the reference Python stack.

The C++ test (test-faceswap-processing --dump <dir>) writes a photo, the aligned crop, M and
two face masks; this script rebuilds each the way the original code does and compares:

  M      Umeyama's similarity with scaling (skimage.transform.SimilarityTransform's
         _umeyama, reimplemented here in numpy) from the 5 landmarks to the FFHQ template
         (vivefaceswap face_align.py: ffhq_src * 224 / 512)
  crop   cv2.warpAffine(photo, M, (224, 224)), INTER_LINEAR; our crops replicate the border,
         so BORDER_REPLICATE (the face is inside the photo, so it does not matter here)
  masks  SimSwap reverse2wholeimage: white crop warped back, > 20 -> 255, erode 40 x 40,
         GaussianBlur 41 x 41 sigma 0, / 255;  insightface inswapper: the same with the
         kernels from the mask's extent (erode max(size // 10, 10), blur 2 max(size // 20, 5) + 1).
         Both in float32 (cv2's 8-bit paths round in fixed point). The warp's coordinates are
         quantised to 1/32 px in cv2, so a handful of rim pixels fall on the other side of the
         > 20 threshold; the erosion spreads each over its kernel and the blur smooths it, so the
         masks agree to max 1e-2 / mean 1e-4 (under one 8-bit level after the blend), not exactly.

Usage: python processing-check.py <test-faceswap-processing binary> [--keep <dir>]
Exit 0 when every comparison is within tolerance.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

FFHQ_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float64,
)


def umeyama(src, dst):
    """skimage.transform._geometric._umeyama(src, dst, estimate_scale=True)."""
    num, dim = src.shape
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_d, dst_d = src - src_mean, dst - dst_mean
    A = dst_d.T @ src_d / num
    d = np.ones(dim)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1
    T = np.eye(dim + 1)
    U, S, V = np.linalg.svd(A)
    rank = np.linalg.matrix_rank(A)
    if rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = U @ V
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = U @ np.diag(d) @ V
            d[dim - 1] = s
    else:
        T[:dim, :dim] = U @ np.diag(d) @ V
    scale = 1.0 / src_d.var(0).sum() * (S @ d)
    T[:dim, dim] = dst_mean - scale * (T[:dim, :dim] @ src_mean.T)
    T[:dim, :dim] *= scale
    return T[:2]


def read_ppm(p):
    data = Path(p).read_bytes()
    parts = data.split(b"\n", 3)
    w, h = map(int, parts[1].split())
    return np.frombuffer(parts[3], np.uint8).reshape(h, w, 3)


def ref_mask(M, shape, crop, kernels):
    H, W = shape
    white = np.full((crop, crop), 255.0, np.float32)
    IM = cv2.invertAffineTransform(M)
    m = cv2.warpAffine(white, IM, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)
    m[m > 20] = 255.0
    if kernels is None:  # inswapper: from the mask's extent
        ys, xs = np.where(m == 255)
        size = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
        k = max(size // 10, 10)
        b = 2 * max(size // 20, 5) + 1
    else:
        k, b = kernels
    m = cv2.erode(m, np.ones((k, k), np.uint8), iterations=1)
    m = cv2.GaussianBlur(m, (b, b), 0)
    return m / 255.0, k, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("binary")
    ap.add_argument("--keep")
    a = ap.parse_args()
    out = Path(a.keep) if a.keep else Path(tempfile.mkdtemp())
    subprocess.run([a.binary, "--dump", str(out)], check=True)

    ok = True

    def say(good, text):
        nonlocal ok
        ok &= bool(good)
        print(f"  [{'ok' if good else 'FAIL'}] {text}")

    lines = (out / "case.txt").read_text().split("\n")
    kps = np.array(lines[0].split(), np.float64).reshape(5, 2)
    M_ours = np.array(lines[1].split(), np.float64).reshape(2, 3)
    M_ref = umeyama(kps, FFHQ_512 * 224 / 512)
    err = np.abs(M_ours - M_ref).max()
    say(err < 1e-4, f"M against Umeyama: max |diff| {err:.2e}")

    photo = read_ppm(out / "photo.ppm")
    crop = read_ppm(out / "crop.ppm").astype(np.int32)
    ref = cv2.warpAffine(photo, M_ref, (224, 224), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    d = np.abs(crop - ref.astype(np.int32))
    say(d.mean() <= 0.5 and d.max() <= 3, f"crop against warpAffine: mean |diff| {d.mean():.3f}, max {d.max()}")

    H, W = photo.shape[:2]
    for name, kernels in (("mask_simswap", (40, 41)), ("mask_scaled", None)):
        ours = np.fromfile(out / f"{name}.f32", np.float32).reshape(H, W)
        ek, bk = map(int, (out / f"{name}.txt").read_text().split())
        refm, k, b = ref_mask(M_ref, (H, W), 224, kernels)
        dm = np.abs(ours - refm)
        say(
            (ek, bk) == (k, b) and dm.max() < 1e-2 and dm.mean() < 1e-4,
            f"{name}: kernels ours {ek}/{bk} reference {k}/{b}, max |diff| {dm.max():.2e}, "
            f"mean {dm.mean():.2e}",
        )

    src_map = np.array([
        [[51.642, 50.115], [57.617, 49.990], [35.740, 69.007], [51.157, 89.050], [57.025, 89.702]],
        [[45.031, 50.118], [65.568, 50.872], [39.677, 68.111], [45.177, 86.190], [64.246, 86.758]],
        [[39.730, 51.138], [72.270, 51.138], [56.000, 68.493], [42.463, 87.010], [69.537, 87.010]],
        [[46.845, 50.872], [67.382, 50.118], [72.737, 68.111], [48.167, 86.758], [67.236, 86.190]],
        [[54.796, 49.990], [60.771, 50.115], [76.673, 69.007], [55.388, 89.702], [61.257, 89.050]]]) * 224 / 112
    for line in (out / "simswap.txt").read_text().strip().split("\n"):
        pts, rest = line.split("|")
        k = np.array(pts.split(), np.float64).reshape(5, 2)
        idx, *m = rest.split()
        errs = []
        for t in src_map:  # SimSwap face_align_ffhqandnewarc.estimate_norm, mode 'None'
            M = umeyama(k, t)
            errs.append(np.sqrt((((k @ M[:, :2].T) + M[:, 2] - t) ** 2).sum(1)).sum())
        ref_idx = int(np.argmin(errs))
        dM = np.abs(np.array(m, np.float64).reshape(2, 3) - umeyama(k, src_map[ref_idx])).max()
        say(int(idx) == ref_idx and dM < 1e-4, f"SimSwap template: ours {idx}, reference {ref_idx}, M max |diff| {dM:.2e}")

    print("all passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
