"""SAM 3 click-head precision floors: what FP16 (or FP32) does to Sam3TrackerModel without vAi,
the yardstick for verify.h's ClickLimits.

    python click-floor.py REF_DIR:TEST_DIR [REF_DIR:TEST_DIR ...]

Each pair holds sam3-tracker-reference.py dumps of the same image and clicks: REF_DIR the FP32
golden (or FP32 run), TEST_DIR the run under test: --dtype float16 --device mps (PyTorch's own
FP16: the FP16 floor) or a golden's fp64/ (the FP32 floor, golden as TEST against fp64 as REF).
Prints per pair, and the max over the pairs, the measures demo-sam3 --verify applies, grouped as
ClickLimits: rel L2 per stage, max |diff| of the IoU predictions and object scores, and the
post-processed masks' IoU (where both sides chose the same mask tokens).
"""

import re
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

REL = {
    "neck": r"trk_feat_s0|trk_feat_s1|trk_embed",
    "dense": r"c\d+_dense",
    "twoWay": r"c\d+_(queries|keys)",
    "head": r"c\d+_(upscaled|hyper)",
    "masks": r"c\d+_masks_all",
}
MAXABS = {"iou": r"c\d+_iou_all", "obj": r"c\d+_obj"}


def rel_l2(a, b):
    return float(np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-30))


def pair(refdir, testdir):
    ref = load_file(str(Path(refdir) / "reference.safetensors"))
    got = load_file(str(Path(testdir) / "reference.safetensors"))
    r = {}
    for group, pat in REL.items():
        vals = [rel_l2(got[k], ref[k]) for k in ref if re.fullmatch(pat, k)]
        if vals:
            r[group] = max(vals)
    for group, pat in MAXABS.items():
        r[group] = max(float(np.abs(got[k] - ref[k]).max()) for k in ref if re.fullmatch(pat, k))
    n = int(ref["click_count"][0])
    ious, flips = [], 0
    for i in range(n):
        p = f"c{i}_"
        if not np.array_equal(ref[p + "chosen"], got[p + "chosen"]):
            flips += 1
            continue
        a, b = got[p + "post_masks"] > 0.5, ref[p + "post_masks"] > 0.5
        inter = (a & b).reshape(a.shape[0], -1).sum(1)
        union = (a | b).reshape(a.shape[0], -1).sum(1)
        ious.append(float(np.min(np.where(union > 0, inter / np.maximum(union, 1), 1.0))))
    r["maskIou"] = min(ious) if ious else 1.0
    r["flips"] = flips
    return r


def main():
    rows = {}
    for arg in sys.argv[1:]:
        refdir, testdir = arg.split(":")
        rows[f"{Path(refdir).name}:{Path(testdir).name}"] = pair(refdir, testdir)
    keys = list(REL) + list(MAXABS) + ["maskIou", "flips"]
    print("pair".ljust(34) + "".join(k.rjust(10) for k in keys))
    for name, r in rows.items():
        cells = [r.get(k, "-") for k in keys]
        print(name[-34:].ljust(34) + "".join((f"{c:10.2e}" if isinstance(c, float) else str(c).rjust(10)) for c in cells))
    worst = {k: max((r[k] for r in rows.values() if k in r), default=0.0) for k in keys if k != "maskIou"}
    worst["maskIou"] = min(r["maskIou"] for r in rows.values())
    print("max (maskIou: min)".ljust(34) + "".join((f"{worst[k]:10.2e}" if isinstance(worst[k], float) else str(worst[k]).rjust(10)) for k in keys))


if __name__ == "__main__":
    main()
