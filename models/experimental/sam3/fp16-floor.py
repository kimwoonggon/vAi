"""SAM 3 precision floors: what FP16 (or FP32) does to Sam3Model without vAi, the yardstick for
verify.h's limits.

    python fp16-floor.py CASE_DIR [CASE_DIR ...]                        # FP16 floor
    python fp16-floor.py --test fp32 --ref fp64 CASE_DIR [CASE_DIR ...]  # FP32 floor

Each CASE_DIR holds sam3-reference.py dumps of one image and prompt: fp32/ (--dtype float32
--device cpu, as a golden), fp16/ (--dtype float16 --device mps, PyTorch's own FP16 run, weights
and activations) and fp64/ (--dtype float64). Prints, per case and as the max over the cases, the
measures
demo-sam3 --verify applies, grouped as verify.h's limits are: rel L2 per stage, max |diff| of
logits and normalized boxes over all queries, and the post-processed kept count, scores, pixel
boxes and mask IoU. The calibration cases are disjoint from the conformance cases that the
limits then judge.
"""

import re
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

REL = {
    "vit": r"vit_ln_pre|vit_layer_\d+|vit_out",
    "fpn": r"fpn_[012]",
    "text": r"text_hidden|text_feats",
    "encoder": r"enc_layer_\d+|mask_enc|pixel_embed|instance_embed",
    "geometry": r"geo_roi|geo_feats|prompt_feats",   # exemplar-box cases only
    "decoder": r"dec_query_pos_0|dec_hidden_\d+|dec_queries",
    "masks": r"pred_masks|semantic_seg",
}
MAXABS = {"logits": r"pred_logits|presence_logits|dec_presence", "boxes": r"pred_boxes|dec_boxes"}


def rel_l2(a, b):
    return float(np.linalg.norm((a - b).ravel()) / max(np.linalg.norm(b.ravel()), 1e-30))


def case(d, test, refdir):
    ref = load_file(str(d / refdir / "reference.safetensors"))
    got = load_file(str(d / test / "reference.safetensors"))
    r = {}
    for group, pat in REL.items():
        keys = [k for k in ref if re.fullmatch(pat, k)]
        if keys:
            r[group] = max(rel_l2(got[k], ref[k]) for k in keys)
    for group, pat in MAXABS.items():
        r[group] = max(float(np.abs(got[k] - ref[k]).max()) for k in ref if re.fullmatch(pat, k))
    K, K16 = ref["post_scores"].size, got["post_scores"].size
    r["kept"] = f"{K16}/{K}"
    if K == K16 and K:
        r["scores"] = float(np.abs(got["post_scores"] - ref["post_scores"]).max())
        r["box_px"] = float(np.abs(got["post_boxes"] - ref["post_boxes"]).max())
        a, b = got["post_masks"] > 0, ref["post_masks"] > 0.5
        inter = (a & b).reshape(K, -1).sum(1)
        union = (a | b).reshape(K, -1).sum(1)
        r["iou"] = float(np.min(np.where(union > 0, inter / np.maximum(union, 1), 1.0)))
    return r


def main():
    args = sys.argv[1:]
    test, refdir = "fp16", "fp32"
    while args and args[0].startswith("--"):
        if args[0] == "--test":
            test = args[1]
        elif args[0] == "--ref":
            refdir = args[1]
        args = args[2:]
    rows = {Path(d).name: case(Path(d), test, refdir) for d in args}
    keys = list(REL) + list(MAXABS) + ["kept", "scores", "box_px", "iou"]
    print("case".ljust(22) + "".join(k.rjust(10) for k in keys))
    for name, r in rows.items():
        cells = [r.get(k, "-") for k in keys]
        print(name.ljust(22) + "".join((f"{c:10.2e}" if isinstance(c, float) else str(c).rjust(10)) for c in cells))
    worst = {
        k: max((r[k] for r in rows.values() if isinstance(r.get(k), float)), default=0.0)
        for k in keys
        if k not in ("kept", "iou")
    }
    worst["iou"] = min((r["iou"] for r in rows.values() if "iou" in r), default=1.0)
    print("max".ljust(22) + "".join((f"{worst[k]:10.2e}" if k in worst else "".rjust(10)) for k in keys))


if __name__ == "__main__":
    main()
