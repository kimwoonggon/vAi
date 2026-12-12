"""One SAM 3D Objects job for the desktop app's interim 3D backend (ReferenceHarnessBackend).

The PyTorch CPU reference harness (models/experimental/sam3d_objects/reference on
feat/sam3d-port's reference worktree) is used as a library, unmodified: its
``cpu_shim`` makes the official code run on the Mac CPU and its
``build_workspace`` writes the FP32 CPU configs. This script runs the official
stages once (no sweep, no goldens), prints machine-readable progress lines for
the app, and writes a standard 3DGS PLY (the official ``Gaussian.save_ply``)
and the pose.

Progress (stdout, one per line; the app parses them, see Sam3dLogParser.kt):

    [vai3d] stage load            models
    [vai3d] stage condition       MoGe pointmap, preprocessing, condition embedding
    [vai3d] shape i/N             sparse-structure flow step i
    [vai3d] texture i/N           structured-latent flow step i
    [vai3d] stage gaussians       Gaussian decoder
    [vai3d] ply <path>
    [vai3d] done {json}           timings, Gaussian count, pose
    [vai3d] error <message>

Usage:
    python sam3d_reference_job.py --input rgba.png --out DIR --reference REF_DIR \
        --ckpt CKPT_DIR --dinov2 DINOV2_DIR [--official REPO] [--workspace DIR] \
        [--ss-steps 25] [--ss-shortcut] [--slat-steps 25] [--seed 42] [--threads 10]

    --ss-shortcut runs the geometry flow in the checkpoint's distilled shortcut
    mode (no CFG, one evaluation a step) instead of the official CFG schedule.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback


def say(*parts):
    print("[vai3d]", *parts, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="RGBA png, the object's mask in alpha")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", required=True, help="the harness folder (cpu_shim.py, run_reference.py)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dinov2", required=True)
    ap.add_argument("--official", default=None)
    ap.add_argument("--workspace", default=None, help="configs folder (default OUT/../workspace)")
    ap.add_argument("--ss-steps", type=int, default=25)
    ap.add_argument("--ss-shortcut", action="store_true",
                    help="geometry flow in shortcut (distilled) mode, e.g. 4 steps")
    ap.add_argument("--slat-steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=10)
    args = ap.parse_args()

    sys.path.insert(0, args.reference)
    if args.official:
        sys.path.insert(0, args.official)
    os.makedirs(args.out, exist_ok=True)
    t = {}
    t0 = time.perf_counter()

    say("stage load")
    import cpu_shim

    cpu_shim.install(args.threads)
    import functools

    import numpy as np
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from PIL import Image
    from run_reference import build_workspace

    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    ws = args.workspace or os.path.join(os.path.dirname(os.path.abspath(args.out)), "workspace")
    pipe = instantiate(OmegaConf.load(build_workspace(args.ckpt, ws, args.dinov2)))
    moge = pipe.depth_model.model   # the reference's FP32 (MoGe's infer autocasts by default)
    moge.infer = functools.partial(type(moge).infer.__get__(moge), use_fp16=False)
    t["load"] = time.perf_counter() - t0

    def progress(gen, tag, total):
        orig = type(gen).generate_iter.__get__(gen)

        def it(*a, **k):
            i = 0
            for item in orig(*a, **k):
                i += 1
                say(f"{tag} {min(i, total)}/{total}")
                yield item

        gen.generate_iter = it

    progress(pipe.models["ss_generator"], "shape", args.ss_steps)
    progress(pipe.models["slat_generator"], "texture", args.slat_steps)

    rgba = np.array(Image.open(args.input).convert("RGBA"))
    say("stage condition")
    t1 = time.perf_counter()
    image = pipe.merge_image_and_mask(rgba, None)
    pm = pipe.compute_pointmap(image)
    ss_input = pipe.preprocess_image(image, pipe.ss_preprocessor, pointmap=pm["pointmap"])
    slat_input = pipe.preprocess_image(image, pipe.slat_preprocessor)
    t["condition"] = time.perf_counter() - t1

    t1 = time.perf_counter()
    ret = pipe.sample_sparse_structure(ss_input, inference_steps=args.ss_steps, use_distillation=args.ss_shortcut)
    pose = pipe.pose_decoder(ret, scene_scale=ss_input.get("pointmap_scale"), scene_shift=ss_input.get("pointmap_shift"))
    pose = {k: v for k, v in pose.items() if isinstance(v, torch.Tensor)}
    if "scale" in pose:
        pose["scale"] = pose["scale"] * ret["downsample_factor"]
    t["shape"] = time.perf_counter() - t1

    t1 = time.perf_counter()
    slat = pipe.sample_slat(slat_input, ret["coords"], inference_steps=args.slat_steps)
    t["texture"] = time.perf_counter() - t1

    say("stage gaussians")
    t1 = time.perf_counter()
    gs = pipe.models["slat_decoder_gs"](slat)[0]
    ply = os.path.join(args.out, "object.ply")
    gs.save_ply(ply)
    t["gaussians"] = time.perf_counter() - t1
    say("ply", ply)

    info = {
        "ply": ply,
        "gaussians": int(gs.get_xyz.shape[0]),
        "voxels": int(ret["coords"].shape[0]),
        "ss_steps": args.ss_steps,
        "ss_shortcut": bool(args.ss_shortcut),
        "slat_steps": args.slat_steps,
        "seed": args.seed,
        "seconds": {k: round(v, 2) for k, v in t.items()},
        "total_seconds": round(time.perf_counter() - t0, 2),
        "pose": {k: v.detach().cpu().reshape(-1).tolist() for k, v in pose.items()},
        "backend": "PyTorch CPU reference (official SAM 3D Objects, FP32)",
    }
    with open(os.path.join(args.out, "result.json"), "w") as f:
        json.dump(info, f, indent=1)
    say("done", json.dumps(info))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # the app shows the last error line
        traceback.print_exc()
        say("error", f"{type(e).__name__}: {e}".replace("\n", " "))
        sys.exit(1)
