"""SAM 3D Objects' front end for the vAi backend: masked photo -> 02_ss_input.

Runs only MoGe (the official pointmap model, PyTorch CPU FP32) and the official
SS preprocessor, then writes OUT/02_ss_input.safetensors, which vAi's
sam3d-objects-run reads. The big generators are not loaded. Interim: replaced
by the vAi MoGe + preprocessing port.

    python -I sam3d_preprocess_job.py --input rgba.png --out DIR --reference REF_DIR \
        --ckpt CKPT_DIR --dinov2 DINOV2_DIR --official REPO --workspace DIR [--threads 8]

Prints "[vai3d] stage depth" and "[vai3d] preprocessed <path> <seconds>".
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
import time


def say(*parts):
    print("[vai3d]", *parts, flush=True)


def flat(prefix, obj, out):
    import torch

    if isinstance(obj, torch.Tensor):
        out[prefix] = obj.detach().cpu().contiguous().clone()
    elif isinstance(obj, dict):
        for k, v in obj.items():
            flat(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            flat(f"{prefix}.{i}", v, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dinov2", required=True)
    ap.add_argument("--official", required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    sys.path.insert(0, args.reference)
    sys.path.insert(0, args.official)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()

    import cpu_shim

    cpu_shim.install(args.threads)
    import numpy as np
    import torch
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from PIL import Image
    from run_reference import build_workspace
    from safetensors.torch import save_file
    from sam3d_objects.pipeline.inference_pipeline_pointmap import InferencePipelinePointMap

    torch.set_grad_enabled(False)
    cfg = OmegaConf.load(build_workspace(args.ckpt, args.workspace, args.dinov2))
    say("stage depth")
    pipe = InferencePipelinePointMap.__new__(InferencePipelinePointMap)
    pipe.device = torch.device("cpu")
    pipe.dtype = torch.float32
    pipe.pad_size = cfg.get("pad_size", 1.0)
    pipe.depth_model = instantiate(cfg.depth_model)
    pipe.clip_pointmap_beyond_scale = cfg.get("clip_pointmap_beyond_scale", None)
    pipe.ss_preprocessor = instantiate(cfg.ss_preprocessor)
    moge = pipe.depth_model.model
    moge.infer = functools.partial(type(moge).infer.__get__(moge), use_fp16=False)

    rgba = np.array(Image.open(args.input).convert("RGBA"))
    image = pipe.merge_image_and_mask(rgba, None)
    pm = pipe.compute_pointmap(image)
    ss_input = pipe.preprocess_image(image, pipe.ss_preprocessor, pointmap=pm["pointmap"])
    path = os.path.join(args.out, "02_ss_input.safetensors")
    save_file(flat("", ss_input, {}), path)
    say("preprocessed", path, f"{time.perf_counter() - t0:.1f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        say("error", f"{type(e).__name__}: {e}")
        sys.exit(1)
