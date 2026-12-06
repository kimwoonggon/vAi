"""Lays out an official VLA-Adapter checkpoint the way vAi reads it.

    pip install torch safetensors huggingface_hub
    python openhelix-weights-convertor.py [--repo VLA-Adapter/LIBERO-Spatial-Pro | --src DIR]
                                          [--data DIR] [--out DIR]

prepare-assets.py downloads the repo and runs this; run it by hand for a folder you have.

The official checkpoints (VLA-Adapter/LIBERO-{Spatial,Object,Goal,Long}-Pro, MIT) hold:

  - model.safetensors: the Prismatic VLM (DINOv2 ViT-L/14 + SigLIP So400m/14 vision,
    the fused-GELU MLP projector, Qwen2.5-0.5B and the 64 action queries), BF16.
    vAi reads it as it is, so it is hard-linked (copied across volumes), never
    symlinked: the layout must hold real files on Windows too.
  - action_head--checkpoint.pt, proprio_projector--checkpoint.pt: DDP state dicts (keys
    "module.<name>"), pickles. vAi reads safetensors only, so each becomes one file:
        action_head.safetensors        "action_head.<name>"        (L1RegressionActionHead)
        proprio_projector.safetensors  "proprio_projector.<name>"  (ProprioProjector)
    every tensor bit for bit in its own dtype (BF16): no folding, no renaming beyond the
    prefix. film_gen (unused by MLPResNetBlock_Pro.forward) is kept so the file is the
    checkpoint the official code loads; the vAi loader skips it.
  - config.json, dataset_statistics.json (the q01 / q99 of the LIBERO suite): copied.
  - tokenizer.json (Qwen2.5's): copied into data/tokenizers/vla_adapter/.

The pickles are opened with torch.load(weights_only=True), which refuses to run code.

Position embeddings: the Prismatic featurizers are built at img_size 224, so both
pos_embed tables already hold the 16 x 16 patch grid the policy runs at (DINOv2's
without its class / register rows, timm's no_embed_class). Nothing is interpolated;
the shapes are asserted here.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DATA = Path(__file__).resolve().parents[3] / "data"
FILES = [
    "model.safetensors",
    "action_head--checkpoint.pt",
    "proprio_projector--checkpoint.pt",
    "config.json",
    "dataset_statistics.json",
    "tokenizer.json",
]
COMPONENTS = {
    "action_head--checkpoint.pt": "action_head",
    "proprio_projector--checkpoint.pt": "proprio_projector",
}


def place(src: Path, dst: Path) -> str:
    """dst as a real file with src's bytes: a hard link where the volume allows, else a copy."""
    src = src.resolve()  # the HF cache's blob, not its symlink
    if dst.is_symlink() or dst.exists():
        if not dst.is_symlink() and os.path.samefile(src, dst):
            return "in place"
        dst.unlink()
    try:
        os.link(src, dst)
        return "hard-linked"
    except OSError:
        shutil.copyfile(src, dst)
        return "copied"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo",
        default="VLA-Adapter/LIBERO-Spatial-Pro",
        help="HuggingFace repo of the checkpoint",
    )
    parser.add_argument("--src", type=Path, help="a local folder with the files instead of --repo")
    parser.add_argument(
        "--data", type=Path, default=DATA, help="the data root (default: the repo's data/)"
    )
    parser.add_argument(
        "--out", type=Path, help="default: DATA/ckpts/vla_adapter/openhelix/<variant>"
    )
    args = parser.parse_args()

    if args.src is not None:
        src = args.src
        variant = src.name
    else:
        from huggingface_hub import hf_hub_download

        src = Path(hf_hub_download(args.repo, FILES[0])).parent
        for name in FILES[1:]:
            hf_hub_download(args.repo, name)
        variant = args.repo.split("/")[-1]
    out = args.out or args.data / "ckpts" / "vla_adapter" / "openhelix" / variant
    out.mkdir(parents=True, exist_ok=True)

    # The VLM, as it is
    how = place(src / "model.safetensors", out / "model.safetensors")
    with safe_open(str(src / "model.safetensors"), "pt") as f:
        dino = f.get_slice("vision_backbone.featurizer.pos_embed").get_shape()
        siglip = f.get_slice("vision_backbone.fused_featurizer.pos_embed").get_shape()
        n_keys = len(list(f.keys()))
    assert dino == [1, 256, 1024], f"DINOv2 pos_embed {dino}: not the 16 x 16 grid of 224 px"
    assert siglip == [1, 256, 1152], f"SigLIP pos_embed {siglip}: not the 16 x 16 grid of 224 px"
    print(
        f"model.safetensors: {n_keys} tensors ({how}); pos_embed DINOv2 {dino}, SigLIP {siglip}: no resampling"
    )

    # The two DDP pickles -> safetensors
    for name, prefix in COMPONENTS.items():
        state = torch.load(src / name, map_location="cpu", weights_only=True)
        tensors, dtypes = {}, {}
        for key, tensor in state.items():
            key = key.removeprefix("module.")
            tensors[f"{prefix}.{key}"] = tensor.detach().contiguous().clone()
            dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1
        params = sum(t.numel() for t in tensors.values())
        save_file(tensors, out / f"{prefix}.safetensors", metadata={"format": "pt", "source": name})
        print(
            f"{name} -> {prefix}.safetensors: {len(tensors)} tensors, {params / 1e6:.1f}M values, {dtypes}"
        )

    for name in ["config.json", "dataset_statistics.json"]:
        if (src / name).resolve() != (out / name).resolve():
            shutil.copyfile(src / name, out / name)

    tokenizers = args.data / "tokenizers" / "vla_adapter"
    tokenizers.mkdir(parents=True, exist_ok=True)
    tokenizer = tokenizers / "tokenizer.json"
    if tokenizer.is_symlink() or tokenizer.exists():
        tokenizer.unlink()
    shutil.copyfile(src / "tokenizer.json", tokenizer)

    config = json.loads((out / "config.json").read_text())
    stats = json.loads((out / "dataset_statistics.json").read_text())
    print(f"wrote {out}")
    print(
        f"config: {config['vision_backbone_id']}, {config['llm_backbone_id']}, {config['image_resize_strategy']}"
    )
    print(f"dataset_statistics: {list(stats)}")


if __name__ == "__main__":
    main()
