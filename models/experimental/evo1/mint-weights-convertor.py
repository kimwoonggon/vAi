"""Turns an official Evo-1 checkpoint (a DeepSpeed .pt) into the safetensors file vAi reads.

    pip install torch safetensors huggingface_hub
    python mint-weights-convertor.py [--repo MINT-SJTU/Evo1_LIBERO [--revision REV] | --src DIR]
                                     [--variant NAME] [--out DIR]

The official checkpoints (MINT-SJTU/Evo1_LIBERO, Evo1_MetaWorld, Evo1_SO100, ...) are
DeepSpeed model-state files, mp_rank_00_model_states.pt, a pickle holding the module's
state_dict next to the optimizer and scheduler state. vAi reads safetensors only, so this
keeps the module's tensors and nothing else:

  - every tensor of checkpoint["module"], under its own name, in its own dtype (BF16),
    bit for bit: no folding, no renaming, so the file is the checkpoint the official code
    loads with load_state_dict(strict=True) (mint-reference.py does exactly that);
  - config.json and norm_stats.json, copied next to it (files, not links).

The pickle is opened with torch.load(weights_only=True), which refuses to run code from
the file. The output goes to data/ckpts/evo1/mint/<variant>/ by default, <variant> the
repo's suffix (LIBERO for MINT-SJTU/Evo1_LIBERO); with --src, the folder name's suffix
unless --variant says otherwise. prepare-assets.py downloads and calls convert().
The HF repos MINT-SJTU/Evo1_* carry no license card.
"""

import argparse
import json
import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parents[3] / "data"
FILES = ["mp_rank_00_model_states.pt", "config.json", "norm_stats.json"]


def convert(src: Path, out: Path) -> Path:
    """src/mp_rank_00_model_states.pt -> out/model.safetensors, the two JSONs copied."""
    import torch
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    # DeepSpeed pickles a builtins.set next to the tensors; torch < 2.6 does not allow it
    # under weights_only by default. A set is data, so this lets no code run either.
    torch.serialization.add_safe_globals([set])
    checkpoint = torch.load(src / FILES[0], map_location="cpu", weights_only=True, mmap=True)
    module = checkpoint["module"]
    print(
        f"{src / FILES[0]}: {len(module)} tensors, DeepSpeed {checkpoint.get('ds_version')}, "
        f"step {checkpoint.get('global_steps')}"
    )

    tensors = {}
    dtypes = {}
    for name, tensor in module.items():
        tensors[name] = tensor.detach().contiguous().clone()
        dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1
    params = sum(t.numel() for t in tensors.values())
    print(f"dtypes {dtypes}, {params / 1e6:.1f}M values")

    target = out / "model.safetensors"
    save_file(tensors, str(target), metadata={"format": "pt", "source": "Evo-1 DeepSpeed module"})
    for name in FILES[1:]:
        dst = out / name
        if dst.is_symlink():
            dst.unlink()  # copyfile would write through the link
        shutil.copyfile(src / name, dst)

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    print(f"wrote {target} ({target.stat().st_size / 2**20:.0f} MiB)")
    print(
        f"config: vlm {config.get('vlm_name')}, horizon {config.get('horizon')}, "
        f"per_action_dim {config.get('per_action_dim')}, state_dim {config.get('state_dim')}"
    )
    return target


def download(repo: str, revision=None) -> Path:
    """The checkpoint's three files, through the Hugging Face cache; returns their folder."""
    from huggingface_hub import hf_hub_download

    paths = [Path(hf_hub_download(repo, name, revision=revision)) for name in FILES]
    return paths[0].parent


def variant_of(name: str) -> str:
    """Evo1_LIBERO -> LIBERO."""
    return name.split("/")[-1].split("_", 1)[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--repo",
        default="MINT-SJTU/Evo1_LIBERO",
        help="Hugging Face repo of the official checkpoint",
    )
    parser.add_argument("--revision", help="branch, tag or commit of --repo (default: main)")
    parser.add_argument("--src", type=Path, help="a local folder with the files instead of --repo")
    parser.add_argument("--variant", help="the folder under data/ckpts/evo1/mint/")
    parser.add_argument("--out", type=Path, help="default: data/ckpts/evo1/mint/<variant>")
    args = parser.parse_args()

    if args.src is not None:
        src = args.src
        variant = args.variant or variant_of(src.name)
    else:
        src = download(args.repo, args.revision)
        variant = args.variant or variant_of(args.repo)
    convert(src, args.out or DATA / "ckpts" / "evo1" / "mint" / variant)


if __name__ == "__main__":
    main()
