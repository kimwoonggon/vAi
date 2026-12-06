"""Downloads VLA-Adapter and lays it out where demo-vla_adapter looks, on any OS.

    pip install torch safetensors "huggingface_hub>=0.23"   # the CPU torch is enough
    python models/experimental/vla_adapter/prepare-assets.py [--repo VLA-Adapter/LIBERO-Spatial-Pro]
                                                             [--data DIR] [--keep-download]

1. Downloads the files openhelix-weights-convertor.py needs from the Hugging Face repo
   (model.safetensors 2.5 GB, the two .pt heads, config.json, dataset_statistics.json,
   tokenizer.json; MIT) into DATA/ckpts/vla_adapter/download/<variant>/ as real files
   (local_dir, no symlinks into the HF cache).
2. Runs openhelix-weights-convertor.py on that folder, which writes
       DATA/ckpts/vla_adapter/openhelix/<variant>/  model.safetensors (hard-linked or copied),
           action_head.safetensors, proprio_projector.safetensors, config.json,
           dataset_statistics.json
       DATA/tokenizers/vla_adapter/tokenizer.json
3. Removes the download folder unless --keep-download (the hard link keeps the weights).

DATA defaults to the repo's data/, which .gitignore keeps out of git: the weights can
never be committed. A gated or private repo needs `huggingface-cli login` (or HF_TOKEN)
first; LIBERO-Spatial-Pro is public.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[2] / "data"
FILES = [
    "model.safetensors",
    "action_head--checkpoint.pt",
    "proprio_projector--checkpoint.pt",
    "config.json",
    "dataset_statistics.json",
    "tokenizer.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repo", default="VLA-Adapter/LIBERO-Spatial-Pro", help="Hugging Face repo"
    )
    parser.add_argument("--revision", help="a commit or tag of the repo (default: main)")
    parser.add_argument(
        "--data", type=Path, default=DATA, help="the data root (default: the repo's data/)"
    )
    parser.add_argument("--keep-download", action="store_true", help="keep the downloaded files")
    args = parser.parse_args()

    import huggingface_hub
    from huggingface_hub import snapshot_download

    major, minor = (int(x) for x in huggingface_hub.__version__.split(".")[:2])
    if (major, minor) < (0, 23):
        sys.exit("huggingface_hub >= 0.23 is needed (local_dir with real files, not symlinks)")

    variant = args.repo.split("/")[-1]
    data = args.data.resolve()
    download = data / "ckpts" / "vla_adapter" / "download" / variant
    out = data / "ckpts" / "vla_adapter" / "openhelix" / variant

    print(f"downloading {args.repo} -> {download}")
    snapshot_download(args.repo, revision=args.revision, allow_patterns=FILES, local_dir=download)
    missing = [name for name in FILES if not (download / name).is_file()]
    if missing:
        sys.exit(f"{args.repo} has no {', '.join(missing)}")

    convertor = HERE / "openhelix-weights-convertor.py"
    command = [
        sys.executable,
        str(convertor),
        "--src",
        str(download),
        "--data",
        str(data),
        "--out",
        str(out),
    ]
    subprocess.run(command, check=True)

    if not args.keep_download:
        shutil.rmtree(download)
        print(f"removed {download}")

    for path in [out / "model.safetensors", data / "tokenizers" / "vla_adapter" / "tokenizer.json"]:
        if path.is_symlink() or not path.is_file():
            sys.exit(f"{path} is not a real file")
    print(f"assets ready under {data}; run demo-vla_adapter (or pass it --data {data})")


if __name__ == "__main__":
    main()
