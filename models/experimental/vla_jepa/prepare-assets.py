"""Fetches what demo-vla_jepa reads from Hugging Face into the repo's data/ folder.

    pip install "huggingface_hub>=0.23"   # or: uv run --with huggingface_hub python ...
    python models/experimental/vla_jepa/prepare-assets.py [--data DIR]

Both repos are public: no login or token is needed. Everything lands as real files
(no symlinks into the Hugging Face cache), so the layout works on Windows as well:

    DIR/ckpts/vla_jepa/lerobot/LIBERO/model.safetensors                 6.2 GB, BF16
    DIR/ckpts/vla_jepa/lerobot/LIBERO/policy_preprocessor_step_3_normalizer_processor.safetensors
        from lerobot/VLA-JEPA-LIBERO (Apache-2.0)
    DIR/tokenizers/qwen3vl/tokenizer.json
        from Qwen/Qwen3-VL-2B-Instruct (Apache-2.0)

The checkpoint is kept whole: it also holds the world model (V-JEPA 2 encoder and
predictor), which the demo never reads. The camera views the demo defaults to
(data/images/cam_high.jpg, cam_left_wrist.jpg) are part of the repo.

DIR defaults to the repo's data/ (where VAI_DATA_DIR points); pass the same folder to
demo-vla_jepa --data when it is somewhere else. data/ is git-ignored apart from a few
named small files, so nothing fetched here can be committed by accident.

The revisions are pinned to the ones the port was verified against. A rerun skips
files already up to date; a symlink left over from an earlier setup is replaced by the
file.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# (repo, revision, files, folder under the data root)
ASSETS = [
    (
        "lerobot/VLA-JEPA-LIBERO",
        "735d9f692981e286ade093b5046627eda876e5d0",
        ["model.safetensors", "policy_preprocessor_step_3_normalizer_processor.safetensors"],
        Path("ckpts", "vla_jepa", "lerobot", "LIBERO"),
    ),
    (
        "Qwen/Qwen3-VL-2B-Instruct",
        "89644892e4d85e24eaac8bacfd4f463576704203",
        ["tokenizer.json"],
        Path("tokenizers", "qwen3vl"),
    ),
]


def fetch(repo: str, revision: str, filename: str, folder: Path) -> Path:
    from huggingface_hub import hf_hub_download

    target = folder / filename
    if target.is_symlink():
        target.unlink()
    # local_dir: the file itself is written there (no cache symlink), through a partial
    # download under folder/.cache/huggingface, so an interrupted run resumes and a file
    # in place is complete. Its metadata also lets a rerun skip what is up to date.
    path = Path(
        hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=folder)
    )
    print(f"  {path}  ({path.stat().st_size / 2**20:,.1f} MiB)")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data",
        type=Path,
        default=REPO_ROOT / "data",
        help="data root (default: the repo's data/)",
    )
    args = parser.parse_args()

    try:
        import huggingface_hub  # noqa: F401
    except ImportError:
        print(
            "prepare-assets: needs huggingface_hub (pip install huggingface_hub)", file=sys.stderr
        )
        return 1

    data = args.data.resolve()
    for repo, revision, files, subdir in ASSETS:
        folder = data / subdir
        folder.mkdir(parents=True, exist_ok=True)
        print(f"{repo} @ {revision[:12]} -> {folder}")
        for filename in files:
            fetch(repo, revision, filename, folder)

    missing = [
        p
        for p in (data / "images" / "cam_high.jpg", data / "images" / "cam_left_wrist.jpg")
        if not p.is_file()
    ]
    for path in missing:
        print(f"note: {path} is missing; pass two image paths to demo-vla_jepa instead")
    return 0


if __name__ == "__main__":
    sys.exit(main())
