"""Fetches and converts what demo-evo1 reads, into the repository's data/ folder.

    pip install torch safetensors huggingface_hub
    python models/experimental/evo1/prepare-assets.py [--data DIR] [--skip-weights]

Works the same on Linux, macOS and Windows. What it writes, as plain files (no symlinks):

    data/ckpts/evo1/mint/LIBERO/model.safetensors   the official checkpoint, converted
    data/ckpts/evo1/mint/LIBERO/config.json
    data/ckpts/evo1/mint/LIBERO/norm_stats.json
    data/tokenizers/internvl3/tokenizer.json        InternVL3-1B's tokenizer (Apache-2.0)

  - MINT-SJTU/Evo1_LIBERO holds a DeepSpeed mp_rank_00_model_states.pt (~1.5 GB of BF16
    tensors). mint-weights-convertor.py's convert() opens it with
    torch.load(weights_only=True) and saves the module's tensors to model.safetensors.
    The Hugging Face repo carries no license card: check the terms with the authors
    before redistributing the weights or anything derived from them.
  - The downloads go through the Hugging Face cache (HF_HOME, ~/.cache/huggingface by
    default); set HF_HUB_OFFLINE=1 to reuse it without the network.
  - Both repos are pinned to the commits the port was verified with; --revision main
    and --tokenizer-revision main take the latest.

data/ is git-ignored except for a few sample images, so the weights cannot be committed.
demo-evo1 finds the files under the repository's data/ (VAI_DATA_DIR, set when CMake
configures); for another --data, point the demo at them with --ckpt and --tokenizer.
"""

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

EVO1_REPO = "MINT-SJTU/Evo1_LIBERO"
EVO1_REVISION = "3ddc6c9cafc57d5e678d0c7c2129060066feaaf3"
TOKENIZER_REPO = "OpenGVLab/InternVL3-1B"
TOKENIZER_REVISION = "4415a3b810e636d11dfa86b0e9ba40bb00535aa8"


def load_convertor():
    """mint-weights-convertor.py as a module (its name has dashes), leaving no __pycache__."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(
        "mint_weights_convertor", HERE / "mint-weights-convertor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def copy_file(src: Path, dst: Path) -> None:
    """A real copy: the cache's entries can be symlinks, and an old dst may be one too."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    shutil.copyfile(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data", help="default: the repository's data/"
    )
    parser.add_argument("--repo", default=EVO1_REPO)
    parser.add_argument("--revision", default=EVO1_REVISION)
    parser.add_argument("--tokenizer-repo", default=TOKENIZER_REPO)
    parser.add_argument("--tokenizer-revision", default=TOKENIZER_REVISION)
    parser.add_argument("--skip-weights", action="store_true", help="the tokenizer only")
    parser.add_argument(
        "--force", action="store_true", help="convert again over an existing model.safetensors"
    )
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    tokenizer = args.data / "tokenizers" / "internvl3" / "tokenizer.json"
    src = hf_hub_download(args.tokenizer_repo, "tokenizer.json", revision=args.tokenizer_revision)
    copy_file(Path(src), tokenizer)
    print(f"tokenizer: {tokenizer}")

    if args.skip_weights:
        return
    convertor = load_convertor()
    out = args.data / "ckpts" / "evo1" / "mint" / convertor.variant_of(args.repo)
    if (out / "model.safetensors").is_file() and not args.force:
        print(f"weights: {out / 'model.safetensors'} exists (--force converts again)")
        return
    convertor.convert(convertor.download(args.repo, args.revision), out)


if __name__ == "__main__":
    main()
