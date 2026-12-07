"""Lays out SAM 3.1's / SAM 3's assets under data/ (git-ignored) from Hugging Face.

    python prepare-assets.py [--variant sam3.1|sam3|tiny|all] [--data ../../../data]

  data/ckpts/sam3/facebook-sam3.1/    model.safetensors (FP32, the image detector's tensors
                                      remapped from sam3.1_multiplex.pt), config.json,
                                      processor + tokenizer files, LICENSE, convert.json
  data/ckpts/sam3/facebook-sam3/      model.safetensors (FP32, 3.4 GB, as published),
                                      config.json, LICENSE
  data/ckpts/sam3/tiny-random-sam3/   model.safetensors, config.json (random weights)
  data/tokenizers/sam3/tokenizer.json CLIP's BPE tokenizer

facebook/sam3.1 and facebook/sam3 are gated (SAM License, manual approval): accept the terms on
their Hugging Face pages, then `hf auth login` with that account.

sam3.1 is published only as the original sam3.1_multiplex.pt (detector + video tracker), which
transformers cannot read. convert-checkpoint.py opens it with torch.load(weights_only=True) - no
pickled code runs - and writes the detector's FP32 tensors, unchanged in value, under Sam3Model's
names; demo-sam3 casts them to FP16 at load time. The result stays on this machine: it is never
committed or redistributed. Revisions are pinned so the goldens and the port read the same tensors.
"""

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

from huggingface_hub import get_token, hf_hub_download

SAM31 = ("facebook/sam3.1", "daa63191845a41281374e725f4c9e51c7a824460", "facebook-sam3.1")
SAM3 = ("facebook/sam3", "3c879f39826c281e95690f02c7821c4de09afae7", "facebook-sam3")
TINY = ("tiny-random/sam3", "718472c9de166b6fa52b5d8119b14722ebbbc3d1", "tiny-random-sam3")

PROCESSOR_FILES = [
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]


def copy(src, target):
    if not target.exists() or target.stat().st_size != src.stat().st_size:
        shutil.copyfile(src, target)


def fetch(repo, rev, folder, data, files):
    dst = data / "ckpts" / "sam3" / folder
    dst.mkdir(parents=True, exist_ok=True)
    for name in files:
        copy(Path(hf_hub_download(repo, name, revision=rev)), dst / name)
        print(f"{repo}@{rev[:8]}/{name} -> {dst / name}")
    return dst


def need_token(repo):
    if get_token() is None:
        raise SystemExit(
            f"{repo} is gated: accept the SAM License at https://huggingface.co/{repo}, "
            "then run `hf auth login` and rerun this script."
        )


def prepare_sam31(data):
    repo, rev, folder = SAM31
    need_token(repo)
    dst = fetch(repo, rev, folder, data, ["config.json", "LICENSE"] + PROCESSOR_FILES)
    manifest = dst / "convert.json"
    if (dst / "model.safetensors").exists() and manifest.exists():
        if "interactive_head" in json.loads(manifest.read_text()):
            print(f"{dst / 'model.safetensors'} exists (delete it to convert again)")
            return
        print(f"{dst / 'model.safetensors'} predates the interactive head: converting again")
    src = hf_hub_download(repo, "sam3.1_multiplex.pt", revision=rev)
    sys.dont_write_bytecode = True   # no __pycache__ next to the sources
    spec = importlib.util.spec_from_file_location("convert", Path(__file__).with_name("convert-checkpoint.py"))
    convert = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(convert)
    sys.argv = ["convert-checkpoint.py", "--src", src, "--out", str(dst)]
    try:
        convert.main()
    except SystemExit as e:
        if e.code not in (0, None):
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="all", choices=["sam3.1", "sam3", "tiny", "all"])
    ap.add_argument("--data", type=Path, default=Path(__file__).resolve().parents[3] / "data")
    a = ap.parse_args()

    tok = a.data / "tokenizers" / "sam3"
    tok.mkdir(parents=True, exist_ok=True)
    # The same CLIP tokenizer in every repo (byte-identical); tiny-random's needs no login.
    copy(Path(hf_hub_download(TINY[0], "tokenizer.json", revision=TINY[1])), tok / "tokenizer.json")
    print(f"tokenizer.json -> {tok}")

    if a.variant in ("tiny", "all"):
        fetch(*TINY, a.data, ["model.safetensors", "config.json"])
    if a.variant in ("sam3.1", "all"):
        prepare_sam31(a.data)
    if a.variant in ("sam3", "all"):
        need_token(SAM3[0])
        fetch(*SAM3, a.data, ["model.safetensors", "config.json", "LICENSE"])


if __name__ == "__main__":
    main()
