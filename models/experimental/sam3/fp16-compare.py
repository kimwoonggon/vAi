"""Is a third-party 16-bit SAM 3 / SAM 3.1 checkpoint a plain cast of the official FP32 weights?

    python fp16-compare.py --repo Comfy-Org/sam3.1 --file checkpoints/sam3.1_multiplex_fp16.safetensors
        [--revision REV] [--official data/ckpts/sam3/facebook-sam3.1/model.safetensors] [--out report.json]

The official side is a local FP32 safetensors under Sam3Model's names: prepare-assets.py's remap of
facebook/sam3.1 (default) or facebook/sam3's model.safetensors. The candidate may use Sam3Model's
names (with or without the detector_model. prefix) or the original checkpoint's (detector.*), which
convert-checkpoint.py's table renames. Each detector tensor of the candidate is compared with the
official FP32 tensor cast to the candidate's dtype (round to nearest even, torch's .to()); a plain
cast is bit-identical everywhere. Reports the file's sha256, revision and licence, the key coverage,
and per module the count of differing tensors and the max |difference|.

An experiment only: the port's FP16 mode casts the official FP32 weights itself and never reads a
third-party file.
"""

import argparse
import collections
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, model_info
from safetensors import safe_open

PREFIX = "detector_model."


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def load_candidate(path):
    """The candidate's detector tensors under Sam3Model's prefixed names, and its dtypes."""
    with safe_open(path, "pt") as f:
        raw = {k: f.get_tensor(k) for k in f.keys()}
    dtypes = collections.Counter(str(v.dtype) for v in raw.values())
    if any(k.startswith(("detector.", "sam3_model.")) for k in raw):   # the original naming
        sys.dont_write_bytecode = True   # no __pycache__ next to the sources
        spec = importlib.util.spec_from_file_location("convert", Path(__file__).with_name("convert-checkpoint.py"))
        convert = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(convert)
        dtype = collections.Counter(v.dtype for k, v in raw.items() if k.startswith("detector.")).most_common(1)[0][0]
        state, _, _ = convert.convert({k: v for k, v in raw.items() if v.is_floating_point()}, dtype)
        return state, dtypes, "original (detector.*), renamed by convert-checkpoint.py"
    if any(k.startswith(PREFIX) for k in raw):
        return {k: v for k, v in raw.items() if k.startswith(PREFIX)}, dtypes, "Sam3Model (detector_model.*)"
    return {PREFIX + k: v for k, v in raw.items()}, dtypes, "Sam3Model, unprefixed"


def module(key):
    k = re.sub(r"\.layers\.\d+\.", ".layers.*.", key[len(PREFIX):])
    parts = k.split(".")
    return ".".join(parts[:3] if parts[0] in ("vision_encoder", "text_encoder") else parts[:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--official", type=Path,
                    default=Path(__file__).resolve().parents[3] / "data/ckpts/sam3/facebook-sam3.1/model.safetensors")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    info = model_info(a.repo, revision=a.revision, files_metadata=True)
    path = hf_hub_download(a.repo, a.file, revision=info.sha)
    card = info.card_data.to_dict() if info.card_data else {}
    report = dict(
        repo=a.repo,
        file=a.file,
        revision=info.sha,
        sha256=sha256(path),
        bytes=Path(path).stat().st_size,
        card_license=card.get("license"),
        card_license_name=card.get("license_name"),
        card_base_model=card.get("base_model"),
        official=str(a.official),
    )
    official_meta = a.official.with_name("convert.json")
    if official_meta.is_file():
        report["official_converted_from"] = json.loads(official_meta.read_text())

    cand, dtypes, naming = load_candidate(path)
    report.update(candidate_dtypes=dict(dtypes), candidate_naming=naming)

    mods = collections.OrderedDict()
    with safe_open(a.official, "pt") as f32:
        k32 = {k for k in f32.keys() if k.startswith(PREFIX)}
        common = sorted(k32 & cand.keys())
        identical = 0
        for k in common:
            c = cand[k]
            ref = f32.get_tensor(k)
            m = mods.setdefault(module(k), dict(tensors=0, identical=0, max_abs=0.0, max_ulp_elems=0))
            m["tensors"] += 1
            if c.shape != ref.shape:
                m.setdefault("shape_mismatch", []).append(k)
                continue
            cast = ref.to(c.dtype)
            neq = (c.view(torch.int16) != cast.view(torch.int16)).sum().item() if c.element_size() == 2 else int(
                not torch.equal(c, cast))
            if neq == 0:
                m["identical"] += 1
                identical += 1
            else:
                m["max_ulp_elems"] = max(m["max_ulp_elems"], neq)
                m["max_abs"] = max(m["max_abs"], (c.float() - cast.float()).abs().max().item())   # vs the cast
        report.update(
            tensors_candidate=len(cand),
            tensors_official=len(k32),
            common=len(common),
            candidate_only=sorted(cand.keys() - k32)[:20],
            official_only=sorted(k32 - cand.keys())[:20],
            bit_identical_to_cast=identical,
            differing=len(common) - identical,
            plain_cast=identical == len(common) and len(common) > 0,
            modules=mods,
        )
    text = json.dumps(report, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
