"""Copies an official CAM++ checkpoint into the safetensors file vAi loads.

    python campplus-weights-convertor.py --model zh_en-advanced
    python campplus-weights-convertor.py --model zh-cn

Reads data/ckpts/campplus/<model>/<official file> (a PyTorch state dict, loaded with
weights_only=True: tensors only, no pickled code) and writes model.safetensors next to it:
every tensor under its own name, in the state dict's order, FP32 as published, except the
BatchNorm counters (num_batches_tracked, training state). Nothing is fused, cast or
reordered here; the loader (campplus-weights.h) folds the BatchNorms.

The file is written here, not by safetensors.save_file (which sorts the tensors), so the
app's on-device twin (CampplusPt.kt) can make the same bytes: the header is compact JSON,
__metadata__ first (source, revision, sha256 of the official file, license), then each
tensor in order, padded with spaces to 8 bytes; the data back to back.

    zh_en-advanced  iic/speech_campplus_sv_zh_en_16k-common_advanced  campplus_cn_en_common.pt
    zh-cn           iic/speech_campplus_sv_zh-cn_16k-common            campplus_cn_common.bin

Both from ModelScope (Apache-2.0). Environment: torch, safetensors.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
FILES = {"zh_en-advanced": "campplus_cn_en_common.pt", "zh-cn": "campplus_cn_common.bin"}
SOURCES = {
    "zh_en-advanced": ("iic/speech_campplus_sv_zh_en_16k-common_advanced",
                       "73001f7ab0bbf7a18739f6e0a48bc1bc74f7a271"),
    "zh-cn": ("iic/speech_campplus_sv_zh-cn_16k-common", "013c18884dffb82846cf472dd06dd4a08d97e2cd"),
}


def write(path: Path, tensors: dict, metadata: dict) -> None:
    header = {"__metadata__": metadata}
    offset, blobs = 0, []
    for name, t in tensors.items():
        blob = t.numpy().astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [offset, offset + len(blob)]}
        offset += len(blob)
        blobs.append(blob)
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(FILES), required=True)
    args = parser.parse_args()
    folder = REPO / "data" / "ckpts" / "campplus" / args.model
    source = folder / FILES[args.model]
    state = torch.load(source, map_location="cpu", weights_only=True)
    out = {}
    for key, value in state.items():
        if key.endswith("num_batches_tracked"):
            continue
        if value.dtype != torch.float32:
            raise SystemExit(f"{key} is {value.dtype}, not float32")
        out[key] = value.contiguous()
    repo, revision = SOURCES[args.model]
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    write(folder / "model.safetensors", out,
          {"source": f"{repo} {FILES[args.model]}", "revision": revision, "sha256": sha, "license": "Apache-2.0"})
    print(f"{len(out)} tensors, {sum(v.numel() for v in out.values())} values -> {folder}/model.safetensors")


if __name__ == "__main__":
    main()
