"""Copies an official CAM++ checkpoint into the safetensors file vAi loads.

    python campplus-weights-convertor.py --model zh_en-advanced
    python campplus-weights-convertor.py --model zh-cn

Reads data/ckpts/campplus/<model>/<official file> (a PyTorch state dict, loaded with
weights_only=True: tensors only, no pickled code) and writes model.safetensors next to it:
every tensor under its own name, FP32 as published, except the BatchNorm counters
(num_batches_tracked, training state). Nothing is fused, cast or reordered here; the
loader (campplus-weights.h) folds the BatchNorms.

    zh_en-advanced  iic/speech_campplus_sv_zh_en_16k-common_advanced  campplus_cn_en_common.pt
    zh-cn           iic/speech_campplus_sv_zh-cn_16k-common            campplus_cn_common.bin

Both from ModelScope (Apache-2.0). Environment: torch, safetensors.
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[3]
FILES = {"zh_en-advanced": "campplus_cn_en_common.pt", "zh-cn": "campplus_cn_common.bin"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(FILES), required=True)
    args = parser.parse_args()
    folder = REPO / "data" / "ckpts" / "campplus" / args.model
    state = torch.load(folder / FILES[args.model], map_location="cpu", weights_only=True)
    out = {}
    for key, value in state.items():
        if key.endswith("num_batches_tracked"):
            continue
        if value.dtype != torch.float32:
            raise SystemExit(f"{key} is {value.dtype}, not float32")
        out[key] = value.contiguous()
    save_file(out, str(folder / "model.safetensors"))
    print(f"{len(out)} tensors, {sum(v.numel() for v in out.values())} values -> {folder}/model.safetensors")


if __name__ == "__main__":
    main()
