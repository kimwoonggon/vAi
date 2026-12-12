#!/usr/bin/env python3
# =============================================================================
#   Written by   (contributor)
#   Task         The official SimSwap checkpoints as safetensors, for vAi:
#                  people/latest_net_G.pth      -> <out>/generator/model.safetensors
#                  arcface_checkpoint.tar       -> <out>/netarc/model.safetensors
#                and insightface's detector:
#                  scrfd_10g_bnkps.onnx         -> <scrfd-out>/model.safetensors
#                  convert-checkpoint.py [--src data/ckpts/faceswap/downloads/simswap]
#                                        [--out data/ckpts/faceswap/simswap]
#                                        [--scrfd .../downloads/insightface/antelopev2/scrfd_10g_bnkps.onnx]
#                                        [--scrfd-out data/ckpts/faceswap/insightface/scrfd]
#                Both come from SimSwap's release 1.0 (github.com/neuralchen/SimSwap,
#                checkpoints.zip and arcface_checkpoint.tar; CC BY-NC 4.0).
#   Notes        torch.load(weights_only=True) only: latest_net_G.pth is a state dict;
#                arcface_checkpoint.tar pickles the whole module, which loads with
#                only its classes allow-listed (faceswap-reference.py's load_netarc),
#                and its state dict is kept. Keys are SimSwap's own. Values are
#                copied bit for bit, FP32 in and FP32 out: no cast, no folding, no
#                quantization. BatchNorm's num_batches_tracked (training only) is
#                dropped. Each file's tensors are checked against the source
#                after writing.
#                SCRFD: insightface v0.7's antelopev2.zip (non-commercial research
#                only). The ONNX graph has its BatchNorms folded and names most
#                initializers by number, so the 58 convolutions are written in graph
#                order as conv<i>.weight / conv<i>.bias and the head's three scales
#                as scale<j> [1]; scrfd-reference.py's ScrfdTorch and the vAi loader
#                index them the same way. Values bit for bit, FP32.
# =============================================================================

import argparse
import hashlib
import importlib.util
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def reference_module():
    spec = importlib.util.spec_from_file_location(
        "faceswap_reference", HERE / "faceswap-reference.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(sd, src, out):
    sd = {k: v.contiguous() for k, v in sd.items() if not k.endswith("num_batches_tracked")}
    assert all(v.dtype == torch.float32 for v in sd.values()), "expected FP32 only"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "model.safetensors"
    save_file(sd, str(path), metadata={"source": src.name, "source_sha256": sha256(src)})
    back = load_file(str(path))
    assert back.keys() == sd.keys() and all(torch.equal(back[k], sd[k]) for k in sd)
    n = sum(v.numel() for v in sd.values())
    print(f"{path}: {len(sd)} tensors, {n / 1e6:.2f}M values, identical to {src.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=REPO / "data/ckpts/faceswap/downloads/simswap")
    ap.add_argument("--out", type=Path, default=REPO / "data/ckpts/faceswap/simswap")
    ap.add_argument(
        "--scrfd",
        type=Path,
        default=REPO / "data/ckpts/faceswap/downloads/insightface/antelopev2/scrfd_10g_bnkps.onnx",
    )
    ap.add_argument(
        "--scrfd-out", type=Path, default=REPO / "data/ckpts/faceswap/insightface/scrfd"
    )
    a = ap.parse_args()

    g = a.src / "people/latest_net_G.pth"
    write(torch.load(g, map_location="cpu", weights_only=True), g, a.out / "generator")

    arc = a.src / "arcface_checkpoint.tar"
    write(reference_module().load_netarc(arc).state_dict(), arc, a.out / "netarc")

    import onnx
    from onnx import numpy_helper

    init = {t.name: numpy_helper.to_array(t) for t in onnx.load(str(a.scrfd)).graph.initializer}
    sd, convs, scales = {}, 0, 0
    for n in onnx.load(str(a.scrfd)).graph.node:
        if n.op_type == "Conv":
            sd[f"conv{convs}.weight"] = torch.from_numpy(init[n.input[1]].copy())
            sd[f"conv{convs}.bias"] = torch.from_numpy(init[n.input[2]].copy())
            convs += 1
        elif n.op_type == "Mul":
            sd[f"scale{scales}"] = torch.from_numpy(init[n.input[1]].reshape(1).copy())
            scales += 1
    assert convs == 58 and scales == 3
    write(sd, a.scrfd, a.scrfd_out)


if __name__ == "__main__":
    main()
