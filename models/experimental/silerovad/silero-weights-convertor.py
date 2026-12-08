"""Silero VAD: the official ONNX model's 16 kHz weights as a safetensors checkpoint for vAi.

    python silero-weights-convertor.py <silero_vad.onnx> [--out data/ckpts/silerovad/silero]

The input is snakers4/silero-vad (MIT) src/silero_vad/data/silero_vad.onnx at revision
1e261b036686cd0017d500ee96acd1c4ba572a9d, SHA-256
1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3; any other file is refused.
The ONNX graph branches on the sample rate (If on sr == 16000); its 16 kHz branch holds the
weights as Constant nodes, which are copied out unchanged, FP32, under their PyTorch names:

    stft.forward_basis_buffer          [258, 1, 256]  the STFT as a convolution: 129 real rows,
                                                      then 129 imaginary rows (Hann window)
    encoder.{0..3}.reparam_conv.weight [Co, Ci, 3], .bias [Co]
    decoder.rnn.weight_ih / weight_hh  [512, 128]     PyTorch's LSTMCell, gates i, f, g, o
    decoder.rnn.bias_ih / bias_hh      [512]
    decoder.decoder.2.weight           [1, 128, 1], .bias [1]

Needs numpy and onnx (Apache-2.0). Writes model.safetensors with the plain format (8-byte
header length, JSON header, little-endian data), so the safetensors package is not needed.
The weights are never committed: data/ is git-ignored.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
REVISION = "1e261b036686cd0017d500ee96acd1c4ba572a9d"
PREFIX = "If_0_then_branch__Inline_0__"

SHAPES = {
    "stft.forward_basis_buffer": (258, 1, 256),
    "encoder.0.reparam_conv.weight": (128, 129, 3),
    "encoder.0.reparam_conv.bias": (128,),
    "encoder.1.reparam_conv.weight": (64, 128, 3),
    "encoder.1.reparam_conv.bias": (64,),
    "encoder.2.reparam_conv.weight": (64, 64, 3),
    "encoder.2.reparam_conv.bias": (64,),
    "encoder.3.reparam_conv.weight": (128, 64, 3),
    "encoder.3.reparam_conv.bias": (128,),
    "decoder.rnn.weight_ih": (512, 128),
    "decoder.rnn.weight_hh": (512, 128),
    "decoder.rnn.bias_ih": (512,),
    "decoder.rnn.bias_hh": (512,),
    "decoder.decoder.2.weight": (1, 128, 1),
    "decoder.decoder.2.bias": (1,),
}


def branch_16k(model):
    """The subgraph the official model runs when sr == 16000."""
    head = model.graph.node
    if not (
        head[0].op_type == "Constant" and head[1].op_type == "Equal" and head[2].op_type == "If"
    ):
        raise RuntimeError("unexpected graph: no If on the sample rate")
    if int(numpy_helper.to_array(head[0].attribute[0].t)) != 16000:
        raise RuntimeError("unexpected graph: the If does not test sr == 16000")
    return {a.name: a.g for a in head[2].attribute}["then_branch"]


def extract(path):
    model = onnx.load(str(path))
    weights = {}
    for node in branch_16k(model).node:
        if node.op_type != "Constant" or not node.output[0].startswith(PREFIX):
            continue
        name = node.output[0][len(PREFIX) :]
        if name in SHAPES:
            weights[name] = numpy_helper.to_array(node.attribute[0].t).astype(np.float32)
    missing = sorted(set(SHAPES) - set(weights))
    if missing:
        raise RuntimeError(f"not in the 16 kHz branch: {missing}")
    for name, shape in SHAPES.items():
        if weights[name].shape != shape:
            raise RuntimeError(f"{name}: shape {weights[name].shape}, expected {shape}")
    return weights


def write_safetensors(path, tensors, metadata):
    header, offset, blobs = {"__metadata__": metadata}, 0, []
    for name, array in tensors.items():
        raw = np.ascontiguousarray(array, dtype="<f4").tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(array.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        blobs.append(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(blobs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("onnx", type=Path)
    repo = Path(__file__).resolve().parents[3]
    ap.add_argument("--out", type=Path, default=repo / "data" / "ckpts" / "silerovad" / "silero")
    a = ap.parse_args()

    digest = hashlib.sha256(a.onnx.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"{a.onnx}: SHA-256 {digest}, not the official model at {REVISION} ({SHA256})")
    weights = extract(a.onnx)
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / "model.safetensors"
    write_safetensors(
        out,
        weights,
        {
            "source": "snakers4/silero-vad silero_vad.onnx",
            "revision": REVISION,
            "sha256": SHA256,
            "license": "MIT",
        },
    )
    count = sum(w.size for w in weights.values())
    print(f"{len(weights)} tensors, {count} values -> {out}")


if __name__ == "__main__":
    main()
