"""SimSwap 224 conformance: the vAi port of SimSwap's netArc and generator against the original
networks in PyTorch, vAi / EVA only.

    python models/experimental/faceswap/conformance.py static
    python models/experimental/faceswap/conformance.py reference --ref-python <venv>/bin/python
    python models/experimental/faceswap/conformance.py parity
    python models/experimental/faceswap/conformance.py stamp-check --rev HEAD

reference runs simswap-reference.py (torch 2.15.0, onnxruntime 1.32.0 for the detector,
opencv; see its docstring) in FP32 on the CPU from the official checkpoints of SimSwap's
release 1.0 (people/latest_net_G.pth, arcface_checkpoint.tar) and insightface's SCRFD-10G,
under data/ckpts/faceswap/downloads. Each golden is one source face and one target face,
found and aligned by the reference pipeline (faceswap-reference.py), and holds the two aligned
crops, every netArc stage, the identity, every generator stage and the swapped face; --floor
adds floor.json (FP32 against FP64, FP16 on MPS against FP32), which set verify.h's limits on
cal-a and cal-b only. The photos: the three samples of github.com/kimwoonggon/vivefaceswap
(src.png, tgt.png, team.jpg: nine faces), under data/ckpts/faceswap/samples.

  cal-a      source src.png, target tgt.png                      (calibration)
  cal-b      source tgt.png, target team.jpg's largest face       (calibration)
  heldout-a  source team.jpg's largest face, target src.png
  heldout-b  source src.png, target team.jpg's sixth face (26 px between the eyes)
  heldout-c  source tgt.png, target src.png turned 90 degrees (found on the turned photo)

SCRFD-10G (insightface antelopev2, non-commercial research only) has its own goldens from
scrfd-reference.py (ONNX Runtime 1.32.0, FP32, CPU): every backbone, neck and head stage of
one blob, the blob's detections, and detect_robust on the whole photo; each golden keeps the
photo as OpenCV decoded it (photo.png). demo-faceswap --detect --verify checks them.

  scrfd-cal-a      team.jpg, nine faces                              (calibration)
  scrfd-cal-b      tgt.png, the blob of the photo turned 90 degrees   (calibration)
  scrfd-heldout-a  src.png, the blob of the photo on a padded canvas
  scrfd-heldout-b  src.png turned 90 degrees: found at turn 270 only
  scrfd-heldout-c  tgt.png, padded canvas

e2e-team is the whole pipeline: faceswap-reference.py swapping src.png's face into team.jpg's
nine, against demo-faceswap --photo (verify.h END TO END).

parity runs demo-faceswap --verify on every golden in FP16 (weights cast at load time, FP16
activations) and FP32, the must-fail mutations (demo-faceswap --perturb: AdaIN without its
+ 1, the generator's first conv zero-padded instead of reflected, netArc's first PReLU as a
ReLU), a corrupted golden in both precisions, and the determinism and device checks.

Two hooks of the shared checker are VLA-shaped (the corrupted golden edits actions*, the
raw-run determinism reads an action chunk); this file swaps in SimSwap's equivalents without
changing the shared module: the corrupted golden scales the swapped face, and the raw run
(the cal-a crops, FP16) is compared through the identity's and the face's checksums.
See python/tests/model_conformance.py. SimSwap is CC BY-NC 4.0.
"""

import json
import re
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
import model_conformance  # noqa: E402
from model_conformance import main  # noqa: E402

SAMPLES = "{repo}/data/ckpts/faceswap/samples/"

# name: simswap-reference.py arguments past --out
GOLDENS = {
    "cal-a": ["--source", SAMPLES + "src.png", "--target", SAMPLES + "tgt.png"],
    "cal-b": [
        "--source",
        SAMPLES + "tgt.png",
        "--target",
        SAMPLES + "team.jpg",
        "--target-face",
        "0",
    ],
    "heldout-a": ["--source", SAMPLES + "team.jpg", "--target", SAMPLES + "src.png"],
    "heldout-b": [
        "--source",
        SAMPLES + "src.png",
        "--target",
        SAMPLES + "team.jpg",
        "--target-face",
        "5",
    ],
    "heldout-c": [
        "--source",
        SAMPLES + "tgt.png",
        "--target",
        SAMPLES + "src.png",
        "--rotate",
        "90",
    ],
}

SCRFD = {
    "scrfd-cal-a": ["--image", SAMPLES + "team.jpg"],
    "scrfd-cal-b": ["--image", SAMPLES + "tgt.png", "--turn", "1"],
    "scrfd-heldout-a": ["--image", SAMPLES + "src.png", "--pad"],
    "scrfd-heldout-b": ["--image", SAMPLES + "src.png", "--rotate-photo", "90"],
    "scrfd-heldout-c": ["--image", SAMPLES + "tgt.png", "--pad"],
}

MUTATIONS = {
    "heldout-a": ["no-plus1", "zero-pad", "prelu-relu"],
    "scrfd-heldout-a": ["no-scale", "swap-anchor", "no-shortcut"],
}

E2E_ARGS = [
    "--photo",
    "--source",
    "data/ckpts/faceswap/samples/src.png",
    "--target",
    "data/ckpts/faceswap/samples/team.jpg",
]


def _ref(name):
    return {
        "name": name,
        "script": "simswap-reference.py",
        "args": ["--out", "{out}", "--floor", *GOLDENS[name]],
    }


def _scrfd_ref(name):
    return {
        "name": name,
        "script": "scrfd-reference.py",
        "args": ["--out", "{out}", "--floor", *SCRFD[name]],
    }


def _cases(golden, mutations=(), mode=()):
    mode = list(mode)
    out = [
        {"name": f"{golden} FP16", "golden": golden, "args": mode + ["--fp16"]},
        {"name": f"{golden} FP32", "golden": golden, "args": mode + ["--fp32"]},
    ]
    for m in mutations:
        for precision, flag in (("FP16", ["--fp16"]), ("FP32", ["--fp32"])):
            out.append(
                {
                    "name": f"{golden} mutation {m} {precision} (must fail)",
                    "golden": golden,
                    "args": mode + flag + ["--perturb", m],
                    "expect": "fail",
                }
            )
    return out


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a golden whose swapped face is (1 + delta) times the reference: a relative L2
    error of delta, over the FP16 limits as well as the FP32 ones. --verify must fail in either
    precision."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    f = dst / "reference.safetensors"
    raw = bytearray(f.read_bytes())
    n = struct.unpack_from("<Q", raw, 0)[0]
    meta = json.loads(raw[8 : 8 + n])["gen.out"]
    if meta["dtype"] != "F32":
        raise RuntimeError(f"{f}: gen.out is {meta['dtype']}, not F32")
    begin, end = meta["data_offsets"]
    for at in range(8 + n + begin, 8 + n + end, 4):
        struct.pack_into("<f", raw, at, struct.unpack_from("<f", raw, at)[0] * (1.0 + delta))
    f.write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's identity and face checksums, for the determinism check; nothing if the
    face is not finite."""
    if "swapped face finite: yes" not in text:
        return []
    m = re.search(r"identity checksum ([0-9a-f]+), swapped face checksum ([0-9a-f]+)", text)
    return [f"identity {m.group(1)}", f"swapped face {m.group(2)}"] if m else []


model_conformance._corrupt_copy = _corrupt_copy
model_conformance._chunk = _chunk

CORRUPT = "cal-b"

CONFIG = {
    "model": "faceswap",
    "title": "Face swap: SimSwap 224 (netArc + generator), SCRFD-10G, the photo pipeline",
    "depends": ["models/experimental/faceswap", "vai", "external/eva"],
    "allowed_subdirs": ["groups"],
    "targets": ["demo-faceswap", "test-faceswap-processing"],
    "demo": "demo-faceswap",
    # The determinism / finiteness run on raw input: the cal-a crops, the real weights, FP32
    # (what the face swap runs).
    "raw_args": ["--fp32"],
    "corrupt_golden": CORRUPT,
    "corrupt_args": ["--fp32"],  # the FP16 one is a case below
    "references": [_ref(name) for name in GOLDENS]
    + [_scrfd_ref(name) for name in SCRFD]
    + [
        {
            "name": "e2e-team",
            "script": "faceswap-reference.py",
            "args": [
                "--source",
                SAMPLES + "src.png",
                "--target",
                SAMPLES + "team.jpg",
                "--out",
                "{out}/swapped.png",
                "--weights",
                "{repo}/data/ckpts/faceswap/downloads",
                "--golden",
            ],
        }
    ],
    "cases": sum((_cases(name, MUTATIONS.get(name, ())) for name in GOLDENS), [])
    + sum((_cases(name, MUTATIONS.get(name, ()), ["--detect"]) for name in SCRFD), [])
    + _cases("e2e-team", ["wrong-identity"], E2E_ARGS)
    + [
        {
            # parity() writes this copy before it runs any case
            "name": f"corrupted golden {CORRUPT}, swapped face x1.25, FP16 (must fail)",
            "golden": f"_corrupt-{CORRUPT}",
            "args": ["--fp16"],
            "expect": "fail",
        }
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
