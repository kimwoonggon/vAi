"""Silero VAD conformance: the vAi port against the official silero_vad.onnx run by onnxruntime,
vAi / EVA only.

    python models/experimental/silerovad/conformance.py static
    python models/experimental/silerovad/conformance.py reference --ref-python <venv>/bin/python \
        --official <folder holding silero_vad.onnx>
    python models/experimental/silerovad/conformance.py parity
    python models/experimental/silerovad/conformance.py stamp-check --rev HEAD

reference runs silero-reference.py (onnxruntime 1.32.0, onnx 1.23.2, numpy; see its docstring) in
FP32 on the CPU with the official model (snakers4/silero-vad, MIT, revision
1e261b036686cd0017d500ee96acd1c4ba572a9d, SHA-256 checked): the goldens of record. Each golden
is one clip: the samples, every frame's STFT magnitude, encoder output, LSTM state and speech
probability, the segments, and the reference's own error on that clip. Clips made with macOS
`say` differ slightly from one macOS to another; a golden keeps its clip.wav, so a rerun of
reference makes new goldens, not the same ones.

parity runs demo-silerovad --verify on every held-out golden in FP32 through the streaming API
(10 ms pushes, one 32 ms frame per vAi submission), the must-fail mutations
(demo-silerovad --perturb), a corrupted golden, the determinism and device checks, and the CPU
fallback (cpu-net.h, --cpu) on every held-out golden. The limits are verify.h's: 2x
onnxruntime's own FP32 error (the golden against the same network in numpy FP64), measured
with silero-reference.py --floor on the calibration clips cal-en and cal-ko only, which no
conformance case reads; per clip a limit is raised to 2x that clip's own reference error where
that is larger (verify.h says why). The held-out clips: English and Korean speech with pauses,
a 14.6 s Korean read that the 12 s cap must cut, pink / white noise, synthetic music,
digital silence and dither, speech in pink noise at 5 and 10 dB SNR.

FP16 is not part of the conformance: the network is 0.68 M multiply-adds per frame, so FP16
buys nothing in time (a frame's cost is the submission, not the math; FP16 measured no faster
than FP32), and it does not hold: the FP16 twin itself moves a segment of cal-ko, and vAi FP16 is over the FP16
state limit on heldout-silence. demo-silerovad --fp16 stays as the experiment that shows it.

Two hooks of the shared checker are VLA-shaped (the corrupted golden edits actions*, the raw-run
determinism reads an action chunk); this file swaps in Silero VAD's equivalents without changing
the shared module: the corrupted golden scales every probability by 1.25, and the raw run's
result is its probability table and segments (finite, and the same bits twice).
See python/tests/model_conformance.py.
"""

import hashlib
import json
import re
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
import model_conformance  # noqa: E402
from model_conformance import main  # noqa: E402

GOLDEN_DIR = "{repo}/data/verify/conformance/silerovad/"
CALIBRATION = ["cal-en", "cal-ko"]  # verify.h's limits come from these; no case reads them
HELD_OUT = [
    "heldout-en",
    "heldout-ko",
    "heldout-long",
    "heldout-noise",
    "heldout-music",
    "heldout-silence",
    "heldout-mix",
]

# Must fail: the STFT's right pad as zeros (moves the last of the four STFT columns); the LSTM's
# gate rows in ONNX's order; frames without the previous 64 samples; the LSTM state cleared each
# frame; segments started without their 224 ms pre-roll (only the segments move).
MUTATIONS = ["no-reflect", "gate-order", "no-context", "state-reset", "no-preroll"]
MUTATION_GOLDEN = "heldout-en"


def _ref(name):
    return {
        "name": name,
        "script": "silero-reference.py",
        "args": ["--clip", name, "--model", "{official}/silero_vad.onnx", "--out", "{out}"]
        + (["--floor"] if name in CALIBRATION else []),
    }


def _cases():
    out = [{"name": f"{name} FP32", "golden": name, "args": []} for name in HELD_OUT]
    for m in MUTATIONS:
        out.append(
            {
                "name": f"{MUTATION_GOLDEN} mutation {m} FP32 (must fail)",
                "golden": MUTATION_GOLDEN,
                "args": ["--perturb", m],
                "expect": "fail",
            }
        )
    return out


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a golden whose probabilities are (1 + delta) times the reference: far over the
    limit, with the stages unchanged. --verify must fail on it."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    f = dst / "reference.safetensors"
    raw = bytearray(f.read_bytes())
    n = struct.unpack_from("<Q", raw, 0)[0]
    meta = json.loads(raw[8 : 8 + n])["prob"]
    if meta["dtype"] != "F32":
        raise RuntimeError(f"{f}: prob is {meta['dtype']}, not F32")
    begin, end = meta["data_offsets"]
    for at in range(8 + n + begin, 8 + n + end, 4):
        struct.pack_into("<f", raw, at, struct.unpack_from("<f", raw, at)[0] * (1.0 + delta))
    f.write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's result: a digest of its probability table, and its segments."""
    m = re.search(
        r"=== Probabilities \((\d+) frames.*?===\n(.*?)\n\n=== Segments.*?===\n(.*?)\n\n",
        text,
        flags=re.S,
    )
    if not m:
        return []
    return [
        f"frames {m.group(1)}",
        "probabilities sha256 " + hashlib.sha256(m.group(2).encode()).hexdigest(),
        *[line.strip() for line in m.group(3).splitlines()],
    ]


model_conformance._corrupt_copy = _corrupt_copy
model_conformance._chunk = _chunk

CORRUPT = "heldout-ko"

CONFIG = {
    "model": "silerovad",
    "title": "Silero VAD",
    "depends": ["models/experimental/silerovad", "vai", "external/eva"],
    "allowed_subdirs": [],
    "targets": ["demo-silerovad"],
    "demo": "demo-silerovad",
    # The determinism / finiteness run on raw input: the repo's jfk.wav, streaming, FP32.
    "raw_args": [],
    "corrupt_golden": CORRUPT,
    "corrupt_args": [],
    "references": [_ref(name) for name in CALIBRATION + HELD_OUT],
    "cases": _cases(),
    # The CPU fallback against the same goldens and limits (no GPU, so no device check).
    "unit_tests": [
        {
            "name": f"CPU fallback {name} FP32",
            "target": "demo-silerovad",
            "args": ["--cpu", "--verify"],
            "data": GOLDEN_DIR + name,
        }
        for name in HELD_OUT
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
