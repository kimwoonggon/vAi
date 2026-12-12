"""CAM++ conformance: the vAi port against 3D-Speaker's CAMPPlus in PyTorch, vAi / EVA only.

    python models/experimental/campplus/conformance.py static
    python models/experimental/campplus/conformance.py reference --ref-python <venv>/bin/python
    python models/experimental/campplus/conformance.py parity
    python models/experimental/campplus/conformance.py stamp-check --rev HEAD

reference runs campplus-reference.py (torch 2.15.0, torchaudio 2.11.1, numpy, safetensors; see
its docstring) in FP32 on the CPU with both official checkpoints (ModelScope, Apache-2.0):
zh_en-advanced (the default) and zh-cn. Each golden is one clip: the samples, the filterbank,
FCM's output, the TDNN layer's, each dense block's, the frames before pooling, the statistics
and the embedding. The Korean clips are read by macOS `say` voices, which differ slightly from
one macOS to another; a golden keeps its audio.wav, so a rerun of reference makes new goldens,
not the same ones. The Chinese clips are the checkpoints' own examples.

parity runs demo-campplus --verify on every held-out golden in FP32 and FP16, the must-fail
mutations (demo-campplus --perturb), a corrupted golden, and the determinism and device checks.
The limits are verify.h's: 2x the reference's own error, measured with campplus-reference.py
--floor on the calibration goldens cal-ko and cal-zh only, which no case reads. The held-out
clips: three Korean voices (one of them with the zh-cn checkpoint), a 1 s cut (under one
100-frame context segment after the stride), a 15 s read (several segments, the last one
partial), and the two other Chinese examples.

FP16 is part of the conformance: the phone runs FP16 only. The CPU fallback (cpu-net.h, --cpu,
FP32) runs every held-out golden against the same FP32 limits.

Two hooks of the shared checker are VLA-shaped (the corrupted golden edits actions*, the raw-run
determinism reads an action chunk); this file swaps in CAM++'s equivalents without changing the
shared module: the corrupted golden scales the embedding by 1.25 (relative L2 0.25, the cosine
unchanged), and the raw run's result is the embeddings' first values and sums, and the score
matrix (finite, and the same bits twice).

See python/tests/model_conformance.py.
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

EXAMPLES = "{repo}/data/ckpts/campplus/zh_en-advanced/examples/"

KO_SHORT = "안녕하세요. 오늘 회의에서는 다음 분기 예산과 일정을 함께 논의하겠습니다."
KO_LONG = (
    "지난주에 말씀드린 대로 이번 프로젝트는 세 단계로 나누어 진행합니다. 첫 번째 단계에서는 "
    "기존 데이터를 정리하고, 두 번째 단계에서는 새로운 모델을 학습시키며, 마지막 단계에서는 "
    "실제 서비스에 적용해서 사용자 반응을 확인할 예정입니다. 질문이 있으시면 언제든지 말씀해 주세요."
)

# name: (model, source args). Calibration goldens set verify.h's limits; no case reads them.
CALIBRATION = {
    "cal-ko": ("zh_en-advanced", ["--tts", "Yuna (한국어(대한민국))", "--text", KO_SHORT]),
    "cal-zh": ("zh_en-advanced", [EXAMPLES + "speaker1_a_cn_16k.wav"]),
}
HELD_OUT = {
    "heldout-ko-male": (
        "zh_en-advanced",
        ["--tts", "Rocko (한국어(대한민국))", "--text", "내일 오전 열 시에 본사 회의실에서 다시 뵙겠습니다."],
    ),
    "heldout-ko-cn": (
        "zh-cn",
        ["--tts", "Sandy (한국어(대한민국))", "--text", "이 문서는 다음 주 월요일까지 검토해 주시면 됩니다."],
    ),
    "heldout-ko-short": (
        "zh_en-advanced",
        ["--tts", "Flo (한국어(대한민국))", "--text", KO_SHORT, "--start", "0.5", "--end", "1.5"],
    ),
    "heldout-ko-long": ("zh_en-advanced", ["--tts", "Grandpa (한국어(대한민국))", "--text", KO_LONG]),
    "heldout-zh-b": ("zh_en-advanced", [EXAMPLES + "speaker1_b_cn_16k.wav"]),
    "heldout-zh-2": ("zh-cn", [EXAMPLES + "speaker2_a_cn_16k.wav"]),
}

# Must fail: the filterbank's means left in; the CAM mask's context over the whole clip in
# place of 100-frame segments; the TDNN layer's BatchNorm left out; the head's bucket padding
# not masked (on heldout-ko-short: 98 frames run as 200).
MUTATIONS = ["no-mean-norm", "whole-context", "no-tdnn-bn"]
MUTATION_GOLDEN = "heldout-ko-long"


def _ref(name, model, source):
    return {
        "name": name,
        "script": "campplus-reference.py",
        "args": ["--model", model, *source, "--out", "{out}"],
    }


def _cases():
    out = []
    for name, (model, _) in HELD_OUT.items():
        for dtype in ("FP32", "FP16"):
            args = ["--model", model] + (["--fp16"] if dtype == "FP16" else [])
            out.append({"name": f"{name} {model} {dtype}", "golden": name, "args": args})
    for m, golden in [(m, MUTATION_GOLDEN) for m in MUTATIONS] + [("no-mask", "heldout-ko-short")]:
        out.append(
            {
                "name": f"{golden} mutation {m} FP32 (must fail)",
                "golden": golden,
                "args": ["--perturb", m],
                "expect": "fail",
            }
        )
    return out


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a golden whose embedding is (1 + delta) times the reference: far over the
    limit, with the stages unchanged. --verify must fail on it."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    f = dst / "reference.safetensors"
    raw = bytearray(f.read_bytes())
    n = struct.unpack_from("<Q", raw, 0)[0]
    meta = json.loads(raw[8 : 8 + n])["embedding"]
    if meta["dtype"] != "F32":
        raise RuntimeError(f"{f}: embedding is {meta['dtype']}, not F32")
    begin, end = meta["data_offsets"]
    for at in range(8 + n + begin, 8 + n + end, 4):
        struct.pack_into("<f", raw, at, struct.unpack_from("<f", raw, at)[0] * (1.0 + delta))
    f.write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's result: each embedding's first values and sums, and the score matrix."""
    m = re.search(r"=== Embeddings \(\d+\) ===\n(.*?)\n\ncosine scores\n(.*?)(?:\n\n|\Z)", text, re.S)
    if not m:
        return []
    return [line.strip() for line in (m.group(1) + "\n" + m.group(2)).splitlines() if line.strip()]


model_conformance._corrupt_copy = _corrupt_copy
model_conformance._chunk = _chunk

CORRUPT = "heldout-ko-male"

CONFIG = {
    "model": "campplus",
    "title": "CAM++",
    "depends": ["models/experimental/campplus", "models/experimental/silerovad/processing.h",
                "models/experimental/silerovad/net.h", "vai", "external/eva"],
    "allowed_subdirs": [],
    "targets": ["demo-campplus"],
    "demo": "demo-campplus",
    # The determinism / finiteness run on raw input: the checkpoint's three examples, FP32.
    "raw_args": [
        f"data/ckpts/campplus/zh_en-advanced/examples/{w}_cn_16k.wav"
        for w in ("speaker1_a", "speaker1_b", "speaker2_a")
    ],
    "corrupt_golden": CORRUPT,
    "corrupt_args": [],
    "references": [_ref(n, m, s) for n, (m, s) in {**CALIBRATION, **HELD_OUT}.items()],
    "cases": _cases(),
    # The CPU fallback against the same goldens and limits (no GPU, so no device check).
    "unit_tests": [
        {
            "name": f"CPU fallback {name} {model} FP32",
            "target": "demo-campplus",
            "args": ["--cpu", "--model", model, "--verify"],
            "data": "{repo}/data/verify/conformance/campplus/" + name,
        }
        for name, (model, _) in HELD_OUT.items()
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
