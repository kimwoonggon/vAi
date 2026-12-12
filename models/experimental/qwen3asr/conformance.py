"""Qwen3-ASR conformance: the vAi port against Hugging Face transformers' Qwen3ASRForConditionalGeneration,
vAi / EVA only.

    python models/experimental/qwen3asr/conformance.py static
    python models/experimental/qwen3asr/conformance.py reference --ref-python <venv>/bin/python
    python models/experimental/qwen3asr/conformance.py parity
    python models/experimental/qwen3asr/conformance.py stamp-check --rev HEAD

reference runs huggingface-reference.py (torch 2.15.0, transformers 5.26.0, soundfile, librosa;
see its docstring) in FP32 on the CPU, greedy, from the official BF16
data/ckpts/qwen3asr/qwen/0.6B/model.safetensors with the config, tokenizer and chat template of
Qwen/Qwen3-ASR-0.6B at a pinned revision: the goldens of record. Each golden is one clip and an
optional forced language; it holds the clip at 16 kHz, the log-mel, the prompt ids, the audio
tower's states, the projector's audio tokens, the logits of every generated step and the
generated ids.

The clips: Qwen's own English and Chinese samples (asr_en.wav, asr_zh.wav) and the Korean sample of the
Mac prototype (korean-test.aiff), all under data/audio/qwen3asr/ (see the model page for where they come
from), cut to 4 s and to their long form (12 s, 8.9 s: two attention windows); the repo's
data/audio/jfk.wav; and clips macOS `say` speaks at 16 kHz (made by the reference script, saved
in the golden, so parity needs no `say`).

parity runs demo-qwen3asr --verify on every golden in FP16 (weights cast at load time, FP16
activations and KV cache) and FP32, the must-fail mutations (demo-qwen3asr --perturb), a corrupted
golden in both precisions, and the determinism and device checks. The limits are verify.h's: FP32
2x HF's own FP32 noise (the FP32 golden against the same model in FP64), FP16 2x PyTorch's own FP16
error (the model in float16 on MPS against the FP32 golden), both measured with
huggingface-reference.py --floor on the cal-* goldens only, which no conformance case shares; the
heldout-* goldens were added after the limits were set and set none. An FP32 limit is raised to 2x
the golden's own FP32 noise where that is more (each golden carries it, measured by PyTorch alone):
heldout-jfk's own noise is 3x the calibration clips', and the first parity run failed it at
1.25e-5 against 1e-5 with the golden itself 1.22e-5 from FP64; heldout-en-tail was added after this
rule. Generated ids must equal the golden's in both precisions.

Streamed cases (demo-qwen3asr --verify DIR --stream 500) feed the golden's clip to asr.h's
StreamingSession in 500 ms pieces and check finish() the same way, the logits aside (a session
only picks ids), and against vAi's own offline pass of the clip: audio features bit-identical,
ids equal. Its must-fail case keeps the stable ids unchecked at the end, as the official
streaming does.

Two hooks of the shared checker are VLA-shaped (the corrupted golden edits actions*, the raw-run
determinism reads an action chunk); this file swaps in Qwen3-ASR's equivalents without changing the
shared module. The raw run's transcript is compared through its token count and a SHA-256 of its
text; finiteness is what every --verify case checks (a NaN reads as an infinite error).
See python/tests/model_conformance.py.
"""

import array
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

AUDIO = "{repo}/data/audio/qwen3asr/"
TOKENS = ["--max-new-tokens", "128"]

# name: reference-script arguments past --out
GOLDENS = {
    # Calibration: verify.h's limits come from these (huggingface-reference.py --floor), no
    # conformance case reads them. An English sentence and a 9.9 s Korean one (two windows),
    # spoken by macOS; Qwen's own Chinese sample, a recording.
    "cal-en": [
        "--tts",
        "Samantha",
        "--text",
        "The quick brown fox jumps over the lazy dog, and then it runs back into the forest before sunset.",
    ],
    "cal-ko": [
        "--tts",
        "Yuna",
        "--text",
        "오늘 아침에는 비가 조금 내렸지만, 오후에는 날씨가 맑아져서 공원에 산책을 나갔습니다. "
        "저녁에는 친구들과 함께 맛있는 음식을 먹었습니다.",
    ],
    "cal-zh": [AUDIO + "asr_zh.wav"],
    # Qwen's English sample and the Korean sample, short and long (two attention windows)
    "en-short": [AUDIO + "asr_en.wav", "--end", "4"],
    "en-long": [AUDIO + "asr_en.wav", "--end", "12"],
    "en-forced": [AUDIO + "asr_en.wav", "--end", "4", "--language", "English"],
    "ko-short": [AUDIO + "korean-test.aiff", "--end", "4"],
    "ko-long": [AUDIO + "korean-test.aiff"],
    # Held out (added after the limits were set, set none): JFK's 11 s; a 12.9 s Korean
    # sentence, forced to Korean; 0.45 s of one word, padded to 0.5 s as the model's front-end does.
    "heldout-jfk": ["{repo}/data/audio/jfk.wav"],
    "heldout-ko-12s": [
        "--tts",
        "Yuna",
        "--language",
        "Korean",
        "--text",
        "스마트폰에서 음성 인식 모델을 실행하면 인터넷 연결 없이도 말을 글자로 바꿀 수 있습니다. "
        "이번 실험에서는 십이 초 정도 길이의 한국어 문장을 사용하여 정확도와 속도를 함께 확인합니다.",
    ],
    "heldout-tiny": ["--tts", "Samantha", "--text", "Okay.", "--end", "0.45"],
    # Held out after the FP32 limits took each golden's own noise into account (verify.h): the
    # 3 s of Qwen's English sample past what en-long reads.
    "heldout-en-tail": [AUDIO + "asr_en.wav", "--start", "12"],
}
CASES = [
    "en-short",
    "en-long",
    "en-forced",
    "ko-short",
    "ko-long",
    "heldout-jfk",
    "heldout-ko-12s",
    "heldout-tiny",
    "heldout-en-tail",
]

# Must fail in both precisions: the decoder's RoPE base 1e4 in place of 1e6; the encoder's
# per-chunk sinusoids left out. On a clip past 8 s: one attention span over the whole clip in
# place of the 8 s windows (the official package's non-flash-attention path does this).
MUTATIONS = {"en-short": ["rope-base", "no-positions"], "en-long": ["no-window"]}


# Streamed: the golden's clip into a StreamingSession 500 ms at a time, an update after each,
# then finish(). Its result must be the offline one: the reference's ids and stage limits, and
# vAi's own offline pass (the same audio features bit for bit, the same ids). Clips over 8 s
# keep finished windows; en-forced has the language in the prompt; heldout-tiny is shorter
# than one step. Must fail: finish() keeping the stable ids unchecked, as the official
# streaming keeps its prefix (en-long's final then reads "Mhm." where offline reads "Hmm.").
STREAMED = ["en-long", "ko-long", "heldout-ko-12s", "heldout-jfk", "en-forced", "heldout-tiny"]
STREAMED_FP32 = ["en-short"]


def _streamed():
    out = [
        {"name": f"{g} streamed 500 ms FP16", "golden": g, "args": ["--fp16", "--stream", "500"]}
        for g in STREAMED
    ]
    out += [{"name": f"{g} streamed 500 ms FP32", "golden": g, "args": ["--stream", "500"]} for g in STREAMED_FP32]
    out.append(
        {
            "name": "en-long streamed, stable ids unchecked at the end, FP16 (must fail)",
            "golden": "en-long",
            "args": ["--fp16", "--stream", "500", "--perturb", "locked-final"],
            "expect": "fail",
        }
    )
    out.append(
        {
            "name": "en-long streamed, draft ids kept unchecked, FP16 (must fail)",
            "golden": "en-long",
            "args": ["--fp16", "--stream", "500", "--perturb", "trust-drafts"],
            "expect": "fail",
        }
    )
    return out


def _ref(name):
    return {
        "name": name,
        "script": "huggingface-reference.py",
        "args": [a for a in GOLDENS[name]] + ["--out", "{out}", *TOKENS],
    }


def _cases(golden, mutations=()):
    out = [
        {"name": f"{golden} FP16", "golden": golden, "args": ["--fp16"]},
        {"name": f"{golden} FP32", "golden": golden, "args": []},
    ]
    for m in mutations:
        for precision, flag in (("FP16", ["--fp16"]), ("FP32", [])):
            out.append(
                {
                    "name": f"{golden} mutation {m} {precision} (must fail)",
                    "golden": golden,
                    "args": flag + ["--perturb", m],
                    "expect": "fail",
                }
            )
    return out


def _scale(raw, n, meta, count, factor):
    """The first count F32 values of a tensor, times factor, in place."""
    at = 8 + n + meta["data_offsets"][0]
    values = array.array("f", raw[at : at + 4 * count])
    if sys.byteorder != "little":
        values.byteswap()
    values = array.array("f", (v * factor for v in values))
    if sys.byteorder != "little":
        values.byteswap()
    raw[at : at + 4 * count] = values.tobytes()


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a golden whose audio features and first step's logits are (1 + delta) times the
    reference: a relative L2 error of delta, over the FP16 limits as well as the FP32 ones, with the
    generated ids unchanged. --verify must fail in either precision."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    f = dst / "reference.safetensors"
    raw = bytearray(f.read_bytes())
    n = struct.unpack_from("<Q", raw, 0)[0]
    header = json.loads(raw[8 : 8 + n])
    vocab = header["logits"]["shape"][-1]
    for key, count in (("audio_features", None), ("logits", vocab)):
        meta = header[key]
        if meta["dtype"] != "F32":
            raise RuntimeError(f"{f}: {key} is {meta['dtype']}, not F32")
        total = (meta["data_offsets"][1] - meta["data_offsets"][0]) // 4
        _scale(raw, n, meta, count or total, 1.0 + delta)
    f.write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's transcript: its token count and a digest of its text, for the determinism check."""
    m = re.search(r"=== Transcript \((\d+) tokens\) ===\n(.*?)\n", text, flags=re.S)
    if not m:
        return []
    return [
        f"transcript tokens {m.group(1)}",
        "transcript sha256 " + hashlib.sha256(m.group(2).encode()).hexdigest(),
    ]


model_conformance._corrupt_copy = _corrupt_copy
model_conformance._chunk = _chunk

CORRUPT = "ko-short"

CONFIG = {
    "model": "qwen3asr",
    "title": "Qwen3-ASR",
    "depends": [
        "models/experimental/qwen3asr",
        "models/experimental/whisper/processing.h",
        "vai",
        "external/eva",
    ],
    "allowed_subdirs": [],
    "targets": ["demo-qwen3asr"],
    "demo": "demo-qwen3asr",
    # The determinism / finiteness run on raw input: the repo's JFK clip, the real weights, FP16.
    "raw_args": ["--fp16"],
    "corrupt_golden": CORRUPT,
    "corrupt_args": [],  # FP32; the FP16 one is a case below
    "references": [_ref(name) for name in GOLDENS],
    "cases": sum((_cases(name, MUTATIONS.get(name, ())) for name in CASES), [])
    + _streamed()
    + [
        {
            # parity() writes this copy before it runs any case
            "name": f"corrupted golden {CORRUPT}, features and logits x1.25, FP16 (must fail)",
            "golden": f"_corrupt-{CORRUPT}",
            "args": ["--fp16"],
            "expect": "fail",
        }
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
