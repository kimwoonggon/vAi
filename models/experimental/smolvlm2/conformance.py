"""SmolVLM2 conformance: the vAi port against Hugging Face transformers' SmolVLMForConditionalGeneration,
vAi / EVA only.

    python models/experimental/smolvlm2/conformance.py static
    python models/experimental/smolvlm2/conformance.py reference --ref-python <venv>/bin/python
    python models/experimental/smolvlm2/conformance.py parity
    python models/experimental/smolvlm2/conformance.py stamp-check --rev HEAD

reference runs huggingface-reference.py (torch 2.15.0, transformers 5.26.0, pillow 12.3.0,
num2words; see its docstring) in FP32 on the CPU, greedy, from the official
data/ckpts/smolvlm2/huggingface/<size>/model.safetensors with the config, tokenizer and processor of
HuggingFaceTB/SmolVLM2-<size>-Video-Instruct at a pinned revision: the goldens of record, both sizes.
Each golden is one image and one question; it holds the processor's pixels, the prompt ids, the
connector's image features, the logits of every generated step and the generated ids.

parity runs demo-smolvlm2 --verify on every golden in FP16 (weights cast at load time, FP16
activations and KV cache) and FP32, the must-fail mutations (demo-smolvlm2 --perturb), a corrupted
golden in both precisions, and the determinism and device checks. The limits are verify.h's: FP32 2x
HF's own FP32 noise (the FP32 golden against the same model in FP64), FP16 2x PyTorch's own FP16
error (the model in float16 on MPS against the FP32 golden), both measured with
huggingface-reference.py --floor on the cal-* goldens only, which no conformance case shares; the
heldout-* goldens were added after the limits were set and set none.

Two hooks of the shared checker are VLA-shaped (the corrupted golden edits actions*, the raw-run
determinism reads an action chunk); this file swaps in SmolVLM2's equivalents without changing the
shared module. The raw run's answer is compared through its token count and a SHA-256 of its text;
finiteness is what every --verify case checks (a NaN logit or feature reads as an infinite error).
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

SIZES = ["256M", "500M"]
TOKENS = ["--max-new-tokens", "48"]

# name: (image, question, split into tiles)
GOLDENS = {
    # Calibration: verify.h's limits come from these (huggingface-reference.py --floor), no
    # conformance case reads them. Robot wrist cameras, one of them tiled.
    "cal-a": ("cam_left_wrist.jpg", "What is the robot holding?", False),
    "cal-b": ("cam_right_wrist.jpg", "Describe this image.", True),
    # The demo's own default
    "sample": ("dog.jpg", "Describe this image.", False),
    # Held out (added after the limits were set, set none): a robot scene and a counting
    # question; a page of text tiled into 512 x 512 views (up to 17); a tiny digit upscaled.
    "heldout-a": ("cam_high.jpg", "How many objects are on the table? Answer briefly.", False),
    "heldout-split": ("paper_captured0.jpg", "What is written at the top of this page?", True),
    "heldout-digit": ("0.png", "Which digit is this?", False),
}
CASES = ["sample", "heldout-a", "heldout-split", "heldout-digit"]

# Must fail in both precisions: Llama's RoPE base 1e4 in place of SmolLM2's 1e5; the views
# transposed on their way into the vision tower. FP32 only: the exact GELU in place of the tanh one
# moves the features by 4e-3 and the logits by 2e-3, under PyTorch's own FP16 error (verify.h),
# so FP16 cannot be asked to see it.
MUTATIONS = ["rope-base", "swap-hw"]
MUTATIONS_FP32 = ["gelu-erf"]


def _ref(name, size):
    image, question, split = GOLDENS[name]
    return {
        "name": f"{name}-{size}",
        "script": "huggingface-reference.py",
        "args": ["{repo}/data/images/" + image, question, "--size", size, "--out", "{out}", *TOKENS]
        + (["--split"] if split else []),
    }


def _cases(golden, size, mutations=(), mutations32=()):
    base = ["--size", size]
    name = f"{golden}-{size}"
    out = [
        {"name": f"{name} FP16", "golden": name, "args": base + ["--fp16"]},
        {"name": f"{name} FP32", "golden": name, "args": base},
    ]
    for m in mutations:
        for precision, flag in (("FP16", ["--fp16"]), ("FP32", [])):
            out.append(
                {
                    "name": f"{name} mutation {m} {precision} (must fail)",
                    "golden": name,
                    "args": base + flag + ["--perturb", m],
                    "expect": "fail",
                }
            )
    for m in mutations32:
        out.append(
            {
                "name": f"{name} mutation {m} FP32 (must fail)",
                "golden": name,
                "args": base + ["--perturb", m],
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
    """A copy of a golden whose image features and first step's logits are (1 + delta) times the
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
    for key, count in (("image_features", None), ("logits", vocab)):
        meta = header[key]
        if meta["dtype"] != "F32":
            raise RuntimeError(f"{f}: {key} is {meta['dtype']}, not F32")
        total = (meta["data_offsets"][1] - meta["data_offsets"][0]) // 4
        _scale(raw, n, meta, count or total, 1.0 + delta)
    f.write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's answer: its token count and a digest of its text, for the determinism check."""
    m = re.search(r"=== Answer \((\d+) tokens\) ===\n(.*?)(?:\n\n=== |\Z)", text, flags=re.S)
    if not m:
        return []
    return [
        f"answer tokens {m.group(1)}",
        "answer sha256 " + hashlib.sha256(m.group(2).encode()).hexdigest(),
    ]


model_conformance._corrupt_copy = _corrupt_copy
model_conformance._chunk = _chunk

CORRUPT = "sample-500M"

CONFIG = {
    "model": "smolvlm2",
    "title": "SmolVLM2",
    "depends": ["models/experimental/smolvlm2", "models/common.h", "vai", "external/eva"],
    "allowed_subdirs": [],
    "targets": ["demo-smolvlm2"],
    "demo": "demo-smolvlm2",
    # The determinism / finiteness run on raw input: the repo's dog photo through vAi's own JPEG
    # decoder, the real weights, up to 256 tokens.
    "raw_args": ["--size", "256M"],
    "corrupt_golden": CORRUPT,
    "corrupt_args": ["--size", "500M"],  # FP32; the FP16 one is a case below
    "references": [_ref(name, size) for size in SIZES for name in GOLDENS],
    "cases": sum(
        (
            _cases("sample", size, MUTATIONS, MUTATIONS_FP32)
            + sum((_cases(name, size) for name in CASES if name != "sample"), [])
            for size in SIZES
        ),
        [],
    )
    + [
        {
            # parity() writes this copy before it runs any case
            "name": f"corrupted golden {CORRUPT}, features and logits x1.25, FP16 (must fail)",
            "golden": f"_corrupt-{CORRUPT}",
            "args": ["--size", "500M", "--fp16"],
            "expect": "fail",
        }
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
