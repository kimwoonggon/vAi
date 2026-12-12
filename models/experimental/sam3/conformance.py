"""SAM 3 conformance: the vAi port against Hugging Face transformers' Sam3Model, vAi / EVA only.

    python models/experimental/sam3/conformance.py static
    python models/experimental/sam3/conformance.py reference --ref-python <venv>/bin/python
    python models/experimental/sam3/conformance.py parity
    python models/experimental/sam3/conformance.py stamp-check --rev HEAD

reference runs sam3-reference.py (torch 2.15.0, transformers 5.26.0, tokenizers 0.23.3; see its
docstring) in FP32 on the CPU: SAM 3.1, the golden of record, from data/ckpts/sam3/facebook-sam3.1
(prepare-assets.py remaps facebook/sam3.1's sam3.1_multiplex.pt at a pinned revision; gated: accept
the SAM License on huggingface.co/facebook/sam3.1 and `hf auth login` first, then run
prepare-assets.py), SAM 3.0 (facebook/sam3 at a pinned revision, the same architecture, different
weights), plus tiny-random/sam3 and a seeded O(1)-scale random-weight copy of it (random-net) that
runs without the gated weights. parity runs
demo-sam3 --verify on every dump in FP16 and FP32 (with SAM3_CONFORMANCE_MIXED=1 also --mixed on the
SAM 3.1 ones), the must-fail
mutations in both precisions, a corrupted golden,
and the determinism and device checks. See python/tests/model_conformance.py.

Two hooks of the shared checker are VLA-shaped (the corrupted golden edits actions*, the raw-run
determinism reads an action chunk); this file swaps in SAM 3's equivalents without changing the
shared module.
"""

import json
import os
import re
import shutil
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
import model_conformance  # noqa: E402
from model_conformance import main  # noqa: E402

# facebook/sam3.1 daa63191845a41281374e725f4c9e51c7a824460, remapped by prepare-assets.py
REF = ["--model", "{repo}/data/ckpts/sam3/facebook-sam3.1", "--out", "{out}", "--with-fp64"]
REV30 = "3c879f39826c281e95690f02c7821c4de09afae7"   # facebook/sam3, 2025-11-19
REF30 = ["--model", "facebook/sam3", "--revision", REV30, "--out", "{out}"]
SAM30_ARGS = ["--ckpt", "data/ckpts/sam3/facebook-sam3"]
TINY = ["--model", "tiny-random/sam3", "--revision", "718472c9de166b6fa52b5d8119b14722ebbbc3d1", "--out", "{out}"]
RANDOM_CKPT = "data/verify/conformance/sam3/random-net/ckpt"
RANDOM_EX_CKPT = "data/verify/conformance/sam3/random-net-ex/ckpt"

# Exemplar boxes (PCS: Sam3Model's input_boxes / input_boxes_labels through its geometry encoder),
# with the text or alone (--prompt "": Sam3Processor reads "visual"); x1, y1, x2, y2 image pixels,
# label 1 positive / 0 negative. verify.h's geometry limit comes from three calibration cases that
# none of these share (see there); every other limit is the text cases' own.
EXEMPLARS = {
    # a negative box on one of three red discs: it drops out (threshold 0.5: the reference scores
    # it 0.30 with the box, against 0.84 without)
    "ex-text-neg": ["--synthetic", "--prompt", "red circle", "--threshold", "0.5",
                    "--exemplar", "615,135,705,225,0"],
    # one positive box on a small disc, no text: the other discs
    "ex-boxes": ["--synthetic-small", "11", "--prompt", "", "--exemplar", "541,118,571,148,1"],
    # text, a positive and a negative disc
    "ex-text-posneg": ["--synthetic-small", "11", "--prompt", "small red circles",
                       "--exemplar", "541,118,571,148,1", "--exemplar", "114,238,144,268,0"],
    # Held out (added after the geometry limit was set): a photo-like scene, text + a positive box
    # on the sneaker; a paper figure, no text, a positive circled symbol and a negative neighbour
    "ex-heldout-a": ["--image", "{repo}/data/images/cam_high.jpg", "--prompt", "white sneaker",
                     "--exemplar", "240,105,500,285,1"],
    "ex-heldout-c": ["--image", "{repo}/data/images/paper_captured0.jpg", "--prompt", "",
                     "--exemplar", "645,858,682,895,1", "--exemplar", "372,845,408,880,0"],
}
TINY_EX = ["--synthetic", "--prompt", "Red circles", "--exemplar", "90,100,210,220,1",
           "--exemplar", "300,100,500,260,0"]

# The click head (Sam3TrackerModel's prompt encoder and mask decoder): sam3-tracker-reference.py,
# a list of clicks per image (x, y, label in image pixels; label 1 positive, 0 negative; boxes
# x1, y1, x2, y2; "refine": an earlier click whose best mask goes back in as the mask prompt).
TREF = ["--model", "{repo}/data/ckpts/sam3/facebook-sam3.1", "--out", "{out}", "--with-fp64"]
CLICKS = {
    # Calibration (verify.h's ClickLimits come from these two; click-floor.py)
    "click-sample": '[{"points":[[320,380,1]],"multimask":true},{"points":[[320,380,1]]},'
    '{"points":[[320,380,1],[330,250,0]],"multimask":true},{"box":[150,40,500,620]},'
    '{"box":[150,40,500,620],"points":[[320,380,1]]},{"points":[[200,570,1]],"refine":1},'
    '{"points":[[560,560,1]],"multimask":true},{"points":[[560,560,1]]}]',
    "click-cal-b": '[{"points":[[150,160,1]],"multimask":true},{"points":[[160,500,1]]},'
    '{"points":[[400,180,1],[660,180,0]]},{"box":[555,465,765,525]},'
    '{"box":[290,90,510,270],"points":[[400,180,1]]},{"points":[[420,420,1]],"refine":0},'
    '{"points":[[700,350,1]],"multimask":true}]',
    # Held out (set no limit): a negative point that takes the mat off the sneaker, a box over
    # two objects, background clicks, a refinement
    "click-heldout-a": '[{"points":[[370,230,1]],"multimask":true},{"points":[[350,310,1]]},'
    '{"points":[[290,235,1],[350,320,0]]},{"box":[215,100,500,360]},'
    '{"box":[240,105,500,285],"points":[[300,240,1]]},{"points":[[100,420,1]],"multimask":true},'
    '{"points":[[100,420,1]]},{"points":[[420,170,1]],"refine":1}]',
    # small discs (r 8 .. 16 px), a negative on the touching neighbour, boxes over two discs
    "click-heldout-d": '[{"points":[[556,133,1]],"multimask":true},{"points":[[976,175,1]]},'
    '{"points":[[129,253,1],[99,236,0]]},{"box":[375,386,421,446]},'
    '{"box":[649,387,695,436],"multimask":true},{"points":[[250,450,1]],"multimask":true},'
    '{"points":[[413,503,1]]},{"points":[[100,236,1]],"refine":2}]',
    # a paper figure's small circled symbols, a negative on the adjacent one, a box over both
    "click-heldout-c": '[{"points":[[663,874,1]],"multimask":true},{"points":[[340,862,1],[390,862,0]]},'
    '{"box":[318,840,412,885]},{"points":[[500,240,1]]},{"points":[[118,858,1]]},'
    '{"box":[100,840,140,880],"points":[[118,858,1]]}]',
}
CLICK_IMAGES = {
    "click-sample": ["--image", "{repo}/data/images/dog.jpg"],
    "click-cal-b": ["--synthetic"],
    "click-heldout-a": ["--image", "{repo}/data/images/cam_high.jpg"],
    "click-heldout-d": ["--synthetic-small", "11"],
    "click-heldout-c": ["--image", "{repo}/data/images/paper_captured0.jpg"],
}
# Must fail: points read as (y, x), the Fourier matrix x 2, sam3.1's video image_pe_layer as the
# image-wide encoding, no_memory_embedding added to the 72 level (which HF does not do).
CLICK_MUTATIONS = ["swap-xy", "pe-scale", "image-pe", "add-no-memory"]


def _corrupt_copy(src, dst, delta=0.25):
    """A copy of a golden dump with its first kept score off by delta (the decision-level check,
    limit 5e-3 even in FP16) and its first logit and box off by 16x / 4x delta (over the loose
    FP16 all-query bounds of 2.0 / 0.5): --verify must fail in either precision."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=False)
    if (src / "ckpt").exists():
        shutil.rmtree(dst / "ckpt")
        (dst / "ckpt").symlink_to((src / "ckpt").resolve())
    f = dst / "reference.safetensors"
    raw = bytearray(f.read_bytes())
    n = struct.unpack_from("<Q", raw, 0)[0]
    header = json.loads(raw[8 : 8 + n])
    for key, d in (("post_scores", delta), ("pred_logits", 16 * delta), ("pred_boxes", 4 * delta)):
        meta = header[key]
        if meta["data_offsets"][1] == meta["data_offsets"][0]:
            continue   # no kept instance
        at = 8 + n + meta["data_offsets"][0]
        struct.pack_into("<f", raw, at, struct.unpack_from("<f", raw, at)[0] + d)
    f.write_bytes(bytes(raw))


def _chunk(text):
    """The raw run's detections and its outputs checksum (bit-level), for the determinism check."""
    if "=== Detections" not in text:
        return []
    tail = text.split("=== Detections")[-1]
    return [
        ln.strip()
        for ln in tail.splitlines()
        if re.match(r"\s+(i\d+ query|outputs checksum)", ln)
    ]


model_conformance._corrupt_copy = _corrupt_copy
model_conformance._chunk = _chunk


def _cases(golden, base_args, mutations=(), mixed=False, fp16=True):
    out = [{"name": f"{golden} FP16", "golden": golden, "args": base_args}] if fp16 else []
    out.append({"name": f"{golden} FP32", "golden": golden, "args": base_args + ["--fp32"]})
    if mixed and MIXED:   # FP16 weights, FP32 activations (--mixed), judged on the FP16 limits
        out.append({"name": f"{golden} mixed", "golden": golden, "args": base_args + ["--mixed"]})
    # Each mutation must fail in both precisions: the FP16 limits are not loose enough to hide it.
    for m in mutations:
        for precision, flag in (("FP16", []), ("FP32", ["--fp32"]))[0 if fp16 else 1 :]:
            out.append(
                {
                    "name": f"{golden} mutation {m} {precision} (must fail)",
                    "golden": golden,
                    "args": base_args + flag + ["--perturb", m],
                    "expect": "fail",
                }
            )
    return out


# --mixed (FP16 weights, FP32 activations) is an experiment, not a gate: SAM3_CONFORMANCE_MIXED=1
# adds its cases.
#
# Duplicate queries: on heldout-c the decoder puts queries 84 and 171 on one circle (reference
# boxes within 0.8 px) and keeps 171 (0.837; 84 scores 0.056). Which of the two wins is a near tie:
# FP16 (with the tiled attention) and --mixed keep 84 instead, the same box and score. verify.h
# matches such duplicate groups one to one (decided by the golden's boxes alone), then applies the
# usual per-query limits. The must-fail swap-queries trades the outputs of the two best-scored
# DISTINCT objects (heldout-c: 0.860 / 0.857, within the FP16 score limit of each other): the
# matching must not hide that.
MIXED = os.environ.get("SAM3_CONFORMANCE_MIXED") == "1"

TINY_ARGS = ["--variant", "tiny"]
RANDOM_ARGS = ["--variant", "tiny", "--ckpt", RANDOM_CKPT]

CONFIG = {
    "model": "sam3",
    "title": "SAM 3.1",
    "depends": ["models/experimental/sam3", "models/common.h", "vai", "external/eva"],
    "allowed_subdirs": ["groups"],
    "targets": ["demo-sam3", "test-sam3-tokenizer"],
    "demo": "demo-sam3",
    # The determinism / finiteness run on raw input: the repo's dog photo, the real weights.
    "raw_args": ["--prompt", "dog", "--repeats", "1"],
    "corrupt_golden": "sample",
    "references": [
        # SAM 3.1 (the golden of record)
        {"name": "sample", "script": "sam3-reference.py",
         "args": REF + ["--image", "{repo}/data/images/dog.jpg", "--prompt", "dog"]},
        # Held out: a robot scene squashed from 4:3, a two-word concept; our own procedural scene
        # with several instances and a capitalized, punctuated prompt; a concept that is absent.
        {"name": "heldout-a", "script": "sam3-reference.py",
         "args": REF + ["--image", "{repo}/data/images/cam_high.jpg", "--prompt", "white sneaker"]},
        {"name": "heldout-b", "script": "sam3-reference.py",
         "args": REF + ["--synthetic", "--prompt", "Red circles, NOT squares!"]},
        {"name": "heldout-absent", "script": "sam3-reference.py",
         "args": REF + ["--image", "{repo}/data/images/dog.jpg", "--prompt", "giraffe"]},
        # Added after the FP16 limits were set (fp16-floor.py, disjoint calibration cases), and used
        # to set none: a paper figure's small circles, 10 instances, one scored 0.304 at threshold
        # 0.3 (near-threshold); a procedural desk of ~35 small objects, 27 kept.
        {"name": "heldout-c", "script": "sam3-reference.py",
         "args": REF + ["--image", "{repo}/data/images/paper_captured0.jpg", "--prompt", "circle"]},
        {"name": "heldout-d", "script": "sam3-reference.py",
         "args": REF + ["--synthetic-small", "11", "--prompt", "small red circles"]},
        # SAM 3.0: the published HF checkpoint, also what sam3.cpp reads
        {"name": "sam30-sample", "script": "sam3-reference.py",
         "args": REF30 + ["--image", "{repo}/data/images/dog.jpg", "--prompt", "dog"]},
        {"name": "sam30-heldout-a", "script": "sam3-reference.py",
         "args": REF30 + ["--image", "{repo}/data/images/cam_high.jpg", "--prompt", "white sneaker"]},
        # No gated weights needed
        {"name": "tiny-sample", "script": "sam3-reference.py",
         "args": TINY + ["--image", "{repo}/data/images/dog.jpg", "--prompt", "dog"]},
        {"name": "tiny-heldout-a", "script": "sam3-reference.py",
         "args": TINY + ["--image", "{repo}/data/images/cam_high.jpg", "--prompt", "white sneaker"]},
        {"name": "tiny-heldout-b", "script": "sam3-reference.py",
         "args": TINY + ["--synthetic", "--prompt", "Red circles, NOT squares!"]},
        *[{"name": name, "script": "sam3-tracker-reference.py",
           "args": TREF + CLICK_IMAGES[name] + ["--clicks", clicks.replace("{", "{{").replace("}", "}}")]}
          for name, clicks in CLICKS.items()],   # braces doubled: the args go through str.format
        {"name": "random-net", "script": "sam3-reference.py",
         "args": TINY + ["--reinit", "7", "--synthetic", "--prompt", "Red circles, NOT squares!",
                         "--threshold", "0.1556"]},
        *[{"name": name, "script": "sam3-reference.py", "args": REF + args} for name, args in EXEMPLARS.items()],
        {"name": "tiny-ex-posneg", "script": "sam3-reference.py", "args": TINY + TINY_EX},
        {"name": "random-net-ex", "script": "sam3-reference.py",
         "args": TINY + ["--reinit", "7", "--synthetic", "--prompt", "Red circles, NOT squares!",
                         "--threshold", "0.1556", "--exemplar", "90,100,210,220,1",
                         "--exemplar", "300,100,500,260,0"]},
    ],
    "cases": _cases("sample", [], ["rope", "rpb"], mixed=True)
    + _cases("heldout-a", [], mixed=True)
    + _cases("heldout-b", [], mixed=True)
    + _cases("heldout-absent", [], mixed=True)
    + _cases("heldout-c", [], ["swap-queries"], mixed=True)
    + _cases("heldout-d", [], mixed=True)
    + _cases("sam30-sample", SAM30_ARGS)
    + _cases("sam30-heldout-a", SAM30_ARGS)
    + _cases("tiny-sample", TINY_ARGS)
    + _cases("tiny-heldout-a", TINY_ARGS)
    + _cases("tiny-heldout-b", TINY_ARGS)
    # FP32 only: the FP16 limits are calibrated on the real weights (verify.h); the random net's
    # O(1) weights amplify FP16 rounding by design (mask IoU 0.975 there), outside that regime.
    + _cases("random-net", RANDOM_ARGS, ["rope", "rpb"], fp16=False)
    # Exemplar boxes. Must fail: every box's label flipped (positive <-> negative).
    + _cases("ex-text-neg", [], ["flip-label"], mixed=True)
    + _cases("ex-boxes", [], ["flip-label"], mixed=True)
    + _cases("ex-text-posneg", [], mixed=True)
    + _cases("ex-heldout-a", [], mixed=True)
    + _cases("ex-heldout-c", [], mixed=True)
    + _cases("tiny-ex-posneg", TINY_ARGS)
    + _cases("random-net-ex", ["--variant", "tiny", "--ckpt", RANDOM_EX_CKPT], ["flip-label"], fp16=False)
    + _cases("click-sample", [], CLICK_MUTATIONS)
    + sum((_cases(name, []) for name in CLICKS if name != "click-sample"), []),
    "unit_tests": [
        {
            "name": "CLIP tokenizer ids vs HF tokenizers (test-sam3-tokenizer)",
            "target": "test-sam3-tokenizer",
            "args": ["data/tokenizers/sam3/tokenizer.json"],
            "data": "{repo}/data/verify/conformance/sam3/tokenizer-cases.txt",
            "make": "tokenizer-reference.py --out data/verify/conformance/sam3/tokenizer-cases.txt",
        }
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
