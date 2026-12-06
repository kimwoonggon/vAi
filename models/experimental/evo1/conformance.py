"""Evo-1 conformance: the vAi port against the official MINT-SJTU code, vAi / EVA only.

    python models/experimental/evo1/conformance.py static
    python models/experimental/evo1/conformance.py reference \\
        --ref-python <venv>/bin/python --official <clone of MINT-SJTU/Evo-1>
    python models/experimental/evo1/conformance.py parity
    python models/experimental/evo1/conformance.py stamp-check --rev HEAD

reference needs the environment mint-reference.py lists (torch 2.5.1, transformers 4.39) and
the converted checkpoint (prepare-assets.py: MINT-SJTU/Evo1_LIBERO from Hugging Face). The
golden runs are tests/golden.py: the official EVO1 in FP32 with the flash-attn varlen semantics
the official inference has. parity runs demo-evo1 --verify on every golden dump in FP16 and
FP32, the must-fail mutations and a corrupted-golden control, the determinism and device
checks, and test-evo1-blocks. See python/tests/model_conformance.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
from model_conformance import main  # noqa: E402

GOLDEN = "tests/golden.py"
REF = ["--evo1", "{official}", "--out", "{out}"]

CONFIG = {
    "model": "evo1",
    "title": "Evo-1",
    "depends": [
        "models/experimental/evo1",
        "models/experimental/gr00t17",
        "models/common.h",
        "vai",
        "external/eva",
    ],
    "allowed_subdirs": ["groups", "tests"],
    "targets": ["demo-evo1", "test-evo1-blocks"],
    "demo": "demo-evo1",
    "raw_args": [],
    "corrupt_golden": "sample",
    "references": [
        # The repo's two camera views, the server's 50 steps.
        {"name": "sample", "script": GOLDEN, "args": REF},
        # Held out: other scenes, 32 steps.
        {
            "name": "heldout-a",
            "script": GOLDEN,
            "prepare_images": {
                "size": 448,
                "src": ["data/images/dog.jpg", "data/images/paper_captured0.jpg"],
            },
            "args": [
                "{in0}",
                "{in1}",
                *REF,
                "--steps",
                "32",
                "--task",
                "Put the red mug on the left plate",
                "--state",
                "0.12",
                "-0.30",
                "0.95",
                "2.80",
                "0.40",
                "-0.25",
                "0.04",
                "-0.04",
            ],
        },
        # Held out: three views (the third camera live), mirrored.
        {
            "name": "heldout-b",
            "script": GOLDEN,
            "prepare_images": {
                "size": 448,
                "mirror": True,
                "src": [
                    "data/images/cam_high.jpg",
                    "data/images/cam_left_wrist.jpg",
                    "data/images/cam_right_wrist.jpg",
                ],
            },
            "args": [
                "{in0}",
                "{in1}",
                "{in2}",
                *REF,
                "--task",
                "open the top drawer of the cabinet",
                "--seed",
                "3",
            ],
        },
        # Random-weight block references for test-evo1-blocks.
        {
            "name": "blocks",
            "script": "tests/blocks.py",
            "args": ["--evo1", "{official}", "--out", "{out}"],
        },
    ],
    "cases": [
        {"name": "sample FP16", "golden": "sample"},
        {"name": "sample FP32", "golden": "sample", "args": ["--fp32"]},
        {"name": "heldout-a FP16 (32 steps)", "golden": "heldout-a", "args": ["--steps", "32"]},
        {
            "name": "heldout-a FP32 (32 steps)",
            "golden": "heldout-a",
            "args": ["--steps", "32", "--fp32"],
        },
        {"name": "heldout-b FP16 (3 views)", "golden": "heldout-b"},
        # Mutations: LayerScale skipped, the step table one row off. The checks must catch both.
        {
            "name": "mutation layerscale (must fail)",
            "golden": "sample",
            "args": ["--perturb", "layerscale"],
            "expect": "fail",
        },
        {
            "name": "mutation timerow (must fail)",
            "golden": "heldout-a",
            "args": ["--steps", "32", "--perturb", "timerow"],
            "expect": "fail",
        },
    ],
    "unit_tests": [
        {
            "name": "random-weight blocks (test-evo1-blocks)",
            "target": "test-evo1-blocks",
            "data": "{repo}/data/verify/conformance/evo1/blocks",
        }
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
