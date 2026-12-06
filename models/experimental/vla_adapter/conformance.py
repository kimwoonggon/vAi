"""VLA-Adapter conformance: the vAi port against the official OpenHelix code, vAi / EVA only.

    python models/experimental/vla_adapter/conformance.py static
    python models/experimental/vla_adapter/conformance.py reference \\
        --ref-python <venv>/bin/python --official <clone of OpenHelix-Team/VLA-Adapter>
    python models/experimental/vla_adapter/conformance.py parity
    python models/experimental/vla_adapter/conformance.py stamp-check --rev HEAD

reference needs the environment openhelix-reference.py lists (torch 2.2, transformers 4.40.1,
timm 0.9.10, ...); it downloads VLA-Adapter/LIBERO-Spatial-Pro from Hugging Face and runs the
official get_vla_action in FP32. parity runs demo-vla_adapter --verify on every golden dump in
FP16 and FP32, the must-fail mutations, and the determinism and device checks. See
python/tests/model_conformance.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
from model_conformance import main  # noqa: E402

REF = ["--vla-adapter", "{official}", "--out", "{out}"]

CONFIG = {
    "model": "vla_adapter",
    "title": "VLA-Adapter",
    "depends": ["models/experimental/vla_adapter", "models/common.h", "vai", "external/eva"],
    "allowed_subdirs": ["groups"],
    "targets": ["demo-vla_adapter", "test-vla_adapter"],
    "demo": "demo-vla_adapter",
    "raw_args": [],
    "corrupt_golden": "sample",
    "references": [
        # The official sample LIBERO-Spatial observation (two 224 x 224 views, its task and state).
        {"name": "sample", "script": "openhelix-reference.py", "args": REF},
        # Held out: other scenes, a capitalized task with punctuation, a state outside q01..q99
        # (the clip path) and a gripper that opens.
        {
            "name": "heldout-a",
            "script": "openhelix-reference.py",
            "prepare_images": {
                "size": 224,
                "src": ["data/images/cam_high.jpg", "data/images/cam_left_wrist.jpg"],
            },
            "args": REF
            + [
                "--images",
                "{in0}",
                "{in1}",
                "--task",
                "Open the top drawer, then close it",
                "--state",
                "0.4",
                "-0.6",
                "1.9",
                "3.5",
                "-0.2",
                "0.1",
                "0.09",
                "-0.09",
            ],
        },
        {
            "name": "heldout-b",
            "script": "openhelix-reference.py",
            "prepare_images": {
                "size": 224,
                "mirror": True,
                "src": ["data/images/dog.jpg", "data/images/paper_captured0.jpg"],
            },
            "args": REF
            + [
                "--images",
                "{in0}",
                "{in1}",
                "--task",
                "Put the bowl on the stove",
                "--state",
                "-0.05",
                "0.2",
                "1.1",
                "3.0",
                "0.3",
                "-0.4",
                "0.02",
                "-0.02",
            ],
        },
    ],
    "cases": [
        {"name": "sample FP16", "golden": "sample"},
        {"name": "sample FP32", "golden": "sample", "args": ["--fp32"]},
        {"name": "heldout-a FP16", "golden": "heldout-a"},
        {"name": "heldout-a FP32", "golden": "heldout-a", "args": ["--fp32"]},
        {"name": "heldout-b FP16", "golden": "heldout-b"},
        {"name": "heldout-b FP32", "golden": "heldout-b", "args": ["--fp32"]},
        # Mutations: a standard RoPE in the head, a dropped tanh gate. The checks must catch both.
        {
            "name": "mutation rope (must fail)",
            "golden": "sample",
            "args": ["--perturb", "rope"],
            "expect": "fail",
        },
        {
            "name": "mutation gate (must fail)",
            "golden": "heldout-a",
            "args": ["--perturb", "gate"],
            "expect": "fail",
        },
    ],
    "unit_tests": [
        {
            "name": "random-weight full network (test-vla_adapter)",
            "target": "test-vla_adapter",
            "data": "{repo}/data/verify/conformance/vla_adapter/random-net",
            "make": "random-net-reference.py --vla-adapter <clone> --out data/verify/conformance/vla_adapter/random-net",
        }
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
