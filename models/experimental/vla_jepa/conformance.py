"""VLA-JEPA conformance: the vAi port against LeRobot's VLA-JEPA, vAi / EVA only.

    python models/experimental/vla_jepa/conformance.py static
    python models/experimental/vla_jepa/conformance.py reference --ref-python <venv>/bin/python
    python models/experimental/vla_jepa/conformance.py parity
    python models/experimental/vla_jepa/conformance.py stamp-check --rev HEAD

reference needs the environment lerobot-reference.py lists (LeRobot >= 0.7.1 with the
vla_jepa extra); it downloads lerobot/VLA-JEPA-LIBERO from Hugging Face and runs LeRobot's
policy, pre- and post-processor in FP32, and builds the random-weight block references.
parity runs demo-vla_jepa --verify on every golden dump in FP16 and FP32, a corrupted-golden
negative control, the determinism and device checks, and test-vla_jepa-blocks. See
python/tests/model_conformance.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python" / "tests"))
from model_conformance import main  # noqa: E402

CONFIG = {
    "model": "vla_jepa",
    "title": "VLA-JEPA",
    "depends": [
        "models/experimental/vla_jepa",
        "models/experimental/gr00t17",
        "models/common.h",
        "vai",
        "external/eva",
    ],
    "allowed_subdirs": ["groups"],
    "targets": ["demo-vla_jepa", "test-vla_jepa-blocks"],
    "demo": "demo-vla_jepa",
    "raw_args": [],
    "corrupt_golden": "sample",
    "references": [
        # The repo's two camera views with the default task and state.
        {"name": "sample", "script": "lerobot-reference.py", "args": ["--out", "{out}"]},
        # Held out: other scenes and wording, another state.
        {
            "name": "heldout-a",
            "script": "lerobot-reference.py",
            "prepare_images": {
                "size": 224,
                "src": ["data/images/dog.jpg", "data/images/paper_captured0.jpg"],
            },
            "args": [
                "{in0}",
                "{in1}",
                "--out",
                "{out}",
                "--task",
                "Pick up the red cup, then put it in the basket",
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
        {
            "name": "heldout-b",
            "script": "lerobot-reference.py",
            "prepare_images": {
                "size": 224,
                "mirror": True,
                "src": ["data/images/cam_left_wrist.jpg", "data/images/cam_high.jpg"],
            },
            "args": [
                "{in0}",
                "{in1}",
                "--out",
                "{out}",
                "--task",
                "close the microwave door",
                "--seed",
                "7",
                "--state",
                "-0.20",
                "0.15",
                "1.25",
                "3.30",
                "-0.35",
                "0.10",
                "0.00",
                "0.00",
            ],
        },
        # Random-weight block references for test-vla_jepa-blocks (float64 PyTorch).
        {"name": "blocks", "script": "block-test-reference.py", "args": ["--out", "{out}"]},
    ],
    "cases": [
        {"name": "sample FP16", "golden": "sample"},
        {"name": "sample FP32", "golden": "sample", "args": ["--fp32"]},
        {"name": "heldout-a FP16", "golden": "heldout-a"},
        {"name": "heldout-a FP32", "golden": "heldout-a", "args": ["--fp32"]},
        {"name": "heldout-b FP16", "golden": "heldout-b"},
        {"name": "heldout-b FP32", "golden": "heldout-b", "args": ["--fp32"]},
    ],
    "unit_tests": [
        {
            "name": "random-weight blocks (test-vla_jepa-blocks)",
            "target": "test-vla_jepa-blocks",
            "data": "{repo}/data/verify/conformance/vla_jepa/blocks",
        }
    ],
}

if __name__ == "__main__":
    sys.exit(main(CONFIG))
