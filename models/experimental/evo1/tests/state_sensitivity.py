"""How much the official head's chunk depends on the state token (independent verifier).

Runs the official FlowmatchingActionHead (FP32, CPU) on a golden dump's context and noise,
with the state token (as the policy does), without it, and with the state of another robot
pose, and prints rel L2 of the final normalized chunks (masked dims).

    python models/experimental/evo1/tests/state_sensitivity.py DIR --evo1 Evo-1 [--ckpt DIR]

DIR is a dump of mint-reference.py or tests/golden.py; --evo1 a clone of
github.com/MINT-SJTU/Evo-1 (the reference environment of mint-reference.py).
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[4]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dump", type=Path, help="a folder with reference.safetensors")
    parser.add_argument(
        "--evo1", type=Path, required=True, help="a clone of github.com/MINT-SJTU/Evo-1"
    )
    parser.add_argument(
        "--ckpt", type=Path, default=ROOT / "data" / "ckpts" / "evo1" / "mint" / "LIBERO"
    )
    args = parser.parse_args()

    sys.path.insert(0, str(args.evo1 / "Evo_1"))
    from config import EvoConfig
    from model.action_head.flow_matching import FlowmatchingActionHead

    ref = load_file(str(args.dump / "reference.safetensors"))
    steps = ref["steps"].shape[0]
    cfg = json.loads((args.ckpt / "config.json").read_text(encoding="utf-8"))
    cfg.update(num_inference_timesteps=steps, device="cpu")
    head = FlowmatchingActionHead(config=EvoConfig.from_dict(cfg)).float().eval()
    sd = load_file(str(args.ckpt / "model.safetensors"))
    head.load_state_dict(
        {
            k[len("action_head.") :]: v.float()
            for k, v in sd.items()
            if k.startswith("action_head.")
        },
        strict=True,
    )
    mask = torch.zeros(1, 1200)
    mask.view(50, 24)[:, :7] = 1
    fused = ref["fused"].unsqueeze(0)
    noise = ref["noise"].reshape(1, 1200)

    def run(context, state):
        rand = torch.rand
        torch.rand = lambda *a, **k: (noise + 1) / 2
        try:
            with torch.no_grad():
                return head.get_action(context, state=state, action_mask=mask)
        finally:
            torch.rand = rand

    base = run(fused, ref["state"].unsqueeze(0))
    rel = (base.view(50, 24) - ref["actions_norm"]).norm() / ref["actions_norm"].norm()
    print("replay vs dump actions_norm rel", rel.item())
    head_state = head.state_encoder
    head.state_encoder = None
    no_state = run(fused, None)
    head.state_encoder = head_state
    pose = torch.tensor([[0.8, -0.8, 0.5, -0.5, 0.9, -0.9, 1.0, -1.0]])
    other = run(fused, torch.cat([pose, torch.zeros(1, 16)], 1))
    for name, x in [("state token omitted", no_state), ("other state", other)]:
        rel = ((x - base).norm() / base.norm()).item()
        print(f"{name:20} rel L2 {rel:.3e}  max {((x - base).abs().max()).item():.3e}")


if __name__ == "__main__":
    main()
