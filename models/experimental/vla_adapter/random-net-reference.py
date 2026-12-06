"""Random-weight reference for test-vla_adapter (the whole policy network, reduced).

    python random-net-reference.py --vla-adapter VLA-Adapter --out DIR

The official classes (prismatic/extern/hf/modeling_prismatic.py OpenVLAForActionPrediction,
prismatic/models/action_heads.py L1RegressionActionHead(use_pro_version=True),
prismatic/models/projectors.py ProprioProjector), built from the LIBERO-Spatial-Pro config with
three changes so that random weights stay small on disk:
  - each TIMM tower has depth 3 (timm.create_model is wrapped), so Prismatic reads block 1
    (get_intermediate_layers n = {depth - 2}) and the port runs 2 blocks;
  - the Qwen2 vocabulary is 2048 rows (prompt ids are drawn below it);
  - nothing else: Qwen2.5 keeps its 24 layers (the head needs 24 hidden states), the head
    its 24 Pro blocks, the dims are the real ones.
Every parameter is random (seed 0), LayerScale and the gates included, rounded to BF16 so the
checkpoint (BF16, as published) holds exactly what the FP32 reference computed with.

DIR/ckpt/weights.safetensors   the official key names, as openhelix-weights.h reads them
DIR/P<n>/reference.safetensors one policy step per prompt length n (vla.predict_action itself):
    pixels [2, 6, 224, 224] random, input_ids [P] random below 2048, proprio [8] in [-1, 1],
    and the stages openhelix-reference.py saves (dino, siglip, projector, embeds, hidden_*,
    proprio_token, head_x0, head_blocks, actions_norm, layout).
The prompt length moves the head's action rows (512 + P - 1), so each P is its own test.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module  # noqa: E402

ref = import_module("openhelix-reference")

VOCAB = 2048
DEPTH = 3


def randomize(module: torch.nn.Module, gen: torch.Generator) -> None:
    with torch.no_grad():
        for name, p in module.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            r = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
            if leaf == "gating_factor":
                p.copy_(0.3 + 0.6 * torch.rand(p.shape, generator=gen))
            elif leaf == "scale_factor":  # LayerScale: far from 1e-5 init, far from 1
                p.copy_(0.5 + 0.2 * r(p.shape))
            elif (
                p.dim() >= 2
                and leaf == "weight"
                and "embed_tokens" not in name
                and "action_queries" not in name
            ):
                fan_in = int(np.prod(p.shape[1:]))
                p.copy_(r(p.shape) / np.sqrt(fan_in))
            elif leaf == "weight" and p.dim() == 1:  # norms
                p.copy_(1.0 + 0.1 * r(p.shape))
            elif leaf == "bias":
                p.copy_(0.1 * r(p.shape))
            else:  # embeddings, class / register tokens, position tables
                p.copy_(0.5 * r(p.shape))
            p.copy_(p.to(torch.bfloat16).float())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vla-adapter", type=Path, required=True)
    parser.add_argument("--repo", default="VLA-Adapter/LIBERO-Spatial-Pro")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prompts", type=int, nargs="+", default=[12, 40, 77])
    args = parser.parse_args()

    sys.argv.append("libero")
    ref.import_official(args.vla_adapter)
    import timm
    from huggingface_hub import snapshot_download
    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector

    snapshot = Path(snapshot_download(args.repo, local_files_only=True))
    config = OpenVLAConfig.from_pretrained(snapshot)
    config.text_config.vocab_size = VOCAB
    create = timm.create_model
    timm.create_model = lambda *a, **k: create(*a, **{**k, "depth": DEPTH})
    try:
        vla = OpenVLAForActionPrediction(config).float().eval()
    finally:
        timm.create_model = create
    assert len(vla.vision_backbone.featurizer.blocks) == DEPTH
    vla.vision_backbone.set_num_images_in_input(2)
    vla.norm_stats = json.loads((snapshot / "dataset_statistics.json").read_text())
    print("attention:", vla.language_model.config._attn_implementation)
    proprio_projector = ProprioProjector(llm_dim=896, proprio_dim=8).float().eval()
    action_head = (
        L1RegressionActionHead(input_dim=896, hidden_dim=896, action_dim=7, use_pro_version=True)
        .float()
        .eval()
    )

    gen = torch.Generator().manual_seed(0)
    for m in (vla, proprio_projector, action_head):
        randomize(m, gen)

    weights = {k: v for k, v in vla.state_dict().items()}
    weights.update(
        {f"action_head.{k}": v for k, v in action_head.state_dict().items() if "film_gen" not in k}
    )
    weights.update({f"proprio_projector.{k}": v for k, v in proprio_projector.state_dict().items()})
    (args.out / "ckpt").mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.to(torch.bfloat16).contiguous() for k, v in weights.items()},
        args.out / "ckpt" / "weights.safetensors",
    )
    print(f"checkpoint: {len(weights)} tensors")

    rec = {}
    vb = vla.vision_backbone
    vb.featurizer.register_forward_hook(
        lambda m, i, o: rec.setdefault("dino", []).append(o[0].clone())
    )
    vb.fused_featurizer.register_forward_hook(
        lambda m, i, o: rec.setdefault("siglip", []).append(o[0].clone())
    )
    vla.projector.register_forward_hook(lambda m, i, o: rec.__setitem__("projector", o[0].clone()))

    def lm_hook(module, a, kwargs, output):
        rec["embeds"] = kwargs["inputs_embeds"][0].clone()
        rec["hidden"] = [h[0].clone() for h in output.hidden_states]

    vla.language_model.register_forward_hook(lm_hook, with_kwargs=True)
    proprio_projector.register_forward_hook(
        lambda m, i, o: rec.__setitem__("proprio_token", o[0].clone())
    )
    head = action_head.model
    head.relu.register_forward_hook(lambda m, i, o: rec.__setitem__("head_x0", o[0].clone()))
    for blk in head.mlp_resnet_blocks:
        blk.register_forward_hook(lambda m, i, o: rec.setdefault("blocks", []).append(o[0].clone()))
    head_predict = action_head.predict_action

    def record_head(hidden, **k):
        rec["head_input"] = hidden[0].clone()
        out = head_predict(hidden, **k)
        rec["actions_norm"] = out[0].float().clone()
        return out

    action_head.predict_action = record_head

    for P in args.prompts:
        rec.clear()
        g = torch.Generator().manual_seed(1000 + P)
        input_ids = torch.randint(3, VOCAB, (1, P), generator=g)
        pixels = torch.randn(1, 12, 224, 224, generator=g)
        proprio = (2 * torch.rand(8, generator=g) - 1).numpy()
        with torch.no_grad(), ref.bf16_casts_off():
            vla.predict_action(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                pixel_values=pixels,
                unnorm_key="libero_spatial_no_noops",
                do_sample=False,
                proprio=proprio,
                proprio_projector=proprio_projector,
                action_head=action_head,
            )
        N = rec["embeds"].shape[0]
        first = 512 + P - 1
        for k in (1, 12, 24):
            assert torch.equal(rec["head_input"][k, 512:], rec["hidden"][k][first : first + 64])
        out = {
            "proprio_raw": torch.from_numpy(proprio).float(),
            "proprio": torch.from_numpy(proprio).float(),
            "pixels": pixels.reshape(2, 6, 224, 224),
            "input_ids": input_ids[0],
            "layout": torch.tensor([P, 512, first, N]),
            "dino": torch.stack(rec["dino"]),
            "siglip": torch.stack(rec["siglip"]),
            "projector": rec["projector"],
            "embeds": rec["embeds"],
            **{f"hidden_{k}": rec["hidden"][k] for k in (0, 1, 12, 23, 24)},
            "proprio_token": rec["proprio_token"],
            "head_x0": rec["head_x0"],
            "head_blocks": torch.stack(rec["blocks"][:24]),
            "actions_norm": rec["actions_norm"].reshape(8, 7),
        }
        d = args.out / f"P{P}"
        d.mkdir(parents=True, exist_ok=True)
        save_file(
            {k: v.float().contiguous().clone() for k, v in out.items()}, d / "reference.safetensors"
        )
        norms = {
            k: f"{out[k].norm().item() / np.sqrt(out[k].numel()):.3g}"
            for k in ("dino", "siglip", "hidden_12", "hidden_24", "head_blocks", "actions_norm")
        }
        print(f"P {P}: N {N}, action rows from {first}; rms {norms}")


if __name__ == "__main__":
    main()
