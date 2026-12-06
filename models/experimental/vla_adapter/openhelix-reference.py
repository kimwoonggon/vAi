"""Saves what the official VLA-Adapter code computes, for demo-vla_adapter --verify to compare with.

    git clone https://github.com/OpenHelix-Team/VLA-Adapter          # MIT
    pip install torch==2.2.0 torchvision==0.17.0 timm==0.9.10 transformers==4.40.1 tokenizers==0.19.1 \
                numpy==1.26.4 tensorflow==2.15.0 safetensors pillow json-numpy requests msgpack msgpack-numpy
    python openhelix-weights-convertor.py                             # assets -> data/ckpts/vla_adapter/...
    python openhelix-reference.py --vla-adapter VLA-Adapter --out DIR [--obs PKL | --images A B --state ... --task ...]
    python openhelix-reference.py --vla-adapter VLA-Adapter --out DIR --block-test

The model is the official one: prismatic/extern/hf/modeling_prismatic.py's
OpenVLAForActionPrediction (the classes experiments/robot/openvla_utils.py:get_vla registers
for a local checkpoint), loaded with from_pretrained from the HF snapshot of
VLA-Adapter/LIBERO-Spatial-Pro; L1RegressionActionHead(use_pro_version=True) and
ProprioProjector loaded from the two .pt files with load_state_dict (strict). The policy step is
experiments/robot/openvla_utils.py:get_vla_action itself (center crop, the Qwen chat prompt,
PrismaticProcessor, q01/q99 proprio normalization, predict_action) under the LIBERO eval's
GenerateConfig (2 images, center_crop, use_proprio, L1 regression, Pro head), and the action the
env receives is run_libero_eval.process_action's (gripper to {-1, +1}, sign flipped).

Default input: experiments/robot/libero/sample_libero_spatial_observation.pkl, the official
sample LIBERO-Spatial observation (two 224 x 224 views as prepare_observation leaves them, the
8-dim state, the task). It is read with an unpickler that admits numpy arrays only.

What is changed, and why:
  - FP32 on the CPU. get_vla loads BF16 and get_vla_action casts the pixels to BF16; both are
    off here, so the reference is the FP32 math the BF16 checkpoint describes (FP32 holds BF16
    exactly). The same goes for two casts inside the policy: _regression_or_discrete_prediction
    casts the action-query hidden states to BF16 before they reach the head, and
    L1RegressionActionHead.predict_action casts the proprio to BF16. Every .to(torch.bfloat16)
    is a no-op while the policy runs (bf16_casts_off). The effect of the hidden-state cast alone
    is measured and printed (actions_norm_bf16cast in the dump).
  - Attention: transformers 4.40.1 picks SDPA for Qwen2 (printed). The sequence is never padded
    (attention_mask all ones), so SDPA and eager only differ by rounding; no masked-row
    question arises (unlike Evo-1's flash-attn).

DIR gets image0.png, image1.png (the two views exactly as handed to get_vla_action), task.txt and
reference.safetensors, all FP32:
    proprio_raw     [8]               the robot state as given
    proprio         [8]               q01 / q99 normalized, clipped
    pixels          [2, 6, 224, 224]  per view: DINOv2-normalized RGB, then SigLIP-normalized RGB
    input_ids       [P]               the tokenized chat prompt (no BOS: Qwen2.5 adds none)
    llm_ids         [P + 65]          input_ids + 64 action placeholders (1) + the stop id (2)
    layout          [4]               P, NUM_PATCHES, the first action row of the head, sequence N
    dino            [2, 256, 1024]    DINOv2 block 22 output (second to last), prefix rows dropped
    siglip          [2, 256, 1152]    SigLIP block 25 output (second to last)
    projector       [512, 896]        the fused-GELU MLP's output
    embeds          [N, 896]          the LLM's inputs_embeds (row 0, patches, prompt, queries, stop)
    hidden_{0,1,12,23,24} [N, 896]    HF hidden_states[k]: k = 0 the embeddings, k = 24 after the
                                      final RMSNorm
    head_input      [25, 576, 896]    multi_layer_hidden_states: per hidden state, 512 task rows
                                      then 64 action rows
    proprio_token   [896]             ProprioProjector's output
    head_x0         [8, 896]          relu(fc1(layer_norm1(zeros)))
    head_blocks     [24, 8, 896]      every MLPResNetBlock_Pro's output
    actions_norm    [8, 7]            the head's output
    actions         [8, 7]            q01 / q99 unnormalized (gripper passed through: mask false)
    actions_env     [8, 7]            process_action: gripper 2x - 1, sign, flipped
    actions_norm_bf16cast [8, 7]      the head's output with the official BF16 cast of h_a kept

--official-bf16 runs the step as published instead (BF16 weights, every cast kept) and writes
bf16/official_bf16.safetensors (actions_norm, actions), printing how far it sits from the FP32 reference.

--block-test writes DIR/block/block_test.safetensors instead: one MLPResNetBlock_Pro with random weights
(seed 0, gating_factor 0.7 so tanh(g) is not 0) and random inputs, its output, and the output
of the same block with a standard (half-split, single-angle) RoPE for contrast. It pins the
block's interleaved RoPE, the gate and the [self | adapter | task] softmax down on their own.
"""

import argparse
import contextlib
import importlib
import json
import os
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[3]


def import_official(repo: Path):
    """The official modules, without prismatic/__init__.py (it pulls the training stack)."""
    sys.path.insert(0, str(repo))
    for name in [
        "prismatic",
        "prismatic.extern",
        "prismatic.extern.hf",
        "prismatic.models",
        "prismatic.training",
        "prismatic.vla",
        "experiments",
        "experiments.robot",
    ]:
        module = types.ModuleType(name)
        module.__path__ = [str(repo / name.replace(".", "/"))]
        sys.modules[name] = module
    constants = importlib.import_module("prismatic.vla.constants")
    # openvla_utils imports NormalizationType from the RLDS pipeline; it is the constants' enum.
    for name in [
        "prismatic.vla.datasets",
        "prismatic.vla.datasets.rlds",
        "prismatic.vla.datasets.rlds.utils",
    ]:
        sys.modules[name] = types.ModuleType(name)
    data_utils = types.ModuleType("prismatic.vla.datasets.rlds.utils.data_utils")
    data_utils.NormalizationType = constants.NormalizationType
    sys.modules[data_utils.__name__] = data_utils
    return constants


@contextlib.contextmanager
def bf16_casts_off():
    """Every Tensor.to(torch.bfloat16) is a no-op (the FP32 reference)."""
    original = torch.Tensor.to

    def to(self, *args, **kwargs):
        if kwargs.get("dtype") is torch.bfloat16:
            kwargs.pop("dtype")
        args = tuple(a for a in args if a is not torch.bfloat16)
        if not args and not kwargs:
            return self
        return original(self, *args, **kwargs)

    torch.Tensor.to = to
    try:
        yield
    finally:
        torch.Tensor.to = original


def load_obs(path: Path) -> dict:
    allowed = {
        ("numpy.core.numeric", "_frombuffer"),
        ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
    }

    class NumpyOnly(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allowed:
                return getattr(importlib.import_module(module), name)
            raise pickle.UnpicklingError(f"refused {module}.{name}")

    with open(path, "rb") as f:
        return NumpyOnly(f).load()


def block_test(args) -> None:
    import_official(args.vla_adapter)
    from prismatic.models import action_heads as heads

    torch.manual_seed(0)
    dim = 896
    block = heads.MLPResNetBlock_Pro(dim).float().eval()
    with torch.no_grad():
        for name, p in block.named_parameters():
            if name.endswith("weight") and p.dim() == 2:
                p.copy_(torch.randn_like(p) / np.sqrt(p.shape[1]))
            elif name.startswith("ffn.0"):
                p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.1 * torch.randn_like(p))
        block.gating_factor.fill_(0.7)
    x = torch.randn(1, 8, dim)
    h_a = torch.randn(1, 64, dim)
    p = torch.randn(1, 1, dim)
    h_t = torch.randn(1, 512, dim)
    with torch.no_grad():
        out = block(x, h_a=h_a, h_t=h_t, p=p)

        # The same block with a standard half-split RoPE (one angle per pair), for contrast.
        def apply_rope_std(q, k, cos, sin):
            cos, sin = cos[None, None], sin[None, None]

            def rot(t):
                a, b = t.chunk(2, dim=-1)
                return torch.cat((-b, a), dim=-1)

            return q * cos + rot(q) * sin, k * cos + rot(k) * sin

        official = heads.apply_rope
        heads.apply_rope = apply_rope_std
        out_std = block(x, h_a=h_a, h_t=h_t, p=p)
        heads.apply_rope = official

    tensors = {f"block.{k}": v.detach().float().contiguous() for k, v in block.state_dict().items()}
    tensors.update(x=x[0], h_a=h_a[0], p=p[0], h_t=h_t[0], out=out[0], out_std_rope=out_std[0])
    (args.out / "block").mkdir(parents=True, exist_ok=True)
    save_file(
        {k: v.contiguous() for k, v in tensors.items()},
        args.out / "block" / "block_test.safetensors",
    )
    rel = ((out - out_std).norm() / out.norm()).item()
    print(
        f"block test: out {tuple(out.shape)}, |out| {out.norm():.3f}, standard RoPE differs by rel L2 {rel:.3e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--vla-adapter",
        type=Path,
        required=True,
        help="a clone of github.com/OpenHelix-Team/VLA-Adapter",
    )
    parser.add_argument("--repo", default="VLA-Adapter/LIBERO-Spatial-Pro")
    parser.add_argument(
        "--snapshot", type=Path, help="a local folder with the repo's files (default: the HF cache)"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--obs", type=Path, help="default: the repo's sample_libero_spatial_observation.pkl"
    )
    parser.add_argument(
        "--images", type=Path, nargs=2, help="third-person and wrist view instead of --obs"
    )
    parser.add_argument("--state", type=float, nargs=8)
    parser.add_argument("--task")
    parser.add_argument("--block-test", action="store_true")
    parser.add_argument(
        "--official-bf16",
        action="store_true",
        help="the deployment as published (BF16 weights, every cast on); writes official_bf16.safetensors",
    )
    args = parser.parse_args()
    if args.block_test:
        block_test(args)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    sys.argv.append("libero")  # prismatic.vla.constants picks its platform from the command line
    constants = import_official(args.vla_adapter)
    assert (
        constants.NUM_ACTIONS_CHUNK == 8
        and constants.ACTION_DIM == 7
        and constants.NUM_TOKENS == 64
    )

    from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
    from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
    from prismatic.extern.hf.processing_prismatic import PrismaticProcessor
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector
    from experiments.robot import openvla_utils
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action

    if args.snapshot is None:
        from huggingface_hub import snapshot_download

        args.snapshot = Path(snapshot_download(args.repo, local_files_only=True))
    snapshot = args.snapshot
    print("snapshot:", snapshot)

    # get_vla, FP32: the classes it registers for a local checkpoint, then from_pretrained
    from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor
    from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)
    dtype = torch.bfloat16 if args.official_bf16 else torch.float32
    casts = contextlib.nullcontext if args.official_bf16 else bf16_casts_off
    vla = OpenVLAForActionPrediction.from_pretrained(
        snapshot, torch_dtype=dtype, low_cpu_mem_usage=False
    )
    vla.vision_backbone.set_num_images_in_input(2)
    vla.set_version("vla-adapter")
    vla.eval()
    vla.norm_stats = json.loads((snapshot / "dataset_statistics.json").read_text())
    print("attention:", vla.language_model.config._attn_implementation)
    processor = AutoProcessor.from_pretrained(snapshot, trust_remote_code=False)  # get_processor
    print("pixel normalization:", processor.image_processor.tvf_normalize_params)

    def load_component(module, name):
        state = torch.load(snapshot / name, map_location="cpu", weights_only=True)
        module.load_state_dict(
            {k.removeprefix("module."): v.to(dtype) for k, v in state.items()}, strict=True
        )
        return module.to(dtype).eval()

    proprio_projector = load_component(
        ProprioProjector(llm_dim=896, proprio_dim=8), "proprio_projector--checkpoint.pt"
    )
    action_head = load_component(
        L1RegressionActionHead(input_dim=896, hidden_dim=896, action_dim=7, use_pro_version=True),
        "action_head--checkpoint.pt",
    )

    # Inputs
    if args.images:
        views = [np.array(Image.open(p).convert("RGB")) for p in args.images]
        obs = {
            "full_image": views[0],
            "wrist_image": views[1],
            "state": np.array(args.state, dtype=np.float64),
            "task_description": args.task,
        }
    else:
        obs = load_obs(
            args.obs
            or args.vla_adapter / "experiments/robot/libero/sample_libero_spatial_observation.pkl"
        )
        if args.state:
            obs["state"] = np.array(args.state, dtype=np.float64)
        if args.task:
            obs["task_description"] = args.task
    task = obs["task_description"]
    Image.fromarray(obs["full_image"]).save(args.out / "image0.png")
    Image.fromarray(obs["wrist_image"]).save(args.out / "image1.png")
    (args.out / "task.txt").write_text(task, encoding="utf-8")
    proprio_raw = torch.tensor(obs["state"], dtype=torch.float32)

    cfg = types.SimpleNamespace(
        num_images_in_input=2,
        center_crop=True,
        use_proprio=True,
        unnorm_key="libero_spatial_no_noops",
        num_open_loop_steps=8,
    )

    # Recorders
    rec = {"dino": [], "siglip": [], "blocks": []}
    vb = vla.vision_backbone
    vb.featurizer.register_forward_hook(lambda m, i, o: rec["dino"].append(o[0].detach().clone()))
    vb.fused_featurizer.register_forward_hook(
        lambda m, i, o: rec["siglip"].append(o[0].detach().clone())
    )
    vla.projector.register_forward_hook(
        lambda m, i, o: rec.__setitem__("projector", o[0].detach().clone())
    )

    def lm_hook(module, a, kwargs, output):
        rec["embeds"] = kwargs["inputs_embeds"][0].detach().clone()
        rec["hidden"] = [h[0].detach().clone() for h in output.hidden_states]

    vla.language_model.register_forward_hook(lm_hook, with_kwargs=True)
    proprio_projector.register_forward_hook(
        lambda m, i, o: rec.__setitem__("proprio_token", o[0].detach().clone())
    )
    head = action_head.model
    head.relu.register_forward_hook(
        lambda m, i, o: rec.__setitem__("head_x0", o[0].detach().clone())
    )
    for blk in head.mlp_resnet_blocks:
        blk.register_forward_hook(lambda m, i, o: rec["blocks"].append(o[0].detach().clone()))

    predict = vla.predict_action

    def record_predict(*a, **k):
        rec["input_ids"] = k["input_ids"][0].clone()
        rec["pixels"] = k["pixel_values"][0].clone()
        rec["proprio"] = torch.tensor(k["proprio"], dtype=torch.float32)
        return predict(*a, **k)

    vla.predict_action = record_predict
    head_predict = action_head.predict_action

    def record_head(hidden, **k):
        rec["head_input"] = hidden[0].detach().clone()
        out = head_predict(hidden, **k)
        rec["actions_norm"] = out[0].detach().float().clone()
        return out

    action_head.predict_action = record_head

    with torch.no_grad(), casts():
        actions = openvla_utils.get_vla_action(
            cfg,
            vla,
            processor,
            dict(obs),
            task,
            action_head=action_head,
            proprio_projector=proprio_projector,
            use_film=False,
            use_minivlm=True,
        )
    actions = np.stack(actions)
    actions_env = np.stack(
        [invert_gripper_action(normalize_gripper_action(a, binarize=True)) for a in actions]
    )
    if args.official_bf16:
        official = {
            "actions_norm": rec["actions_norm"].reshape(8, 7),
            "actions": torch.from_numpy(actions),
        }
        (args.out / "bf16").mkdir(
            exist_ok=True
        )  # its own folder: vai::Checkpoint reads every file of one
        save_file(
            {k: v.float().contiguous() for k, v in official.items()},
            args.out / "bf16" / "official_bf16.safetensors",
        )
        reference = args.out / "reference.safetensors"
        if reference.exists():
            from safetensors.torch import load_file

            fp32 = load_file(str(reference))["actions_norm"]
            d = (official["actions_norm"] - fp32).abs()
            rel = (d.norm() / fp32.norm()).item()
            print(
                f"official BF16 deployment vs the FP32 reference: normalized chunk max |diff| {d.max().item():.3e}, "
                f"rel L2 {rel:.3e}"
            )
        print("normalized actions (BF16)\n", official["actions_norm"].numpy())
        return

    # The official BF16 cast of the action-query hidden states, alone
    hidden_cast = rec["head_input"].clone()
    hidden_cast[:, 512:] = hidden_cast[:, 512:].to(torch.bfloat16).float()
    with torch.no_grad(), bf16_casts_off():
        cast_out = head_predict(
            hidden_cast[None], proprio=rec["proprio"], proprio_projector=proprio_projector
        )[0]
    actions_norm = rec["actions_norm"].reshape(8, 7)
    cast_out = cast_out.reshape(8, 7)

    P = rec["input_ids"].numel()
    num_patches = 512
    first_action_row = num_patches + (P - 1)  # NUM_PATCHES + NUM_PROMPT_TOKENS
    N = rec["embeds"].shape[0]
    assert N == P + num_patches + 65, (N, P)
    llm_ids = torch.cat([rec["input_ids"], torch.ones(64, dtype=torch.long), torch.tensor([2])])

    # head_input rows are the hidden states' rows [0, 512) and [first_action_row, +64): check.
    for k in [0, 12, 24]:
        h = rec["hidden"][k]
        assert torch.equal(rec["head_input"][k, :512], h[:512])
        assert torch.equal(rec["head_input"][k, 512:], h[first_action_row : first_action_row + 64])
    print(
        f"prompt tokens P = {P}, sequence N = {N}, task rows [0, 512), action rows [{first_action_row}, "
        f"{first_action_row + 64}) (the action queries sit at [{num_patches + P}, {num_patches + P + 64}))"
    )

    reference = {
        "proprio_raw": proprio_raw,
        "proprio": rec["proprio"],
        "pixels": rec["pixels"].reshape(2, 6, 224, 224),
        "input_ids": rec["input_ids"],
        "llm_ids": llm_ids,
        "layout": torch.tensor([P, num_patches, first_action_row, N]),
        "dino": torch.stack(rec["dino"]),
        "siglip": torch.stack(rec["siglip"]),
        "projector": rec["projector"],
        "embeds": rec["embeds"],
        **{f"hidden_{k}": rec["hidden"][k] for k in [0, 1, 12, 23, 24]},
        "head_input": rec["head_input"],
        "proprio_token": rec["proprio_token"],
        "head_x0": rec["head_x0"],
        "head_blocks": torch.stack(rec["blocks"][:24]),  # the policy step's, not the cast run's
        "actions_norm": actions_norm,
        "actions": torch.from_numpy(actions),
        "actions_env": torch.from_numpy(actions_env),
        "actions_norm_bf16cast": cast_out,
    }
    reference = {k: v.float().contiguous().clone() for k, v in reference.items()}
    save_file(
        reference,
        args.out / "reference.safetensors",
        metadata={"attn": vla.language_model.config._attn_implementation},
    )
    for key, value in reference.items():
        print(f"{key:22} {list(value.shape)}")
    tok = processor.tokenizer
    print("prompt:", repr(tok.decode(rec["input_ids"])))
    np.set_printoptions(precision=5, suppress=True, linewidth=150)
    print("normalized actions\n", actions_norm.numpy())
    print("actions\n", actions)
    print("env actions (gripper processed)\n", actions_env)
    d = (cast_out - actions_norm).abs().max().item()
    print(f"official BF16 cast of h_a alone moves the normalized actions by max |diff| {d:.3e}")


if __name__ == "__main__":
    main()
