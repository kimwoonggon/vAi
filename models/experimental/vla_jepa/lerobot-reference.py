"""Saves what LeRobot's VLA-JEPA computes, for demo-vla_jepa --verify to compare with.

    pip install "lerobot[vla_jepa]"   # LeRobot >= 0.7.1 (git main), transformers 5.x, diffusers
    python lerobot-reference.py --out DIR [--task TEXT] [--state s0 .. s7] [image image2]

The policy, its pre- and post-processor and the sampler are LeRobot's own. It runs in
FP32 on the CPU: the checkpoint is BF16, which FP32 holds exactly. LeRobot wraps the
Qwen pass in a BF16 autocast on CPU and CUDA; it is turned off here so the reference is
the FP32 math the checkpoint describes, not one rounding of it.

The world model (V-JEPA 2 encoder and predictor) is training-only: it is left out, so
its tensors in the checkpoint go unread, and Qwen3-VL is built from its config alone,
every tensor coming from the policy's checkpoint.

DIR gets image0.png, image1.png (the inputs, decoded once so both sides read the same
pixels), task.txt and reference.safetensors, all FP32:
    pixels          [2, 3, 256, 256]   what the ViT reads: the views area-resized to 224,
                                       bicubic-resized to 256 by Qwen's processor, in [-1, 1]
    prompt_ids      [T]                the chat prompt's ids, images expanded
    state_raw       [8]                the robot's state as given
    state           [1, 8]             normalized (mean/std)
    noise           [7, 7]             where the flow starts (t = 0)
    image_tokens    [2 * 64, 2048]     the vision merger's output, both views
    deepstack0..2   [2 * 64, 2048]     the DeepStack mergers' outputs
    hidden_layer0   [T, 2048]          decoder block 0's output
    hidden_layer13  [T, 2048]          decoder block 13's output
    cond            [32, 2048]         the last block's output (before the final norm) at
                                       the <|embodied_action|> rows: the DiT's context
    velocities      [4, 7, 7]          the action decoder's output at every Euler step
    steps           [4, 7, 7]          the actions after every Euler step
    actions_norm    [7, 7]             the policy's chunk, normalized (= steps[-1])
    actions         [7, 7]             after the post-processor (clip, gripper snap,
                                       unnormalize, gripper binarize)
    dit_prefix      [33, 768]          the DiT's first rows: state_encoder(state), future_tokens
"""

import argparse
import contextlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file

IMAGES = Path(__file__).resolve().parents[3] / "data" / "images"
CAMERAS = ["cam_high.jpg", "cam_left_wrist.jpg"]
KEYS = ["observation.images.image", "observation.images.image2"]


def build_policy(repo: str, native_bf16: bool = False):
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.vla_jepa import modeling_vla_jepa, qwen_interface
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    # FP32 Qwen, built from its config: the policy checkpoint holds all of its weights.
    def qwen_init(self, config):
        torch.nn.Module.__init__(self)
        self.config = config
        qcfg = AutoConfig.from_pretrained(config.qwen_model_name)
        self.model = Qwen3VLForConditionalGeneration._from_config(qcfg, torch_dtype=torch.float32)
        self.processor = AutoProcessor.from_pretrained(config.qwen_model_name)
        self.processor.tokenizer.padding_side = config.tokenizer_padding_side
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

    qwen_interface.Qwen3VLInterface.__init__ = qwen_init
    if not native_bf16:
        modeling_vla_jepa.get_autocast_context = lambda *a, **k: contextlib.nullcontext()

    config = PreTrainedConfig.from_pretrained(repo)
    config.device = "cpu"
    config.dtype = torch.float32
    config.enable_world_model = False
    policy = modeling_vla_jepa.VLAJEPAPolicy.from_pretrained(repo, config=config, strict=False)
    policy = policy.float().eval()
    if native_bf16:
        # As LeRobot deploys it (config.dtype = bfloat16): Qwen's weights in BF16 under
        # its BF16 autocast, the action head in FP32. Not a golden reference: a measure
        # of how far the original's own precision strays from the FP32 math.
        policy.model.qwen.model.to(torch.bfloat16)

    # Every tensor but the world model's must come from the checkpoint.
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download

    path = (
        Path(repo) / "model.safetensors"
        if Path(repo).is_dir()
        else hf_hub_download(repo, "model.safetensors")
    )
    with safe_open(str(path), "pt") as f:
        ckpt_keys = set(f.keys())
    model_keys = set(policy.state_dict().keys())
    missing = sorted(model_keys - ckpt_keys)
    unread = sorted(
        k for k in ckpt_keys - model_keys if not k.startswith(("model.video_", "model.world"))
    )
    print(f"checkpoint tensors {len(ckpt_keys)}, model tensors {len(model_keys)}")
    print(f"missing from checkpoint: {missing}")
    print(f"unread (excluding world model): {unread[:10]}{' ...' if len(unread) > 10 else ''}")
    assert not [k for k in missing if "lm_head" not in k], missing
    return config, policy


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*", default=[str(IMAGES / name) for name in CAMERAS])
    parser.add_argument("--task", default="put the bowl on the plate")
    parser.add_argument(
        "--state", type=float, nargs=8, default=[-0.05, 0.02, 1.10, 3.10, -0.10, 0.05, 0.03, -0.03]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repo", default="lerobot/VLA-JEPA-LIBERO", help="or a local folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--native-bf16", action="store_true", help="Qwen in BF16 as deployed (calibration only)"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    from lerobot.policies.factory import make_pre_post_processors

    config, policy = build_policy(args.repo, args.native_bf16)
    preprocess, postprocess = make_pre_post_processors(
        config, args.repo, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )

    observation = {
        "observation.state": torch.tensor(args.state, dtype=torch.float32),
        "task": args.task,
    }
    for i, (key, path) in enumerate(zip(KEYS, args.images, strict=True)):
        image = Image.open(path).convert("RGB")
        image.save(args.out / f"image{i}.png")
        observation[key] = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    (args.out / "task.txt").write_text(args.task, encoding="utf-8")

    batch = preprocess(observation)
    noise = torch.randn(
        1, config.chunk_size, config.action_dim, generator=torch.Generator().manual_seed(args.seed)
    )

    model = policy.model
    qwen = model.qwen.model.model
    rec: dict[str, torch.Tensor] = {}

    build_inputs = model.qwen.build_inputs

    def record_inputs(images, **kwargs):
        rec["views"] = torch.stack([img.float() for img in images[0]])
        out = build_inputs(images=images, **kwargs)
        rec["input_ids"] = out["input_ids"][0].clone()
        rec["pixel_values"] = out["pixel_values"].clone()
        rec["image_grid_thw"] = out["image_grid_thw"].clone()
        return out

    model.qwen.build_inputs = record_inputs

    def hook(name):
        def fn(_module, _input, output):
            h = output[0] if isinstance(output, tuple) else output
            rec[name] = h.detach().clone()

        return fn

    handles = [qwen.visual.merger.register_forward_hook(hook("image_tokens"))]
    for j, merger in enumerate(qwen.visual.deepstack_merger_list):
        handles.append(merger.register_forward_hook(hook(f"deepstack{j}")))
    layers = qwen.language_model.layers
    handles.append(layers[0].register_forward_hook(hook("hidden_layer0")))
    handles.append(layers[13].register_forward_hook(hook("hidden_layer13")))

    head = model.action_model
    predict = head.predict_action

    def record_predict(conditioning_tokens, state=None, *, noise=None):
        rec["cond"] = conditioning_tokens[0].clone()
        rec["state"] = state.reshape(1, -1).clone()
        return predict(conditioning_tokens, state, noise=noise)

    head.predict_action = record_predict

    # The DiT's prefix rows: the state token, then the 32 learned queries (the same every step).
    def record_state_token(_module, _input, output):
        # Returns None, so the module's output is kept.
        rec.setdefault("state_token", output.reshape(-1, output.shape[-1]).clone())

    handles.append(head.state_encoder.register_forward_hook(record_state_token))
    velocities = []
    handles.append(
        head.action_decoder.register_forward_hook(lambda m, i, o: velocities.append(o[0].clone()))
    )

    with torch.no_grad():
        actions_norm = policy.predict_action_chunk(batch, noise=noise.clone())
        actions = postprocess(actions_norm.clone())
    for h in handles:
        h.remove()

    # The processor's pixel_values hold each view's patches, 2 x 2 tiles of 16 x 16
    # patches, every patch twice over (temporal_patch_size 2), (x - 0.5) / 0.5. Check the
    # plain [-1, 1] views the C++ side computes give the same.
    # Qwen3-VL's smart_resize lifts 224 x 224 (below min_pixels = 256 * 256) to 256 x 256,
    # torchvision's float bicubic with antialias, unclamped.
    import torch.nn.functional as F

    _, gh, gw = rec["image_grid_thw"][0].tolist()
    views = (
        F.interpolate(rec["views"], size=(gh * 16, gw * 16), mode="bicubic", antialias=True) * 2.0
        - 1.0
    )
    v, c, hgt, wid = views.shape
    p, m = 16, 2
    gh, gw = hgt // p, wid // p
    patches = views.reshape(v, c, gh // m, m, p, gw // m, m, p).permute(0, 2, 5, 3, 6, 1, 4, 7)
    patches = (
        patches.reshape(v * gh * gw, c, 1, p, p).repeat(1, 1, 2, 1, 1).reshape(v * gh * gw, -1)
    )
    pix_diff = (patches - rec["pixel_values"].float()).abs().max().item()
    print(
        f"pixels vs processor pixel_values: max |diff| {pix_diff:.3e}, grid {rec['image_grid_thw'].tolist()}"
    )
    assert pix_diff < 1e-6

    dt = 1.0 / config.num_inference_timesteps
    x = noise[0].clone()
    steps = []
    for vel in velocities:
        x = x + dt * vel
        steps.append(x.clone())
    steps = torch.stack(steps)
    print(
        f"Euler replay vs policy: max |diff| {(steps[-1] - actions_norm[0]).abs().max().item():.3e}"
    )

    reference = {
        "pixels": views,
        "prompt_ids": rec["input_ids"],
        "state_raw": torch.tensor(args.state),
        "state": rec["state"],
        "noise": noise[0],
        "image_tokens": rec["image_tokens"],
        "deepstack0": rec["deepstack0"],
        "deepstack1": rec["deepstack1"],
        "deepstack2": rec["deepstack2"],
        "hidden_layer0": rec["hidden_layer0"][0],
        "hidden_layer13": rec["hidden_layer13"][0],
        "cond": rec["cond"],
        "velocities": torch.stack(velocities),
        "steps": steps,
        "actions_norm": actions_norm[0],
        "actions": actions[0] if actions.ndim == 3 else actions,
        "dit_prefix": torch.cat([rec["state_token"], head.future_tokens.weight.detach()], dim=0),
    }
    reference = {key: value.float().contiguous().clone() for key, value in reference.items()}
    save_file(reference, args.out / "reference.safetensors")
    for key, value in reference.items():
        print(f"{key:15} {list(value.shape)}")
    tok = model.qwen.processor.tokenizer
    print(
        "embodied id",
        model.embodied_action_token_id,
        "action ids",
        model.action_token_ids[:3],
        "...",
    )
    print(repr(tok.decode(rec["input_ids"][-45:])))
    print("normalized actions\n", reference["actions_norm"])
    print("actions\n", reference["actions"])


if __name__ == "__main__":
    main()
