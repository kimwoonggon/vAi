"""Held-out golden dumps for demo-evo1 --verify (independent verifier's copy of mint-reference.py).

Differences from mint-reference.py:
  - 1, 2 or 3 camera views (image_mask [1]*N + [0]*(3-N)); only the missing views are black
    (mint-reference.py always appends one black view, so 3 images give 4 views).
  - --attn varlen (default): an independent emulation of flash-attn's varlen path in
    transformers 4.39 (Qwen2FlashAttention2._flash_attention_forward): q/k/v and RoPE at the
    original positions arange(1024), index_first_axis on the attended rows, causal attention
    over the compacted rows, pad_input (zeros) back, o_proj. --attn flash keeps the
    implementer's o_proj pre-hook, --attn eager the CPU fallback.
  - --tag stores metadata only.

Original header follows.
Saves what the official Evo-1 code computes, for demo-evo1 --verify to compare with.

    git clone https://github.com/MINT-SJTU/Evo-1          # MIT; branch evo1-flash (HEAD)
    pip install torch==2.5.1 torchvision==0.20.1 transformers==4.39.0 timm einops safetensors pillow
    python mint-weights-convertor.py                       # the .pt -> data/ckpts/evo1/mint/LIBERO
    python mint-reference.py --evo1 Evo-1 --out DIR [--steps 50] [--task TEXT] [image image2]

The model is the official one: Evo_1/scripts/Evo1.py's EVO1, InternVL3-1B through its own
remote code (OpenGVLab/InternVL3-1B, trust_remote_code) truncated to 14 decoder layers, the
flow-matching head of Evo_1/model/action_head/flow_matching.py, loaded with
load_state_dict(strict=True) from the converted checkpoint. The pre- and post-processing are
the LIBERO server's (Evo_1/scripts/Evo1_server.py, LIBERO_evaluation/libero_client_4tasks.py):
three views with image_mask [1, 1, 0] (the third a black 448 x 448 dummy), state min/max
normalized to [-1, 1], clamped and zero-padded to 24, action_mask [1] * 7 + [0] * 17, the
chunk unnormalized with the action min/max and cut to the robot's 7 dims.

What is changed, and why:
  - Everything runs in FP32 on the CPU. The checkpoint is BF16, which FP32 holds exactly; the
    official server runs BF16 under autocast, and _preprocess_images casts the pixels to BF16.
    Both are turned off here so the reference is the FP32 math the checkpoint describes.
  - flash-attn. The official README calls installing flash-attn critical ("skipping it may
    cause lower success rate or unstable robot motion"), and the model was trained with it.
    Under flash-attn the prompt (padded to 1024 tokens) is unpadded before attention: rows
    whose attention_mask is 0 - the padding and the masked third view's 256 image tokens -
    get an attention output of 0 in every decoder layer, while the eager fallback this CPU
    has lets them attend to the valid tokens. Their states are keys of the action head's
    cross-attention, so the two differ. --attn flash (default) reproduces flash-attn's
    result on the eager path: the attention output of the masked rows is zeroed before
    o_proj (o_proj has no bias). --attn eager keeps the eager fallback as it is.
  - The noise: torch.rand of get_action is recorded, nothing else about it changes.

DIR gets image0.png, image1.png (the inputs, decoded once so both sides read the same
pixels), task.txt and reference.safetensors, all FP32:
    pixels          [3, 3, 448, 448]  pixel_values, ImageNet-normalized (view 2 the dummy)
    input_ids       [1024]            the prompt padded to max_length 1024
    attention_mask  [1024]            1 for the rows attention reads
    state_raw       [8]               the robot's state as given
    state           [24]              normalized, clamped, padded
    noise           [50, 24]          torch.rand * 2 - 1, before the action mask
    vit_out         [3, 1025, 1024]   InternViT's last hidden state (class token first)
    vision_tokens   [3, 256, 896]     mlp1's output (after the pixel shuffle)
    hidden_layer0   [1024, 896]       decoder layer 0's output
    hidden_layer6   [1024, 896]       decoder layer 6's output
    fused           [1024, 896]       the context: layer 13's output through the final norm
    state_token     [896]             the state encoder's output, the context's last row
    velocities      [S, 50, 24]       the head's prediction at every Euler step (masked)
    steps           [S, 50, 24]       the actions after every Euler step (masked)
    actions_norm    [50, 24]          the chunk the policy returns, normalized
    actions         [50, 7]           unnormalized, the robot's 7 dims
    time_rows       [S]               time_pos_enc row of every step, min(int(i / S * 999), 999)
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[4]
IMAGES = ROOT / "data" / "images"
CAMERAS = ["cam_high.jpg", "cam_left_wrist.jpg"]
ARM_KEY = "libero_robot"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("images", nargs="*", default=[str(IMAGES / name) for name in CAMERAS])
    parser.add_argument(
        "--evo1", type=Path, required=True, help="a clone of github.com/MINT-SJTU/Evo-1"
    )
    parser.add_argument(
        "--ckpt", type=Path, default=ROOT / "data" / "ckpts" / "evo1" / "mint" / "LIBERO"
    )
    parser.add_argument("--task", default="pick up the black bowl and place it on the plate")
    parser.add_argument(
        "--state", type=float, nargs=8, default=[-0.05, 0.02, 1.10, 3.10, -0.10, 0.05, 0.03, -0.03]
    )
    parser.add_argument(
        "--steps", type=int, default=50, help="num_inference_timesteps (the server's 50)"
    )
    parser.add_argument("--attn", choices=["varlen", "flash", "eager"], default="varlen")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    sys.path.insert(0, str(args.evo1 / "Evo_1"))
    from config import EvoConfig
    from model.internvl3 import internvl3_embedder as emb
    from scripts.Evo1 import EVO1

    # The pixels in FP32 (the original casts them to BF16 for its BF16 model).
    def preprocess_fp32(self, image_tensors_batch):
        mean = torch.tensor(emb.IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(emb.IMAGENET_STD).view(1, 3, 1, 1)
        pixel_values, tiles = [], []
        for images in image_tensors_batch:
            counts = []
            for image in images:
                image_t = image.to(torch.float32)
                if image_t.shape[1] == self.image_size and image_t.shape[2] == self.image_size:
                    t = (image_t.unsqueeze(0) - mean) / std
                else:
                    t = (self._dynamic_preprocess_tensor(image_t) - mean) / std
                pixel_values.append(t)
                counts.append(t.shape[0])
            tiles.append(counts)
        return torch.cat(pixel_values), tiles

    emb.InternVL3Embedder._preprocess_images = preprocess_fp32

    config_dict = json.loads((args.ckpt / "config.json").read_text(encoding="utf-8"))
    config_dict.update(
        finetune_vlm=False,
        finetune_action_head=False,
        num_inference_timesteps=args.steps,
        device="cpu",
    )
    config = EvoConfig.from_dict(config_dict)
    model = EVO1(config).float().eval()
    state_dict = load_file(str(args.ckpt / "model.safetensors"))
    model.load_state_dict({k: v.float() for k, v in state_dict.items()}, strict=True)
    print(f"loaded {len(state_dict)} tensors (strict), {args.steps} steps, attention {args.attn}")

    embedder = model.embedder
    internvl = embedder.model
    lm = internvl.language_model.model
    head = model.action_head
    assert len(lm.layers) == 14 and isinstance(internvl.language_model.lm_head, torch.nn.Identity)
    print(
        "LM attention:",
        type(lm.layers[0].self_attn).__name__,
        "| ViT flash:",
        internvl.vision_model.encoder.layers[0].attn.use_flash_attn,
    )

    rec: dict[str, torch.Tensor] = {}

    # The attention mask the embedder builds (padding and the masked view at 0).
    fuse = embedder._prepare_and_fuse_embeddings

    def record_fuse(prompts, vit_embeds, image_masks, tiles):
        rec["prompt"] = prompts[0]
        inputs_embeds, attention_mask = fuse(prompts, vit_embeds, image_masks, tiles)
        rec["attention_mask"] = attention_mask[0].clone()
        rec["input_ids"] = embedder.tokenizer(
            prompts,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=embedder.max_text_length,
        )["input_ids"][0]
        return inputs_embeds, attention_mask

    embedder._prepare_and_fuse_embeddings = record_fuse

    # flash-attn's unpadding: the masked rows' attention output is 0.
    if args.attn == "flash":

        def zero_masked(_module, inputs):
            keep = rec["attention_mask"].to(inputs[0].dtype).view(1, -1, 1)
            return (inputs[0] * keep,)

        for layer in lm.layers:
            layer.self_attn.o_proj.register_forward_pre_hook(zero_masked)

    if args.attn == "varlen":
        import torch.nn.functional as F
        from transformers.models.qwen2 import modeling_qwen2 as mq

        def varlen_forward(
            self,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            **kwargs,
        ):
            bsz, q_len, _ = hidden_states.size()
            q = (
                self.q_proj(hidden_states)
                .view(bsz, q_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self.k_proj(hidden_states)
                .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self.v_proj(hidden_states)
                .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
                .transpose(1, 2)
            )
            cos, sin = self.rotary_emb(v, seq_len=q_len)
            q, k = mq.apply_rotary_pos_emb(q, k, cos, sin, position_ids)
            k = mq.repeat_kv(k, self.num_key_value_groups)
            v = mq.repeat_kv(v, self.num_key_value_groups)
            idx = rec["attention_mask"].nonzero().squeeze(1)  # _get_unpad_data indices
            o = F.scaled_dot_product_attention(
                q[:, :, idx], k[:, :, idx], v[:, :, idx], is_causal=True
            )
            out = torch.zeros_like(q)  # pad_input
            out[:, :, idx] = o
            out = out.transpose(1, 2).reshape(bsz, q_len, self.hidden_size)
            return self.o_proj(out), None, past_key_value

        for layer in lm.layers:
            assert type(layer.self_attn) is mq.Qwen2Attention
            layer.self_attn.forward = varlen_forward.__get__(layer.self_attn)

    def hook(name, pick=lambda o: o):
        def fn(_module, _input, output):
            rec[name] = pick(output).detach().clone()

        return fn

    internvl.vision_model.register_forward_hook(hook("vit_out", lambda o: o.last_hidden_state))
    internvl.mlp1.register_forward_hook(hook("vision_tokens"))
    lm.layers[0].register_forward_hook(hook("hidden_layer0", lambda o: o[0][0]))
    lm.layers[6].register_forward_hook(hook("hidden_layer6", lambda o: o[0][0]))
    head.state_encoder.register_forward_hook(hook("state_token", lambda o: o[0]))
    velocities = []
    head.mlp_head.register_forward_hook(lambda m, i, o: velocities.append(o[0].detach().clone()))

    get_vl = model.get_vl_embeddings

    def record_vl(*a, **k):
        out = get_vl(*a, **k)
        rec["fused"] = out.detach().clone()
        return out

    model.get_vl_embeddings = record_vl

    rand = torch.rand

    def record_rand(*a, **k):
        out = rand(*a, **k)
        rec["rand"] = out.clone()
        return out

    # Inputs, as the LIBERO client and server hand them over
    images = []
    for i, path in enumerate(args.images):
        image = Image.open(path).convert("RGB")
        image.save(args.out / f"image{i}.png")
        images.append(torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0)
    assert 1 <= len(args.images) <= 3
    while len(images) < 3:
        images.append(torch.zeros(3, 448, 448))
    image_mask = torch.tensor(
        [1] * len(args.images) + [0] * (3 - len(args.images)), dtype=torch.int32
    )
    action_mask = torch.tensor([[1] * 7 + [0] * 17], dtype=torch.int32)
    (args.out / "task.txt").write_text(args.task, encoding="utf-8")

    stats = json.loads((args.ckpt / "norm_stats.json").read_text(encoding="utf-8"))[ARM_KEY]
    eps = 1e-8

    def pad24(v):
        t = torch.tensor(v, dtype=torch.float32)
        return torch.cat([t, torch.zeros(24 - t.numel())])

    s_min, s_max = (
        pad24(stats["observation.state"]["min"]),
        pad24(stats["observation.state"]["max"]),
    )
    a_min, a_max = pad24(stats["action"]["min"]), pad24(stats["action"]["max"])
    state_raw = torch.tensor(args.state, dtype=torch.float32)
    state = torch.clamp(2 * (state_raw - s_min[:8]) / (s_max[:8] - s_min[:8] + eps) - 1, -1.0, 1.0)
    state = torch.cat([state, torch.zeros(24 - 8)])

    torch.rand = record_rand
    try:
        with torch.no_grad():
            action = model.run_inference(
                images=images,
                image_mask=image_mask,
                prompt=args.task,
                state_input=state.unsqueeze(0),
                action_mask=action_mask,
            )
    finally:
        torch.rand = rand
    actions_norm = action.reshape(50, 24)
    # Evo1_server's Normalizer.denormalize_action (BOUNDS), then the client keeps 7 dims.
    actions = ((actions_norm + 1.0) / 2.0 * (a_max - a_min + eps) + a_min)[:, :7]

    mask = torch.zeros(50, 24)
    mask[:, :7] = 1
    noise = rec["rand"].reshape(50, 24) * 2 - 1
    dt = 1.0 / args.steps
    x = noise * mask
    steps = []
    vel = torch.stack([v.reshape(50, 24) * mask for v in velocities])
    for v in vel:
        x = x + dt * v
        steps.append(x.clone())
    steps = torch.stack(steps)
    print(f"Euler replay vs policy: max |diff| {(steps[-1] - actions_norm).abs().max().item():.3e}")
    print(
        f"vit_out {tuple(rec['vit_out'].shape)}, valid tokens {int(rec['attention_mask'].sum())} of 1024"
    )

    reference = {
        "pixels": torch.stack([preprocess_fp32(embedder, [[im]])[0][0] for im in images]),
        "input_ids": rec["input_ids"],
        "attention_mask": rec["attention_mask"],
        "state_raw": state_raw,
        "state": state,
        "noise": noise,
        "vit_out": rec["vit_out"],
        "vision_tokens": rec["vision_tokens"],
        "hidden_layer0": rec["hidden_layer0"],
        "hidden_layer6": rec["hidden_layer6"],
        "fused": rec["fused"][0],
        "state_token": rec["state_token"],
        "velocities": vel,
        "steps": steps,
        "actions_norm": actions_norm,
        "actions": actions,
        # get_action's time row per step, the official expression evaluated here
        "time_rows": torch.tensor(
            [min(int((i / args.steps) * 999), 999) for i in range(args.steps)]
        ),
    }
    reference = {key: value.float().contiguous().clone() for key, value in reference.items()}
    save_file(
        reference,
        args.out / "reference.safetensors",
        metadata={
            "steps": str(args.steps),
            "attn": args.attn,
            "cameras": str(len(args.images)),
            "seed": str(args.seed),
        },
    )
    for key, value in reference.items():
        print(f"{key:15} {list(value.shape)}")
    ids = rec["input_ids"]
    print("pad id", embedder.tokenizer.pad_token_id, "img ctx id", embedder.img_context_token_id)
    text = embedder.tokenizer.decode(
        ids[(ids != embedder.img_context_token_id) & (ids != embedder.tokenizer.pad_token_id)]
    )
    print(repr(text))
    np.set_printoptions(precision=4, suppress=True, linewidth=150)
    print("normalized actions [:5, :7]\n", actions_norm[:5, :7].numpy())
    print("actions [:5]\n", actions[:5].numpy())


if __name__ == "__main__":
    main()
