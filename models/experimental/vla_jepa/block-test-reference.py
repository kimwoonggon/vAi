"""Random-weight unit references for test-vla_jepa-blocks (block-test.cpp).

    python block-test-reference.py --out DIR [--seed N]

Builds, with random weights, the PyTorch modules LeRobot's VLA-JEPA runs and saves
their weights, inputs and float64 outputs in DIR/blocks.safetensors:

  dit_cross.*   one DiT BasicTransformerBlock, cross-attention to a [32, 2048] context
  dit_self.*    one DiT BasicTransformerBlock, self-attention
                (LeRobot's lerobot.policies.vla_jepa.action_head.BasicTransformerBlock;
                 cond = [1 + scale; shift] from its AdaLayerNorm at a random temb)
  dec.*         one Qwen3-VL text decoder layer (transformers' Qwen3VLTextDecoderLayer,
                Qwen3-VL-2B geometry), causal, interleaved MRoPE over a token run with
                an image grid in it (positions as get_rope_index makes them)
  model.action_model.*  a whole DiT-B's timestep encoder, AdaLN projections,
                proj_out_1, action_encoder.layer2 and position_embedding, and
  step_table    [4, 2 * 16 + 2 + 1 + 7, 768] the rows lerobot-weights.h's stepTable()
                must produce from them for t = 0, 250, 500, 750

Every reference output is float64 on the CPU.
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file


def randomize(module: torch.nn.Module, gen: torch.Generator, bias_scale=0.1):
    """Default-scale weights, nonzero biases and norm weights off 1 so every term matters."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim >= 2:
                fan_in = p.shape[1]
                p.copy_(torch.randn(p.shape, generator=gen, dtype=p.dtype) / fan_in**0.5)
            elif "norm" in name:
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
            else:
                p.copy_(bias_scale * torch.randn(p.shape, generator=gen, dtype=p.dtype))
            p.copy_(p.float().double())  # what the safetensors file holds is what ran


def randn(*shape, gen):
    return torch.randn(*shape, generator=gen, dtype=torch.float64).float().double()


def dit_block(cross: bool, gen, rec, prefix):
    from lerobot.policies.vla_jepa.action_head import BasicTransformerBlock

    D, ctx_dim, T, N = 768, 2048, 40, 32
    block = (
        BasicTransformerBlock(
            dim=D,
            num_attention_heads=12,
            attention_head_dim=64,
            dropout=0.0,
            cross_attention_dim=ctx_dim if cross else D,
            is_cross_attention=cross,
        )
        .double()
        .eval()
    )
    randomize(block, gen)
    x = randn(1, T, D, gen=gen)
    ctx = randn(1, N, ctx_dim, gen=gen)
    temb = randn(1, D, gen=gen)
    with torch.no_grad():
        scale, shift = block.norm1.linear(F.silu(temb)).chunk(2, dim=-1)
        out = block(x, ctx if cross else None, temb)
    rec[f"{prefix}.x"] = x[0]
    rec[f"{prefix}.ctx"] = ctx[0]
    rec[f"{prefix}.cond"] = torch.cat([1 + scale, shift], dim=0)
    rec[f"{prefix}.out"] = out[0]
    for k, v in block.state_dict().items():
        if not k.startswith("norm1."):
            rec[f"{prefix}.{k}"] = v


def decoder_layer(gen, rec, prefix):
    from transformers import AutoConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import (
        Qwen3VLTextDecoderLayer,
        Qwen3VLTextRotaryEmbedding,
    )

    cfg = AutoConfig.from_pretrained("Qwen/Qwen3-VL-2B-Instruct").text_config
    cfg._attn_implementation = "eager"
    layer = Qwen3VLTextDecoderLayer(cfg, layer_idx=0).double().eval()
    randomize(layer, gen)
    rope = Qwen3VLTextRotaryEmbedding(cfg)

    # 5 text tokens, a 4 x 6 image grid, 11 text tokens: get_rope_index's (t, h, w).
    pos = []
    p = 0
    for _ in range(5):
        pos.append((p, p, p))
        p += 1
    th, tw = 4, 6
    for r in range(th):
        for c in range(tw):
            pos.append((p, p + r, p + c))
    p += max(th, tw)
    for _ in range(11):
        pos.append((p, p, p))
        p += 1
    pos = torch.tensor(pos, dtype=torch.long)  # [T, 3]
    T = pos.shape[0]
    x = randn(1, T, cfg.hidden_size, gen=gen)
    position_ids = pos.T[:, None, :]  # [3, 1, T]
    cos, sin = rope(x, position_ids)
    mask = torch.full((T, T), float("-inf"), dtype=torch.float64).triu(1)[None, None]
    with torch.no_grad():
        out = layer(x, position_embeddings=(cos, sin), attention_mask=mask)
    out = out[0] if isinstance(out, tuple) else out
    rec[f"{prefix}.x"] = x[0]
    rec[f"{prefix}.positions"] = pos.double()
    rec[f"{prefix}.out"] = out[0]
    for k, v in layer.state_dict().items():
        rec[f"{prefix}.{k}"] = v


def step_table(gen, rec):
    from lerobot.policies.vla_jepa.action_head import DiT, ActionEncoder

    D, L, chunk, steps, buckets = 768, 16, 7, 4, 1000
    dit = (
        DiT(
            num_attention_heads=12,
            attention_head_dim=64,
            output_dim=1024,
            num_layers=L,
            dropout=0.0,
            cross_attention_dim=2048,
        )
        .double()
        .eval()
    )
    enc = ActionEncoder(7, D).double().eval()
    posemb = torch.nn.Embedding(1024, D).double()
    for m in (dit, enc, posemb):
        randomize(m, gen, bias_scale=0.5)

    rows = []
    with torch.no_grad():
        for s in range(steps):
            t_value = int(s / float(steps) * buckets)  # VLAJEPAActionHead.predict_action
            t = torch.full((1,), t_value, dtype=torch.long)
            # diffusers' Timesteps returns float32; redo it in float64 for the truth.
            half = 128
            exponent = -torch.log(torch.tensor(10000.0, dtype=torch.float64)) * torch.arange(
                half, dtype=torch.float64
            )
            emb = t.double()[:, None] * torch.exp(exponent / (half - 1))[None]
            emb = torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)  # flip_sin_to_cos
            temb = dit.timestep_encoder.timestep_embedder(emb)
            r = []
            for block in dit.transformer_blocks:
                scale, shift = block.norm1.linear(F.silu(temb)).chunk(2, dim=-1)
                r += [1 + scale[0], shift[0]]
            shift, scale = dit.proj_out_1(F.silu(temb)).chunk(2, dim=-1)
            r += [1 + scale[0], shift[0]]
            # ActionEncoder.layer2's timestep half at this t, plus its bias.
            hp = D // 2
            exponent = -torch.arange(hp, dtype=torch.float64) * (
                torch.log(torch.tensor(10000.0, dtype=torch.float64)) / hp
            )
            freqs = t_value * exponent.exp()
            tau = torch.cat([torch.sin(freqs), torch.cos(freqs)])
            r.append(enc.layer2.weight[:, D:] @ tau + enc.layer2.bias)
            r += list(posemb.weight[:chunk])
            rows.append(torch.stack(r))
    rec["step_table"] = torch.stack(rows)
    root = "model.action_model."
    for k, v in dit.state_dict().items():
        if k.startswith(("timestep_encoder.", "proj_out_1.")) or ".norm1.linear." in k:
            rec[root + "model." + k] = v
    rec[root + "action_encoder.layer2.weight"] = enc.layer2.weight
    rec[root + "action_encoder.layer2.bias"] = enc.layer2.bias
    rec[root + "position_embedding.weight"] = posemb.weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(args.seed)
    rec: dict[str, torch.Tensor] = {}
    dit_block(True, gen, rec, "dit_cross")
    dit_block(False, gen, rec, "dit_self")
    decoder_layer(gen, rec, "dec")
    step_table(gen, rec)
    rec = {k: v.detach().float().contiguous() for k, v in rec.items()}
    save_file(rec, args.out / "blocks.safetensors")
    for k in ("dit_cross.out", "dit_self.out", "dec.out", "step_table"):
        print(f"{k:16} {list(rec[k].shape)}  rms {rec[k].pow(2).mean().sqrt():.4f}")


if __name__ == "__main__":
    main()
