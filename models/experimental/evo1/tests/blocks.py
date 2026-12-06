"""Block-level random-weight references for test-evo1-blocks (independent verifier).

    python models/experimental/evo1/tests/blocks.py --evo1 Evo-1 --out DIR [--internvl DIR]

Needs the reference environment of mint-reference.py (torch 2.5.1, transformers 4.39.0).
--evo1 is a clone of github.com/MINT-SJTU/Evo-1; --internvl a folder with InternVL3-1B's
config.json and remote code (configuration_intern_vit.py, modeling_intern_vit.py), fetched
from the Hugging Face cache (OpenGVLab/InternVL3-1B) when left out.

Draws seeded random weights for one block of each stack, runs the official PyTorch
module in float64 on the CPU and saves weights (official names), inputs and the expected
output to DIR/blocks.safetensors (FP32):

  vit.*   InternVisionEncoderLayer (InternVL3-1B remote code, naive attention), random
          LayerScale ls1 / ls2 (not ones, so a dropped LayerScale shows), input [2, 65, 1024]
  dec.*   Qwen2DecoderLayer (transformers 4.39, InternVL3-1B llm_config) under flash-attn's
          varlen semantics: T = 96 rows, 20 valid / 30 masked (an absent view) / 26 valid /
          20 padding; RoPE positions = prompt index + 700 (non-trivial angles, gaps across
          the masked run). Attended rows: causal attention over the attended rows only;
          masked rows: no attention branch; every row: + mlp(norm2(h)). Input and output in
          decoder order (attended rows first), as evo1::group::DecoderBlock takes them.
  head.*  BasicTransformerBlock (Evo_1/model/action_head/flow_matching.py): action tokens
          [50, 896], context [61, 896], time_emb [896].
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

INTERNVL_REPO = "OpenGVLab/InternVL3-1B"
INTERNVL_REVISION = "4415a3b810e636d11dfa86b0e9ba40bb00535aa8"
INTERNVL_FILES = ["config.json", "configuration_intern_vit.py", "modeling_intern_vit.py"]


def internvl_snapshot() -> Path:
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(INTERNVL_REPO, revision=INTERNVL_REVISION, allow_patterns=INTERNVL_FILES)
    )


def randomize(module, gen, std=0.02):
    for name, p in module.named_parameters():
        with torch.no_grad():
            if p.ndim == 1 and ("norm" in name or "layernorm" in name) and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
            elif name.endswith("bias") or p.ndim == 1:
                p.copy_(0.05 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
            else:
                p.copy_(std * torch.randn(p.shape, generator=gen, dtype=p.dtype))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--evo1", type=Path, required=True, help="a clone of github.com/MINT-SJTU/Evo-1"
    )
    parser.add_argument("--internvl", type=Path, help="InternVL3-1B's config and remote code")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(1234)
    out = {}

    snap = args.internvl or internvl_snapshot()
    sys.path.insert(0, str(snap.parent))
    cfg_all = json.loads((snap / "config.json").read_text(encoding="utf-8"))

    # ---------------- InternViT block ----------------
    import importlib.util

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    pkg = "ivl"
    import types

    sys.modules[pkg] = types.ModuleType(pkg)
    sys.modules[pkg].__path__ = [str(snap)]
    cv = load(f"{pkg}.configuration_intern_vit", snap / "configuration_intern_vit.py")
    mv = load(f"{pkg}.modeling_intern_vit", snap / "modeling_intern_vit.py")
    vcfg = cv.InternVisionConfig(**cfg_all["vision_config"])
    vcfg.use_flash_attn = False
    vit = mv.InternVisionEncoderLayer(vcfg, 0.0).double().eval()
    randomize(vit, gen)
    with torch.no_grad():
        vit.ls1.copy_(0.2 + 0.8 * torch.rand(vit.ls1.shape, generator=gen))
        vit.ls2.copy_(0.2 + 0.8 * torch.rand(vit.ls2.shape, generator=gen))
    assert not vit.attn.qk_normalization and vit.attn.qkv.bias is not None
    x = torch.randn(2, 65, 1024, generator=gen)
    with torch.no_grad():
        y = vit(x)
    out.update({f"vit.{k}": v for k, v in vit.state_dict().items()})
    out["vit.x"], out["vit.y"] = x, y

    # ---------------- Qwen2 decoder block (varlen semantics) ----------------
    from transformers import Qwen2Config
    from transformers.models.qwen2 import modeling_qwen2 as mq

    llm = dict(cfg_all["llm_config"])
    qcfg = Qwen2Config(
        **{k: v for k, v in llm.items() if k in Qwen2Config().to_dict() or k in ("rope_theta",)}
    )
    qcfg._attn_implementation = "eager"
    layer = mq.Qwen2DecoderLayer(qcfg, layer_idx=0).double().eval()
    randomize(layer, gen)
    assert layer.self_attn.num_heads == 14 and layer.self_attn.num_key_value_heads == 2
    assert abs(layer.self_attn.rope_theta - 1e6) < 1, layer.self_attn.rope_theta
    # 4.39's eager path slices cos/sin to the sequence length; positions past it need the table to 1024.
    rope_forward = layer.self_attn.rotary_emb.forward
    layer.self_attn.rotary_emb.forward = lambda v, seq_len=None: rope_forward(v, seq_len=1024)
    T = 96
    mask = torch.zeros(T, dtype=torch.bool)
    mask[0:20] = True
    mask[50:76] = True
    valid = mask.nonzero().squeeze(1)
    masked = (~mask).nonzero().squeeze(1)
    pos_all = torch.arange(T) + 700
    x = torch.randn(T, 896, generator=gen)
    n = valid.numel()
    causal = torch.full((n, n), torch.finfo(torch.float64).min).triu(1).view(1, 1, n, n)
    with torch.no_grad():
        xv = x[valid].unsqueeze(0)
        attn, _, _ = layer.self_attn(
            layer.input_layernorm(xv),
            attention_mask=causal,
            position_ids=pos_all[valid].unsqueeze(0),
        )
        h = x.clone()
        h[valid] = x[valid] + attn[0]
        y = h + layer.mlp(layer.post_attention_layernorm(h))
        # cross-check: the attended rows equal the full layer run on the compacted rows
        y_full = layer(xv, attention_mask=causal, position_ids=pos_all[valid].unsqueeze(0))[0][0]
        assert torch.allclose(y_full, y[valid], atol=1e-10)
    order = torch.cat([valid, masked])
    out.update({f"dec.{k}": v for k, v in layer.state_dict().items()})
    out["dec.x"] = x[order]
    out["dec.y"] = y[order]
    out["dec.positions"] = pos_all[valid].double()
    out["dec.valid"] = torch.tensor([float(n)])

    # ---------------- Action-head block ----------------
    sys.path.insert(0, str(args.evo1 / "Evo_1"))
    from model.action_head.flow_matching import BasicTransformerBlock

    blk = BasicTransformerBlock(embed_dim=896, num_heads=8, hidden_dim=896 * 4).double().eval()
    randomize(blk, gen)
    a = torch.randn(1, 50, 896, generator=gen)
    ctx = torch.randn(1, 61, 896, generator=gen)
    t = 0.5 * torch.randn(1, 896, generator=gen)
    with torch.no_grad():
        y = blk(a, ctx, t)
    out.update({f"head.{k}": v for k, v in blk.state_dict().items()})
    out["head.x"], out["head.ctx"], out["head.time"], out["head.y"] = a[0], ctx[0], t[0], y[0]

    out = {k: v.float().contiguous() for k, v in out.items()}
    save_file(out, args.out / "blocks.safetensors")
    for k in sorted(out):
        if not any(s in k for s in ("weight", "bias")):
            print(f"{k:24} {list(out[k].shape)}")


if __name__ == "__main__":
    main()
