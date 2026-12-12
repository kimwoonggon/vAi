"""The ViT attention shapes of bench-sam3-encoder-ops against torch (float64).

    build-exp/bin/bench-sam3-encoder-ops --only attn --dump <dir>
    <venv>/bin/python models/experimental/sam3/encoder-ops-check.py <dir>

For every dumped case: O = softmax(rope(Q) K^T / sqrt(Dh)) V in float64 on the CPU, from the
same fp16-rounded Q / K / V the GPU read, Q turned by vAi's Grid2D RoPE (the dims' first half turns by the
token's grid row, the second by its column, half-split pairs, tokens in tile x tile blocks). The
picked kernel's output must be within fp16 rounding of it. Exits 1 on a miss.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch


def grid_rope(x, grid_w, tile, base=10000.0):
    """x [B, H, T, Dh] turned as vAi's Grid2D RoPE (rope_mixin.h ropeTurn / ropeGridOf)."""
    _, _, T, Dh = x.shape
    half = Dh // 2
    span = half // 2
    d = torch.arange(half, dtype=torch.float64)
    freqs = torch.exp2(-((d % span) / span) * np.log2(base))
    t = torch.arange(T)
    tile_id, in_tile = t // (tile * tile), t % (tile * tile)
    tiles_w = grid_w // tile
    row = (tile_id // tiles_w) * tile + in_tile // tile
    col = (tile_id % tiles_w) * tile + in_tile % tile
    pos = torch.where(d[None, :] < span, row[:, None].double(), col[:, None].double())   # [T, half]
    ang = pos * freqs[None, :]
    c, s = torch.cos(ang), torch.sin(ang)
    a, b = x[..., :half], x[..., half:]
    return torch.cat([c * a - s * b, s * a + c * b], dim=-1)


def main():
    root = Path(sys.argv[1])
    ok = True
    for meta_path in sorted(root.glob("*.json")):
        name = meta_path.stem
        m = json.loads(meta_path.read_text())
        shape = (m["B"], m["H"], m["T"], m["Dh"])
        load = lambda s: torch.from_numpy(np.fromfile(root / f"{name}.{s}.f32", dtype=np.float32)).double()
        q, k, v = (load(s).reshape(shape) for s in ("q", "k", "v"))
        if m["rope"]:
            q = grid_rope(q, m["gridW"], m["tile"])   # the node turns Q; K comes turned (CacheManager)
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)   # [B, H, T, Dh]
        ref = ref.permute(0, 2, 1, 3)   # vAi's O [B, T, H, Dh]
        out = load("out").reshape(ref.shape)
        err = (out - ref).abs().max().item()
        scale = max(1.0, ref.abs().max().item())
        # fp16 output (2^-11 relative) plus the fp16 staging of turned Q / K and of P
        passed = err <= 2e-3 * scale
        ok &= passed
        print(f"{name:32s} max |vai - torch| {err:.2e}  {'ok' if passed else 'FAIL'}")
    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
