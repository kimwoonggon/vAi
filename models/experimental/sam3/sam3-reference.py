"""SAM 3 golden dumps: Hugging Face transformers' Sam3Model (Apache-2.0), FP32 on the CPU.

    python sam3-reference.py --out DIR [--model data/ckpts/sam3/facebook-sam3.1] [--revision REV]
                             [--image PATH | --synthetic | --synthetic-small SEED] [--prompt "dog"]
                             [--exemplar x1,y1,x2,y2[,label] ...]
                             [--threshold 0.3] [--dtype float32|float64|float16] [--device cpu|mps]

Writes DIR/reference.safetensors (every stage the vAi port compares, F32), DIR/image.png
(the input as the port reads it, lossless), DIR/prompt.txt and DIR/meta.json (model id and
revision, library versions, image source). The model runs with eager attention in FP32 on
the CPU, one image and one text prompt, as Sam3Processor prepares them.

--exemplar adds a box prompt for the concept (PCS exemplars: Sam3Model's input_boxes /
input_boxes_labels through its geometry encoder): image pixels x1, y1, x2, y2, label 1 positive
(default) or 0 negative; repeatable, alone or with --prompt. With --prompt "" the text is left to
Sam3Processor, which reads "visual" for a box-only prompt (prompt.txt stays empty: the port
substitutes the same). The dump then also holds input_boxes (normalized cxcywh), their labels and
pixel boxes, geo_roi (roi_align's 7 x 7 samples of the normed 72 level, rows (box, bin), channels
last), geo_feats (the geometry encoder's output: the boxes, then its CLS token) and prompt_feats
(text then geometry, what the DETR encoder, decoder and scoring read).

--model takes any Sam3Model checkpoint on the Hub or a local folder:
data/ckpts/sam3/facebook-sam3.1 (SAM 3.1, the golden of record: prepare-assets.py's remap of the
gated facebook/sam3.1 sam3.1_multiplex.pt, with its processor files; its convert.json lands in
meta.json), facebook/sam3 (SAM 3.0, gated), tiny-random/sam3 (random weights, the same architecture at tiny
widths, for developing without the gated weights). GameBotCreator/sam3-fp16 is an FP16
copy (a proxy only, never a golden of record): it loads upcast to FP32.

--synthetic and --synthetic-small draw procedural scenes of our own (no outside image licence
involved): a table-top of six flat shapes, and a cluttered desk of many small discs and squares.

Environment: torch 2.15.0 (CPU), transformers 5.26.0, tokenizers 0.23.3, safetensors,
pillow, numpy (see .ref-sam3 in the worktree root).
"""

import argparse
import json
import math
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image, ImageDraw
from safetensors.torch import save_file
from transformers import Sam3Model, Sam3Processor


def synthetic_scene(width=800, height=600, seed=3):
    """A table-top of flat shapes: three red discs, a blue box, a green triangle, a yellow bar."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack(
        [200 + 30 * x / width, 190 + 20 * y / height, 170 + 10 * (x + y) / (width + height)], -1
    )
    base += rng.normal(0, 3, base.shape)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)
    for cx, cy, r in [(150, 160, 60), (420, 420, 80), (660, 180, 45)]:
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(205, 30, 35), outline=(120, 10, 10), width=3)
    d.rectangle([300, 100, 500, 260], fill=(30, 60, 200), outline=(10, 20, 90), width=4)
    d.polygon([(80, 540), (240, 540), (160, 380)], fill=(40, 170, 60))
    d.rectangle([560, 470, 760, 520], fill=(235, 210, 40))
    return im


def synthetic_small_scene(width=1024, height=768, seed=11):
    """A cluttered desk of small objects: ~24 red discs (radius 7..16 px) and ~12 blue squares
    (side 10..24 px) at seeded spots on a noisy gradient, plus a few larger distractors."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack([150 + 60 * y / height, 140 + 40 * x / width, 120 + 30 * (x + y) / (width + height)], -1)
    base += rng.normal(0, 6, base.shape)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)
    d.rectangle([60, 520, 360, 720], fill=(110, 80, 50))     # a wooden block
    d.ellipse([700, 80, 960, 300], fill=(230, 230, 225))     # a white plate
    for _ in range(int(rng.integers(20, 28))):
        cx, cy, r = int(rng.integers(30, width - 30)), int(rng.integers(30, height - 30)), int(rng.integers(7, 17))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(210, 35, 40), outline=(110, 15, 15), width=2)
    for _ in range(int(rng.integers(10, 14))):
        cx, cy, h = int(rng.integers(30, width - 30)), int(rng.integers(30, height - 30)), int(rng.integers(5, 13))
        d.rectangle([cx - h, cy - h, cx + h, cy + h], fill=(35, 70, 200), outline=(10, 25, 90), width=2)
    return im


def reinit(model, seed):
    """Seeded weights at O(1) scale: matrices N(0, 1/fan_in), biases N(0, 0.3), norm scales 1 + N(0, 0.2),
    tables N(0, 1). tiny-random's own weights (std 0.02) leave most paths near zero, so a fault there
    barely moves the output; these do not."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name and name.endswith("weight"):
                p.copy_(1 + 0.2 * torch.randn(p.shape, generator=g))
            elif p.dim() == 1:
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif "embed" in name or "position" in name or "token" in name or "reference_points" in name:
                p.copy_(torch.randn(p.shape, generator=g))
            else:
                fan_in = p[0].numel()
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(fan_in))


def f32(t):
    return t.detach().to(torch.float32).contiguous().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[3] / "data/ckpts/sam3/facebook-sam3.1"))
    ap.add_argument("--revision", default=None)
    ap.add_argument(
        "--dtype",
        default="float32",
        choices=["float32", "float64", "float16"],
        help="float64: the same model in double precision (dumped as F32), to measure FP32's own noise "
        "floor; float16: PyTorch's own FP16 run (weights and activations), to measure an FP16 floor that "
        "does not involve vAi (fp16-floor.py). Goldens of record are float32.",
    )
    ap.add_argument("--device", default="cpu", help="cpu (goldens of record) or mps (the float16 floor)")
    ap.add_argument(
        "--with-fp64",
        action="store_true",
        help="also run the case in float64 into OUT/fp64/: the golden's own FP32 rounding noise, which "
        "demo-sam3 --verify --fp32 adds to its limits (the decoder amplifies it on scenes of many alike "
        "instances)",
    )
    ap.add_argument(
        "--processor",
        default=None,
        help="processor / tokenizer source when --model is a remapped local folder (e.g. facebook/sam3.1)",
    )
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--image", type=Path)
    src.add_argument("--synthetic", action="store_true")
    src.add_argument(
        "--synthetic-small",
        type=int,
        metavar="SEED",
        help="a procedural scene of many small discs and squares (seeded), for small multi-instance tests",
    )
    ap.add_argument("--prompt", default="dog")
    ap.add_argument(
        "--exemplar",
        action="append",
        default=[],
        metavar="X1,Y1,X2,Y2[,LABEL]",
        help="an exemplar box in image pixels, label 1 positive (default) or 0 negative; repeatable",
    )
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument(
        "--reinit",
        type=int,
        default=None,
        help="replace every weight with seeded O(1)-scale random values (a random-weight test that every "
        "path moves) and save the checkpoint to OUT/ckpt/model.safetensors",
    )
    ap.add_argument("--vit-layers", default="", help="ViT layers to dump (default: 0, 1, globals, last)")
    a = ap.parse_args()

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=a.device != "cpu")
    a.out.mkdir(parents=True, exist_ok=True)

    if a.synthetic:
        image = synthetic_scene()
        source = "synthetic (sam3-reference.py synthetic_scene, seed 3)"
    elif a.synthetic_small is not None:
        image = synthetic_small_scene(seed=a.synthetic_small)
        source = f"synthetic (sam3-reference.py synthetic_small_scene, seed {a.synthetic_small})"
    else:
        image = Image.open(a.image).convert("RGB")
        source = str(a.image)
    image.save(a.out / "image.png")
    image = Image.open(a.out / "image.png").convert("RGB")   # exactly what the port reads
    (a.out / "prompt.txt").write_text(a.prompt, encoding="utf-8")
    boxes, labels = [], []
    for e in a.exemplar:
        v = [float(x) for x in e.split(",")]
        if len(v) not in (4, 5):
            sys.exit("--exemplar x1,y1,x2,y2[,label]")
        boxes.append(v[:4])
        labels.append(int(v[4]) if len(v) == 5 else 1)
    if not a.prompt and not boxes:
        sys.exit("an empty --prompt needs --exemplar boxes")

    model, info = Sam3Model.from_pretrained(
        a.model, revision=a.revision, dtype=getattr(torch, a.dtype), attn_implementation="eager", output_loading_info=True
    )
    model.to(a.device).eval()
    # sam3.1 has no 0.5x FPN level; Sam3Model computes it and drops it (fpn_hidden_states[:-1]).
    unused = re.compile(r"^vision_encoder\.neck\.fpn_layers\.3\.")
    missing = sorted(info["missing_keys"])
    if any(not unused.match(k) for k in missing) or info["unexpected_keys"]:
        sys.exit(f"checkpoint does not fit Sam3Model: missing {missing}, unexpected {info['unexpected_keys']}")
    processor_src = a.processor or a.model
    processor = Sam3Processor.from_pretrained(processor_src, revision=None if a.processor else a.revision)
    if a.reinit is not None:
        reinit(model, a.reinit)
        (a.out / "ckpt").mkdir(exist_ok=True)
        save_file({k: v.contiguous().cpu() for k, v in model.state_dict().items()}, str(a.out / "ckpt" / "model.safetensors"))
    if boxes:
        inputs = processor(
            images=image, text=a.prompt or None, input_boxes=[boxes], input_boxes_labels=[labels], return_tensors="pt"
        )
    else:
        inputs = processor(images=image, text=a.prompt, return_tensors="pt")
    inputs = {k: v.to(a.device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(getattr(torch, a.dtype))
    if boxes:
        inputs["input_boxes"] = inputs["input_boxes"].to(getattr(torch, a.dtype))

    vcfg = model.config.vision_config.backbone_config
    L = vcfg.num_hidden_layers
    if a.vit_layers:
        vit_layers = sorted({int(x) for x in a.vit_layers.split(",")})
    else:
        vit_layers = sorted({0, 1, L - 1, *vcfg.global_attn_indexes[:2]})

    dumps = {}

    def keep(name):
        def hook(_m, _i, out):
            dumps[name] = out[0] if isinstance(out, tuple) else out
        return hook

    bb = model.vision_encoder.backbone
    hooks = [
        bb.embeddings.register_forward_hook(keep("vit_embed")),
        bb.layer_norm.register_forward_hook(keep("vit_ln_pre")),
    ]
    hooks += [bb.layers[i].register_forward_hook(keep(f"vit_layer_{i}")) for i in vit_layers]
    hooks += [
        layer.register_forward_hook(keep(f"enc_layer_{i}"))
        for i, layer in enumerate(model.detr_encoder.layers)
    ]
    hooks += [
        layer.register_forward_hook(keep(f"dec_hidden_{i}"))
        for i, layer in enumerate(model.detr_decoder.layers)
    ]

    def dec0_inputs(_m, _args, kwargs):
        dumps["dec_query_pos_0"] = kwargs["query_pos"]
        dumps["dec_rpb_0"] = kwargs["vision_cross_attn_mask"]

    hooks.append(model.detr_decoder.layers[0].register_forward_pre_hook(dec0_inputs, with_kwargs=True))

    md = model.mask_decoder

    def pixel_in(_m, args):
        dumps["mask_enc"] = args[0][-1]   # the encoder's output after the prompt cross-attention

    hooks.append(md.pixel_decoder.register_forward_pre_hook(pixel_in))
    hooks.append(md.pixel_decoder.register_forward_hook(keep("pixel_embed")))
    hooks.append(md.instance_projection.register_forward_hook(keep("instance_embed")))

    def prompt_in(_m, _args, kwargs):   # the DETR encoder's prompt: text, then geometry (if any)
        dumps["prompt_feats"] = kwargs["text_features"]
        dumps["prompt_mask"] = kwargs["text_mask"]

    hooks.append(model.detr_encoder.register_forward_pre_hook(prompt_in, with_kwargs=True))
    if boxes:
        ge = model.geometry_encoder
        hooks.append(ge.register_forward_hook(lambda _m, _i, out: dumps.__setitem__("geo_feats", out.last_hidden_state)))

        def roi_in(_m, args):
            dumps["geo_roi"] = args[0]   # [N, C, 7, 7]

        hooks.append(ge.boxes_pool_project.register_forward_pre_hook(roi_in))

    with torch.inference_mode():
        text = model.get_text_features(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], return_dict=True
        )
        vision = model.get_vision_features(pixel_values=inputs["pixel_values"])
        out = model(**inputs)
    for h in hooks:
        h.remove()

    valid = int(inputs["attention_mask"][0].sum())
    ids = inputs["input_ids"][0, :valid]
    H = W = int(math.isqrt(dumps["vit_embed"].shape[1]))
    D = vcfg.hidden_size

    g = {
        "pixel_values": f32(inputs["pixel_values"][0]),
        "input_ids": f32(ids),
        "orig_size": torch.tensor([image.height, image.width], dtype=torch.float32),
        "vit_embed": f32(dumps["vit_embed"][0]),
        "vit_ln_pre": f32(dumps["vit_ln_pre"][0].reshape(H * W, D)),
        "vit_layer_ids": torch.tensor(vit_layers, dtype=torch.float32),
        "vit_out": f32(vision.last_hidden_state[0]),
        "text_hidden": f32(text.last_hidden_state[0, :valid]),
        "text_feats": f32(text.pooler_output[0, :valid]),
        "dec_query_pos_0": f32(dumps["dec_query_pos_0"][0]),
        "dec_rpb_0": f32(dumps["dec_rpb_0"][0]),
        "mask_enc": f32(dumps["mask_enc"][0].flatten(1).transpose(0, 1)),
        "pixel_embed": f32(dumps["pixel_embed"][0]),
        "instance_embed": f32(dumps["instance_embed"][0]),
        "pred_logits": f32(out.pred_logits[0]),
        "presence_logits": f32(out.presence_logits[0]),
        "pred_boxes": f32(out.pred_boxes[0]),
        "pred_masks": f32(out.pred_masks[0]),
        "semantic_seg": f32(out.semantic_seg[0, 0]),
    }
    if boxes:
        roi = dumps["geo_roi"]
        g["input_boxes"] = f32(inputs["input_boxes"][0])   # [N, 4] normalized cxcywh
        g["input_boxes_labels"] = f32(inputs["input_boxes_labels"][0])
        g["exemplar_boxes"] = torch.tensor(boxes, dtype=torch.float32)   # [N, 4] pixels xyxy
        g["geo_roi"] = f32(roi.permute(0, 2, 3, 1).reshape(-1, roi.shape[1]))
        g["geo_feats"] = f32(dumps["geo_feats"][0])
        g["prompt_feats"] = f32(dumps["prompt_feats"][0][dumps["prompt_mask"][0]])   # valid rows (no CLIP padding)
    for i in vit_layers:
        g[f"vit_layer_{i}"] = f32(dumps[f"vit_layer_{i}"][0].reshape(H * W, D))
    for lvl, (feat, pos) in enumerate(zip(vision.fpn_hidden_states[:3], vision.fpn_position_encoding[:3])):
        g[f"fpn_{lvl}"] = f32(feat[0])
        g[f"fpn_pos_{lvl}"] = f32(pos[0])
    n_enc = len(model.detr_encoder.layers)
    for i in range(n_enc):
        g[f"enc_layer_{i}"] = f32(dumps[f"enc_layer_{i}"][0])
    n_dec = len(model.detr_decoder.layers)
    for i in range(n_dec):
        g[f"dec_hidden_{i}"] = f32(dumps[f"dec_hidden_{i}"][0])

    # The decoder's per-layer boxes and presence, recomputed from the encoder outputs (the
    # forward keeps them only inside its output object).
    with torch.inference_mode():
        enc = model.detr_encoder(
            vision_features=[vision.fpn_hidden_states[2]],
            text_features=dumps["prompt_feats"],
            vision_pos_embeds=[vision.fpn_position_encoding[2]],
            text_mask=dumps["prompt_mask"],
        )
        dec = model.detr_decoder(
            vision_features=enc.last_hidden_state,
            text_features=enc.text_features,
            vision_pos_encoding=enc.pos_embeds_flattened,
            text_mask=dumps["prompt_mask"],
            spatial_shapes=enc.spatial_shapes,
        )
        offsets = model.detr_decoder.box_head(dec.intermediate_hidden_states)
        refined = (transformers.models.sam3.modeling_sam3.inverse_sigmoid(dec.reference_boxes) + offsets).sigmoid()
    g["dec_ref_boxes"] = f32(dec.reference_boxes[:, 0])     # [layers, Q, 4] cxcywh, each layer's input
    g["dec_boxes"] = f32(refined[:, 0])                     # [layers, Q, 4] cxcywh, each layer's output
    g["dec_presence"] = f32(dec.presence_logits[:, 0, 0])   # [layers]
    g["dec_queries"] = f32(dec.intermediate_hidden_states[-1, 0])   # output_layer_norm(last)

    post = processor.post_process_instance_segmentation(
        out, threshold=a.threshold, mask_threshold=a.mask_threshold, target_sizes=[(image.height, image.width)]
    )[0]
    g["post_threshold"] = torch.tensor([a.threshold, a.mask_threshold], dtype=torch.float32)
    g["post_scores"] = f32(post["scores"])
    g["post_boxes"] = f32(post["boxes"])
    g["post_masks"] = f32(post["masks"].to(torch.uint8))
    save_file(g, str(a.out / "reference.safetensors"))

    try:
        from huggingface_hub import model_info

        sha = model_info(a.model, revision=a.revision).sha
    except Exception:  # a local folder
        sha = a.revision
    convert = Path(a.model) / "convert.json"
    meta = dict(
        model=a.model,
        revision=sha,
        processor=processor_src,
        converted_from=json.loads(convert.read_text()) if convert.is_file() else None,
        missing_unused_keys=missing,
        image=source,
        image_size=[image.width, image.height],
        prompt=a.prompt,
        exemplars=[b + [lab] for b, lab in zip(boxes, labels)],
        valid_tokens=valid,
        threshold=a.threshold,
        mask_threshold=a.mask_threshold,
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        machine=platform.machine(),
        dtype=a.dtype,
        vit_layers=vit_layers,
        kept=int(post["scores"].numel()),
        presence=float(out.presence_logits[0, 0]),
        top_scores=[round(float(s), 4) for s in post["scores"][:10]],
    )
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    if a.with_fp64 and a.dtype == "float32":
        argv = [x for x in sys.argv[1:] if x != "--with-fp64"]
        at = argv.index("--out")
        argv[at + 1] = str(a.out / "fp64")
        subprocess.run([sys.executable, __file__, *argv, "--dtype", "float64"], check=True)


if __name__ == "__main__":
    main()
