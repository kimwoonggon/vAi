"""SAM 3 click (point / box) golden dumps: Hugging Face transformers' Sam3TrackerModel (Apache-2.0).

    python sam3-tracker-reference.py --out DIR [--model data/ckpts/sam3/facebook-sam3.1]
                                     [--image PATH | --synthetic | --synthetic-small SEED]
                                     --clicks JSON [--dtype float32|float64|float16] [--device cpu|mps]
                                     [--with-fp64]

The interactive head on one image: the tracker's own FPN neck on the shared ViT, the prompt
encoder (random Fourier positions, point / box / no-mask embeddings, the mask embedding of a
previous mask), the two-way transformer mask decoder, its upscaling, hypernetwork MLPs, IoU and
object-score heads. --clicks is a JSON list of clicks, run one after another on the same image:

    [{"points": [[x, y, label], ...], "box": [x1, y1, x2, y2], "multimask": true, "refine": j}, ...]

in the image's own pixels; label 1 positive, 0 negative; "box" and "points" each optional;
"refine": the index of an earlier click whose best mask (the highest predicted IoU among its
outputs) goes back in as the mask prompt (input_masks, its 288 x 288 logits).

Writes DIR/reference.safetensors (F32; per click c<i>_*), DIR/image.png, DIR/meta.json. With
--with-fp64 also DIR/fp64/ (the same run in float64: the golden's own FP32 noise).

Data: data/ckpts/sam3/facebook-sam3.1 holds the interactive head as prepare-assets.py remaps it
(convert-checkpoint.py: sam3.1's interactive_sam_* under Sam3TrackerModel's names; the image
positional encoding is the prompt encoder's own matrix, as Hugging Face ties them).
"""

import argparse
import importlib.util
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import torch
import transformers
from PIL import Image
from safetensors.torch import save_file
from transformers import Sam3TrackerModel, Sam3TrackerProcessor

sys.dont_write_bytecode = True
_spec = importlib.util.spec_from_file_location("sam3ref", Path(__file__).with_name("sam3-reference.py"))
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)


def f32(t):
    return t.detach().to(torch.float32).contiguous().cpu()


def hwc(t):
    """[C, H, W] -> [H * W, C] (the port's channels-last rows)."""
    return f32(t.flatten(1).transpose(0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[3] / "data/ckpts/sam3/facebook-sam3.1"))
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64", "float16"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--with-fp64", action="store_true")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=Path)
    src.add_argument("--synthetic", action="store_true")
    src.add_argument("--synthetic-small", type=int, metavar="SEED")
    ap.add_argument("--clicks", required=True, help="JSON list of clicks (see the docstring)")
    a = ap.parse_args()

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=a.device != "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    clicks = json.loads(a.clicks)

    if a.synthetic:
        image, source = _ref.synthetic_scene(), "synthetic (sam3-reference.py synthetic_scene, seed 3)"
    elif a.synthetic_small is not None:
        image = _ref.synthetic_small_scene(seed=a.synthetic_small)
        source = f"synthetic (sam3-reference.py synthetic_small_scene, seed {a.synthetic_small})"
    else:
        image, source = Image.open(a.image).convert("RGB"), str(a.image)
    image.save(a.out / "image.png")
    image = Image.open(a.out / "image.png").convert("RGB")

    dtype = getattr(torch, a.dtype)
    model, info = Sam3TrackerModel.from_pretrained(
        a.model, dtype=dtype, attn_implementation="eager", output_loading_info=True
    )
    # sam3.1 has no 0.5x level: the tracker zips the neck's outputs with its three
    # backbone_feature_sizes and drops the fourth. Zeroed so the dump is deterministic.
    unused = re.compile(r"^vision_encoder\.neck\.fpn_layers\.3\.")
    missing = sorted(info["missing_keys"])
    if any(not unused.match(k) for k in missing) or info["unexpected_keys"]:
        sys.exit(f"checkpoint does not fit Sam3TrackerModel: missing {missing}, unexpected {info['unexpected_keys']}")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if unused.match(name):
                p.zero_()
    model.to(a.device).eval()
    processor = Sam3TrackerProcessor.from_pretrained(a.model)
    dec = model.mask_decoder

    pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(a.device, dtype)
    with torch.inference_mode():
        embeds = model.get_image_embeddings(pixels)   # [s0 32x288^2, s1 64x144^2, 256x72^2 + no-mem]
        image_pe = model.get_image_wide_positional_embeddings()
    g = {
        "click_count": torch.tensor([len(clicks)], dtype=torch.float32),
        "orig_size": torch.tensor([image.height, image.width], dtype=torch.float32),
        "pixel_values": f32(pixels[0]),
        "trk_feat_s0": hwc(embeds[0][0]),
        "trk_feat_s1": hwc(embeds[1][0]),
        "trk_embed": hwc(embeds[2][0]),
        "image_pe": hwc(image_pe[0]),
    }

    dumps = {}

    def keep(name):
        def hook(_m, _i, out):
            dumps[name] = out
        return hook

    hooks = [dec.transformer.register_forward_hook(keep("transformer")),
             dec.upscale_conv2.register_forward_hook(keep("upconv2"))]
    hooks += [m.register_forward_hook(keep(f"hyper{i}")) for i, m in enumerate(dec.output_hypernetworks_mlps)]

    def prompt_out(_m, _i, out):
        dumps["sparse"], dumps["dense"] = out

    hooks.append(model.prompt_encoder.register_forward_hook(prompt_out))

    best_logits, summary = [], []
    for i, c in enumerate(clicks):
        pts = c.get("points")
        kw = {}
        if pts:
            kw["input_points"] = [[[[float(x), float(y)] for x, y, _ in pts]]]
            kw["input_labels"] = [[[int(l) for _, _, l in pts]]]
        if c.get("box"):
            kw["input_boxes"] = [[[float(v) for v in c["box"]]]]
        inputs = processor(images=image, return_tensors="pt", **kw)
        call = {k: inputs[k].to(a.device) for k in ("input_points", "input_labels", "input_boxes") if k in inputs}
        if "input_points" in call:
            call["input_points"] = call["input_points"].to(dtype)
        if "input_boxes" in call:
            call["input_boxes"] = call["input_boxes"].to(dtype)
        refine = c.get("refine")
        if refine is not None:
            call["input_masks"] = best_logits[refine]
        multimask = bool(c.get("multimask", False))
        with torch.inference_mode():
            # All four mask tokens' outputs: multimask (tokens 1..3) and token 0 without the
            # stability fallback; then the answer as the model gives it.
            stab = dec.dynamic_multimask_via_stability
            dec.dynamic_multimask_via_stability = False
            single = model(image_embeddings=embeds, multimask_output=False, **call)
            dec.dynamic_multimask_via_stability = stab
            multi = model(image_embeddings=embeds, multimask_output=True, **call)
            queries, keys = dumps["transformer"]
            sparse, dense = dumps["sparse"], dumps["dense"]
            hyper = torch.stack([dumps[f"hyper{j}"][0, 0] for j in range(4)])
            up = torch.nn.functional.gelu(dumps["upconv2"] + embeds[0])
            out = multi if multimask else model(image_embeddings=embeds, multimask_output=False, **call)
        masks_all = torch.cat([single.pred_masks[0, 0], multi.pred_masks[0, 0]])
        iou_all = torch.cat([single.iou_scores[0, 0], multi.iou_scores[0, 0]])
        best = int(out.iou_scores[0, 0].argmax())
        best_logits.append(out.pred_masks[0, :, best : best + 1].clone())   # [1, 1, 288, 288]
        # Which token the answer came from (single mask: 0, or the multimask fallback's 1..3).
        chosen = [int(torch.nonzero((masks_all == m).flatten(1).all(1))[0]) for m in out.pred_masks[0, 0]]
        post = processor.post_process_masks(out.pred_masks.float().cpu(), inputs["original_sizes"])[0][0]
        p = f"c{i}_"
        g[p + "points"] = torch.tensor([[float(x), float(y), float(l)] for x, y, l in (pts or [])],
                                       dtype=torch.float32).reshape(-1, 3)
        g[p + "box"] = torch.tensor(c.get("box") or [], dtype=torch.float32)
        g[p + "opts"] = torch.tensor([float(multimask), float(-1 if refine is None else refine)])
        g[p + "sparse"] = f32(sparse[0, 0])
        if refine is not None:
            g[p + "dense"] = hwc(dense[0])
        g[p + "queries"] = f32(queries[0, 0])
        g[p + "keys"] = f32(keys[0, 0])
        g[p + "upscaled"] = hwc(up[0])
        g[p + "hyper"] = f32(hyper)
        g[p + "masks_all"] = f32(masks_all)
        g[p + "iou_all"] = f32(iou_all)
        g[p + "obj"] = f32(single.object_score_logits[0, 0])
        g[p + "pred_masks"] = f32(out.pred_masks[0, 0])
        g[p + "iou"] = f32(out.iou_scores[0, 0])
        g[p + "chosen"] = torch.tensor(chosen, dtype=torch.float32)
        g[p + "post_masks"] = f32(post.to(torch.uint8))
        # The stability score of token 0 (the single-mask fallback's input), recomputed as HF does.
        stability = dec._get_stability_scores(single.pred_masks[0, 0:1].float())
        g[p + "stability"] = f32(stability.reshape(1))
        summary.append(dict(click=c, chosen=chosen, iou=[round(float(v), 4) for v in out.iou_scores[0, 0]],
                            obj=round(float(single.object_score_logits[0, 0]), 3),
                            stability=round(float(stability), 4),
                            area=[round(float(m.float().mean()), 4) for m in post]))
    for h in hooks:
        h.remove()
    save_file(g, str(a.out / "reference.safetensors"))

    convert = Path(a.model) / "convert.json"
    meta = dict(
        model=a.model,
        converted_from=json.loads(convert.read_text()) if convert.is_file() else None,
        missing_unused_keys=missing,
        image=source,
        image_size=[image.width, image.height],
        clicks=summary,
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        dtype=a.dtype,
        device=a.device,
    )
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(summary, indent=1))
    if a.with_fp64 and a.dtype == "float32":
        argv = [x for x in sys.argv[1:] if x != "--with-fp64"]
        at = argv.index("--out")
        argv[at + 1] = str(a.out / "fp64")
        subprocess.run([sys.executable, __file__, *argv, "--dtype", "float64"], check=True)


if __name__ == "__main__":
    main()
