#!/usr/bin/env python3
# =============================================================================
#   Written by   (contributor)
#   Task         Remap an original SAM 3 / SAM 3.1 checkpoint (sam3.pt,
#                sam3.1_multiplex.pt) into Hugging Face's naming, as one
#                model.safetensors laid out like facebook/sam3's: the image
#                detector (Sam3Model, detector_model.*) and the interactive
#                point / box head (Sam3TrackerModel: tracker_neck.*, and the
#                prompt encoder, mask decoder, no-memory embedding and image
#                positional encoding under tracker_model.*).
#                  convert-checkpoint.py --src sam3.1_multiplex.pt --out DIR
#                      [--config config.json] [--check model.safetensors]
#                --check  compares every tensor written with a reference
#                         safetensors (facebook/sam3's model.safetensors):
#                         keys, shapes and values must be identical; exit 1
#                         otherwise.
#   Notes        The checkpoint is opened with torch.load(weights_only=True)
#                only, so no pickled code runs; a file that needs more is
#                refused. Values are copied bit for bit (FP32 in, FP32 out):
#                no cast, no quantization.
#                The key table follows the renames of Hugging Face transformers'
#                convert_sam3_to_hf.py / convert_sam3_video_to_hf.py
#                (Apache-2.0, (c) Meta AI Authors and The HuggingFace Inc.
#                team); this file is our own code, written against them.
#                The interactive head: sam3.pt's sam2_convs, tracker.sam_*
#                and tracker.no_mem_embed; sam3.1's interactive_convs,
#                tracker.model.interactive_sam_* and
#                tracker.model.interactivity_no_mem_embed (the same modules
#                and shapes, retrained; interactive_convs equals sam2_convs
#                bit for bit, without its unused 0.5x level). The image
#                positional encoding is the prompt encoder's own random
#                Fourier matrix, as Hugging Face ties them
#                (shared_image_embedding); sam3.1's separate image_pe_layer
#                belongs to the multiplex video decoder: it is written alone to
#                sam31-video-image-pe.safetensors, for a must-fail mutation only.
#                What neither image model uses is dropped and listed: the
#                video tracker (memory, multiplex decoder, pointers), the
#                video FPN neck (propagation_convs in sam3.1), the ViT's
#                precomputed RoPE tables (freqs_cis; HF recomputes them), and
#                the point-prompt projections (geometry_encoder.points_*,
#                which Sam3Model does not hold either). sam3.1 has no
#                0.5x FPN level (fpn_layers.3); Sam3Model computes that level
#                and discards it (fpn_hidden_states[:-1]), so its absence does
#                not change any output.
# =============================================================================
import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

OUT_PREFIX = "detector_model."   # as in facebook/sam3's model.safetensors
TRACKER_PREFIXES = ("tracker_neck.", "tracker_model.")

# The interactive head's source prefixes (sam3.pt, sam3.1_multiplex.pt) -> facebook/sam3's.
TRACKER_SOURCES = [
    (r"^detector\.backbone\.vision_backbone\.(?:sam2|interactive)_convs\.(\d+)\.", r"tracker_neck.fpn_layers.\1."),
    (r"^tracker\.(?:model\.interactive_)?sam_prompt_encoder\.", "tracker_model.prompt_encoder."),
    (r"^tracker\.(?:model\.interactive_)?sam_mask_decoder\.", "tracker_model.mask_decoder."),
    (r"^tracker\.(?:no_mem_embed|model\.interactivity_no_mem_embed)$", "tracker_model.no_memory_embedding"),
]

# Applied in order after the prefix change (Hugging Face's KEYS_TO_MODIFY_MAPPING, as regexes).
TRACKER_RENAMES = [
    (r"^(tracker_neck\.fpn_layers\.\d+\.)dconv_2x2(_0)?\.", r"\1scale_layers.0."),
    (r"^(tracker_neck\.fpn_layers\.\d+\.)dconv_2x2_1\.", r"\1scale_layers.2."),
    (r"^(tracker_neck\.fpn_layers\.\d+\.)conv_1x1\.", r"\1proj1."),
    (r"^(tracker_neck\.fpn_layers\.\d+\.)conv_3x3\.", r"\1proj2."),
    (r"\.out_proj\.", ".o_proj."),
    (r"\.norm(\d)\.", r".layer_norm\1."),
    (r"\.norm_final_attn\.", ".layer_norm_final_attn."),
    (r"\.mlp\.lin1\.", ".mlp.proj_in."),
    (r"\.mlp\.lin2\.", ".mlp.proj_out."),
    (r"\.output_upscaling\.0\.", ".upscale_conv1."),
    (r"\.output_upscaling\.1\.", ".upscale_layer_norm."),
    (r"\.output_upscaling\.3\.", ".upscale_conv2."),
    (r"\.(iou_prediction_head|output_hypernetworks_mlps\.\d+|pred_obj_score_head)\.layers\.0\.", r".\1.proj_in."),
    (r"\.(iou_prediction_head|output_hypernetworks_mlps\.\d+|pred_obj_score_head)\.layers\.1\.", r".\1.layers.0."),
    (r"\.(iou_prediction_head|output_hypernetworks_mlps\.\d+|pred_obj_score_head)\.layers\.2\.", r".\1.proj_out."),
    (r"\.mask_downscaling\.0\.", ".mask_embed.conv1."),
    (r"\.mask_downscaling\.1\.", ".mask_embed.layer_norm1."),
    (r"\.mask_downscaling\.3\.", ".mask_embed.conv2."),
    (r"\.mask_downscaling\.4\.", ".mask_embed.layer_norm2."),
    (r"\.mask_downscaling\.6\.", ".mask_embed.conv3."),
    (r"\.pe_layer\.positional_encoding_gaussian_matrix$", ".shared_embedding.positional_embedding"),
    (r"\.point_embeddings\.", ".point_embed."),
]

# The reference keys an image model reads: the detector, and the interactive head.
IMAGE_KEYS = r"^(detector_model\.|tracker_neck\.|tracker_model\.(prompt_encoder|mask_decoder|no_memory_embedding|shared_image_embedding))"


def tracker_key(key):
    """The interactive head's name for an original key, or None if the key is not part of it."""
    for pattern, repl in TRACKER_SOURCES:
        new, n = re.subn(pattern, repl, key)
        if n:
            break
    else:
        return None
    for pattern, repl in TRACKER_RENAMES:
        new = re.sub(pattern, repl, new)
    return new


def convert_tracker(raw, dtype=torch.float32):
    """The interactive head under facebook/sam3's names (tracker_neck.*, tracker_model.*)."""
    state = {}
    for key, value in raw.items():
        new = tracker_key(key)
        if new is None:
            continue
        if not torch.is_tensor(value) or value.dtype != dtype:
            raise SystemExit(f"convert-checkpoint: {key} is not a {dtype} tensor")
        if new in state:
            raise SystemExit(f"convert-checkpoint: two keys map to {new}")
        state[new] = value
    pe = "tracker_model.prompt_encoder.point_embed."
    parts = [state.pop(f"{pe}{i}.weight") for i in range(4)]
    state[pe + "weight"] = torch.cat(parts, dim=0)
    state["tracker_model.shared_image_embedding.positional_embedding"] = state[
        "tracker_model.prompt_encoder.shared_embedding.positional_embedding"
    ].clone()
    return {k: v.contiguous() for k, v in state.items()}

# Applied in order to a detector key (its "detector." / "sam3_model." prefix gone).
RENAMES = [
    # ViT
    (r"^backbone\.vision_backbone\.trunk\.pos_embed$", "vision_encoder.backbone.embeddings.position_embeddings"),
    (r"^backbone\.vision_backbone\.trunk\.patch_embed\.proj\.", "vision_encoder.backbone.embeddings.patch_embeddings.projection."),
    (r"^backbone\.vision_backbone\.trunk\.ln_pre\.", "vision_encoder.backbone.layer_norm."),
    (r"^backbone\.vision_backbone\.trunk\.blocks\.(\d+)\.norm(\d)\.", r"vision_encoder.backbone.layers.\1.layer_norm\2."),
    (r"^backbone\.vision_backbone\.trunk\.blocks\.(\d+)\.attn\.qkv\.", r"vision_encoder.backbone.layers.\1.attention.qkv."),
    (r"^backbone\.vision_backbone\.trunk\.blocks\.(\d+)\.attn\.proj\.", r"vision_encoder.backbone.layers.\1.attention.o_proj."),
    (r"^backbone\.vision_backbone\.trunk\.blocks\.(\d+)\.mlp\.", r"vision_encoder.backbone.layers.\1.mlp."),
    # FPN neck (the detector's)
    (r"^backbone\.vision_backbone\.convs\.(\d+)\.dconv_2x2(_0)?\.", r"vision_encoder.neck.fpn_layers.\1.scale_layers.0."),
    (r"^backbone\.vision_backbone\.convs\.(\d+)\.dconv_2x2_1\.", r"vision_encoder.neck.fpn_layers.\1.scale_layers.2."),
    (r"^backbone\.vision_backbone\.convs\.(\d+)\.conv_1x1\.", r"vision_encoder.neck.fpn_layers.\1.proj1."),
    (r"^backbone\.vision_backbone\.convs\.(\d+)\.conv_3x3\.", r"vision_encoder.neck.fpn_layers.\1.proj2."),
    # CLIP text encoder
    (r"^backbone\.language_backbone\.encoder\.token_embedding\.", "text_encoder.text_model.embeddings.token_embedding."),
    (r"^backbone\.language_backbone\.encoder\.positional_embedding$", "text_encoder.text_model.embeddings.position_embedding.weight"),
    (r"^backbone\.language_backbone\.encoder\.ln_final\.", "text_encoder.text_model.final_layer_norm."),
    (r"^backbone\.language_backbone\.encoder\.text_projection$", "text_encoder.text_projection.weight"),
    (r"^backbone\.language_backbone\.encoder\.transformer\.resblocks\.(\d+)\.attn\.in_proj_", r"text_encoder.text_model.encoder.layers.\1.self_attn.in_proj_"),
    (r"^backbone\.language_backbone\.encoder\.transformer\.resblocks\.(\d+)\.attn\.out_proj\.", r"text_encoder.text_model.encoder.layers.\1.self_attn.out_proj."),
    (r"^backbone\.language_backbone\.encoder\.transformer\.resblocks\.(\d+)\.ln_(\d)\.", r"text_encoder.text_model.encoder.layers.\1.layer_norm\2."),
    (r"^backbone\.language_backbone\.encoder\.transformer\.resblocks\.(\d+)\.mlp\.c_fc\.", r"text_encoder.text_model.encoder.layers.\1.mlp.fc1."),
    (r"^backbone\.language_backbone\.encoder\.transformer\.resblocks\.(\d+)\.mlp\.c_proj\.", r"text_encoder.text_model.encoder.layers.\1.mlp.fc2."),
    (r"^backbone\.language_backbone\.resizer\.", "text_projection."),
    # Geometry encoder (box / point prompts; loaded, unused by text prompts)
    (r"^geometry_encoder\.encode\.(\d+)\.cross_attn_image\.out_proj\.", r"geometry_encoder.layers.\1.cross_attn.o_proj."),
    (r"^geometry_encoder\.encode\.(\d+)\.cross_attn_image\.", r"geometry_encoder.layers.\1.cross_attn."),
    (r"^geometry_encoder\.encode\.(\d+)\.self_attn\.out_proj\.", r"geometry_encoder.layers.\1.self_attn.o_proj."),
    (r"^geometry_encoder\.encode\.(\d+)\.self_attn\.", r"geometry_encoder.layers.\1.self_attn."),
    (r"^geometry_encoder\.encode\.(\d+)\.linear(\d)\.", r"geometry_encoder.layers.\1.mlp.fc\2."),
    (r"^geometry_encoder\.encode\.(\d+)\.norm(\d)\.", r"geometry_encoder.layers.\1.layer_norm\2."),
    (r"^geometry_encoder\.img_pre_norm\.", "geometry_encoder.vision_layer_norm."),
    (r"^geometry_encoder\.norm\.", "geometry_encoder.prompt_layer_norm."),
    (r"^geometry_encoder\.encode_norm\.", "geometry_encoder.output_layer_norm."),
    (r"^geometry_encoder\.(\w+_project|cls_embed|label_embed|final_proj)\.", r"geometry_encoder.\1."),
    # DETR encoder
    (r"^transformer\.encoder\.layers\.(\d+)\.cross_attn_image\.out_proj\.", r"detr_encoder.layers.\1.cross_attn.o_proj."),
    (r"^transformer\.encoder\.layers\.(\d+)\.cross_attn_image\.", r"detr_encoder.layers.\1.cross_attn."),
    (r"^transformer\.encoder\.layers\.(\d+)\.self_attn\.out_proj\.", r"detr_encoder.layers.\1.self_attn.o_proj."),
    (r"^transformer\.encoder\.layers\.(\d+)\.self_attn\.", r"detr_encoder.layers.\1.self_attn."),
    (r"^transformer\.encoder\.layers\.(\d+)\.linear(\d)\.", r"detr_encoder.layers.\1.mlp.fc\2."),
    (r"^transformer\.encoder\.layers\.(\d+)\.norm(\d)\.", r"detr_encoder.layers.\1.layer_norm\2."),
    # DETR decoder
    (r"^transformer\.decoder\.(query_embed|reference_points|presence_token)\.", r"detr_decoder.\1."),
    (r"^transformer\.decoder\.presence_token_head\.layers\.(\d)\.", lambda m: f"detr_decoder.presence_head.layer{int(m[1]) + 1}."),
    (r"^transformer\.decoder\.presence_token_out_norm\.", "detr_decoder.presence_layer_norm."),
    (r"^transformer\.decoder\.norm\.", "detr_decoder.output_layer_norm."),
    (r"^transformer\.decoder\.bbox_embed\.layers\.(\d)\.", lambda m: f"detr_decoder.box_head.layer{int(m[1]) + 1}."),
    (r"^transformer\.decoder\.ref_point_head\.layers\.(\d)\.", lambda m: f"detr_decoder.ref_point_head.layer{int(m[1]) + 1}."),
    (r"^transformer\.decoder\.boxRPB_embed_([xy])\.layers\.(\d)\.", lambda m: f"detr_decoder.box_rpb_embed_{m[1]}.layer{int(m[2]) + 1}."),
    (r"^transformer\.decoder\.layers\.(\d+)\.self_attn\.out_proj\.", r"detr_decoder.layers.\1.self_attn.o_proj."),
    (r"^transformer\.decoder\.layers\.(\d+)\.self_attn\.", r"detr_decoder.layers.\1.self_attn."),
    (r"^transformer\.decoder\.layers\.(\d+)\.ca_text\.out_proj\.", r"detr_decoder.layers.\1.text_cross_attn.o_proj."),
    (r"^transformer\.decoder\.layers\.(\d+)\.ca_text\.", r"detr_decoder.layers.\1.text_cross_attn."),
    (r"^transformer\.decoder\.layers\.(\d+)\.cross_attn\.out_proj\.", r"detr_decoder.layers.\1.vision_cross_attn.o_proj."),
    (r"^transformer\.decoder\.layers\.(\d+)\.cross_attn\.", r"detr_decoder.layers.\1.vision_cross_attn."),
    (r"^transformer\.decoder\.layers\.(\d+)\.linear(\d)\.", r"detr_decoder.layers.\1.mlp.fc\2."),
    (r"^transformer\.decoder\.layers\.(\d+)\.norm1\.", r"detr_decoder.layers.\1.vision_cross_attn_layer_norm."),
    (r"^transformer\.decoder\.layers\.(\d+)\.catext_norm\.", r"detr_decoder.layers.\1.text_cross_attn_layer_norm."),
    (r"^transformer\.decoder\.layers\.(\d+)\.norm2\.", r"detr_decoder.layers.\1.self_attn_layer_norm."),
    (r"^transformer\.decoder\.layers\.(\d+)\.norm3\.", r"detr_decoder.layers.\1.mlp_layer_norm."),
    # Dot-product scoring
    (r"^dot_prod_scoring\.prompt_mlp\.layers\.(\d)\.", lambda m: f"dot_product_scoring.text_mlp.layer{int(m[1]) + 1}."),
    (r"^dot_prod_scoring\.prompt_mlp\.out_norm\.", "dot_product_scoring.text_mlp_out_norm."),
    (r"^dot_prod_scoring\.prompt_proj\.", "dot_product_scoring.text_proj."),
    (r"^dot_prod_scoring\.hs_proj\.", "dot_product_scoring.query_proj."),
    # Mask decoder
    (r"^segmentation_head\.pixel_decoder\.", "mask_decoder.pixel_decoder."),
    (r"^segmentation_head\.(mask_predictor\.)?mask_embed\.layers\.", "mask_decoder.mask_embedder.layers."),
    (r"^segmentation_head\.instance_seg_head\.", "mask_decoder.instance_projection."),
    (r"^segmentation_head\.semantic_seg_head\.", "mask_decoder.semantic_projection."),
    (r"^segmentation_head\.cross_attend_prompt\.out_proj\.", "mask_decoder.prompt_cross_attn.o_proj."),
    (r"^segmentation_head\.cross_attend_prompt\.", "mask_decoder.prompt_cross_attn."),
    (r"^segmentation_head\.cross_attn_norm\.", "mask_decoder.prompt_cross_attn_norm."),
]

# Detector keys the image model does not hold.
DROPS = [
    r"\.attn\.freqs_cis$",
    r"^backbone\.vision_backbone\.(interactive|propagation|sam2)_convs\.",
    r"^geometry_encoder\.points_\w+_project\.",   # point prompts; Sam3Model has none
]


def rename(key):
    for pattern, repl in RENAMES:
        new, n = re.subn(pattern, repl, key)
        if n:
            return new
    return None


def split3(state, key, a, b):
    """Splits a fused [3 * n, ...] q / k / v tensor into a's q_proj, k_proj, v_proj."""
    for name, part in zip(("q_proj", "k_proj", "v_proj"), torch.chunk(state.pop(key), 3, dim=0)):
        state[key.replace(a, f"{name}{b}")] = part.contiguous()


def convert(raw, dtype=torch.float32):
    """(detector state under Sam3Model's names, dropped detector keys, other keys); every tensor must be dtype."""
    detector, dropped, other = {}, [], []
    for key, value in raw.items():
        for prefix in ("detector.", "sam3_model."):
            if key.startswith(prefix):
                break
        else:
            other.append(key)
            continue
        key = key[len(prefix):]
        if any(re.search(p, key) for p in DROPS):
            dropped.append(key)
            continue
        new = rename(key)
        if new is None:
            raise SystemExit(f"convert-checkpoint: no rename for detector key {key}")
        if not torch.is_tensor(value) or value.dtype != dtype:
            raise SystemExit(f"convert-checkpoint: {key} is not a {dtype} tensor")
        if new in detector:
            raise SystemExit(f"convert-checkpoint: two keys map to {new}")
        detector[new] = value

    # Value changes: the cls token's position, fused projections, CLIP's transposed projection
    pos = "vision_encoder.backbone.embeddings.position_embeddings"
    detector[pos] = detector[pos][:, 1:, :]
    for key in [k for k in detector if ".attention.qkv." in k]:
        split3(detector, key, "qkv.", ".")
    for key in [k for k in detector if ".in_proj_" in k]:
        split3(detector, key, "in_proj_", ".")
    proj = "text_encoder.text_projection.weight"
    if proj in detector:   # CLIP's own projection, unused by the detector; some copies omit it
        detector[proj] = detector[proj].T
    state = {OUT_PREFIX + k: v.contiguous() for k, v in detector.items()}
    return state, dropped, other


VIDEO_PE = "tracker.model.image_pe_layer.positional_encoding_gaussian_matrix"
VIDEO_PE_FILE = "sam31-video-image-pe.safetensors"


def save_video_pe(raw, out):
    """sam3.1's video-only image_pe_layer, alone in a file of its own (no Hugging Face model reads
    it): the click head's must-fail mutation demo-sam3 --perturb image-pe uses it in place of the
    prompt encoder's matrix."""
    if VIDEO_PE in raw:
        save_file({"sam31_unused.image_pe_layer.positional_encoding_gaussian_matrix": raw[VIDEO_PE].contiguous()},
                  Path(out) / VIDEO_PE_FILE, metadata={"format": "pt", "source": "sam3.1_multiplex.pt"})


def check(state, reference):
    bad = 0
    with safe_open(reference, "pt") as f:
        ref_keys = {k for k in f.keys() if re.match(IMAGE_KEYS, k)}
        missing, extra = sorted(ref_keys - state.keys()), sorted(state.keys() - ref_keys)
        for k in missing:
            print(f"  missing  {k}")
        for k in extra:
            print(f"  extra    {k}")
        for k in sorted(ref_keys & state.keys()):
            r, s = f.get_tensor(k), state[k]
            if r.shape != s.shape or r.dtype != s.dtype:
                print(f"  shape    {k}: {tuple(s.shape)} {s.dtype} vs {tuple(r.shape)} {r.dtype}")
                bad += 1
            elif not torch.equal(r, s):
                print(f"  values   {k}: max |diff| {(r - s).abs().max().item():.3e}")
                bad += 1
    ok = not (missing or extra or bad)
    print(f"check against {reference}: {len(ref_keys)} reference tensors, {len(missing)} missing, "
          f"{len(extra)} extra, {bad} differing -> {'IDENTICAL' if ok else 'MISMATCH'}")
    return ok


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="sam3.pt or sam3.1_multiplex.pt")
    ap.add_argument("--out", help="directory for model.safetensors (and config.json)")
    ap.add_argument("--config", help="config.json to copy next to it")
    ap.add_argument("--check", help="reference safetensors the result must equal")
    args = ap.parse_args()

    try:
        raw = torch.load(args.src, map_location="cpu", weights_only=True, mmap=True)
    except Exception as e:   # weights_only refused something: never retry without it
        sys.exit(f"convert-checkpoint: torch.load(weights_only=True) refused {args.src}: {e}")
    if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
        raw = raw["model"]

    state, dropped, other = convert(raw)
    tracker = convert_tracker(raw)
    used = {k for k in raw if tracker_key(k) is not None}
    video = sorted({re.sub(r"\.(\d+\..*|weight|bias)$", "", k) for k in other if k not in used})
    print(f"{args.src}: {len(raw)} tensors -> {len(state)} detector + {len(tracker)} interactive-head tensors; "
          f"{len([k for k in other if k not in used])} video-tracker and {len(dropped)} other unused tensors dropped")
    print("  video tracker (dropped): " + ", ".join(video))
    state.update(tracker)
    groups = sorted({re.sub(r"\.(\d+\..*|weight|bias)$", "", k) for k in dropped})
    print("  unused detector tensors: " + ", ".join(groups))

    ok = True
    if args.check:
        ok = check(state, args.check)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        save_file(state, out / "model.safetensors", metadata={"format": "pt", "source": Path(args.src).name})
        save_video_pe(raw, out)
        if args.config:
            shutil.copyfile(args.config, out / "config.json")
        manifest = {
            "source": Path(args.src).name,
            "source_sha256": sha256(args.src),
            "model.safetensors_sha256": sha256(out / "model.safetensors"),
            "tensors": len(state),
            "interactive_head": len(tracker),
            "dropped_detector": len(dropped),
            "dropped_other": len(other),
        }
        (out / "convert.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"wrote {out / 'model.safetensors'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
