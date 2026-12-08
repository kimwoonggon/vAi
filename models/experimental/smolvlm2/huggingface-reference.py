"""Writes the reference outputs `demo-smolvlm2 --verify <dir>` compares with.

Runs HuggingFace's SmolVLM2 (PyTorch, FP32, CPU, greedy) on one image and one
question, from the same model.safetensors vAi loads, and saves to <out>:

  image.png              the decoded input image, so both sides start from the same
                         pixels whatever their JPEG decoders do
  question.txt           the question
  reference.safetensors  all FP32, ids included (they are below 2^24, so exact)
    pixels          [V, 3, 512, 512]  the processor's output, one per view
    prompt_ids      [T]               the prompt with its image tokens expanded
    image_features  [V * 64, D]       the connector's output
    logits          [G, vocab]        per generated token, before sampling
    tokens          [G]               the generated ids, <end_of_utterance> included

The config, tokenizer and processor files come from the Hub at a pinned revision
(REVISIONS), the one whose model.safetensors is data/ckpts/smolvlm2/huggingface/<size>/.

  --floor GOLDEN  the precision floor verify.h's limits are set from, instead of a
                  golden: the same model in --dtype float16 (or float64) on --device,
                  fed GOLDEN's pixels, prompt and generated ids (teacher forcing),
                  against GOLDEN's FP32 image features and logits, in the measures
                  demo-smolvlm2 --verify applies. Prints one JSON line.

Needs: pip install torch torchvision transformers "pillow<13" num2words safetensors
(conformance.py's reference: torch 2.15.0, transformers 5.26.0, pillow 12.3.0).
Pillow 13 resizes a tall image vertically first, which moves some pixels by a few
steps of 255; vAi follows the order of the versions before it.
"""

import argparse
import json
from pathlib import Path

import PIL
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import AutoTokenizer, SmolVLMForConditionalGeneration
from transformers.models.smolvlm.image_processing_pil_smolvlm import SmolVLMImageProcessorPil
from transformers.models.smolvlm.processing_smolvlm import SmolVLMProcessor
from transformers.models.smolvlm.video_processing_smolvlm import SmolVLMVideoProcessor

DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# HuggingFaceTB/SmolVLM2-<size>-Video-Instruct, 2026-11-13; model.safetensors sha256
# 256M dcc8f4c00d30d70bb3028a1bfc373e1b1972e25919f8788183cae4ae72431ce2
# 500M b9bfd456c9472c0acd5719d6e514c4b859891af205ee1a736552fd3497b8b0c3
REVISIONS = {
    "256M": "9cda5c165b28c68a52e9bb542d2b89f0f6963709",
    "500M": "4cde9d208e19519c36917aa170fffc7e381aa0ad",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?", default=str(DATA_DIR / "images" / "dog.jpg"))
    parser.add_argument("question", nargs="?", default="Describe this image.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", choices=["256M", "500M"], default="500M")
    parser.add_argument("--split", action="store_true", help="cut the image into tiles")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repo", help="HuggingFace repo or local folder for the config files")
    parser.add_argument("--revision", help="of --repo; the pinned one of the size if left out")
    parser.add_argument("--floor", type=Path, help="a golden to measure --dtype against")
    parser.add_argument("--dtype", choices=["float16", "float64"], default="float16")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.revision is None and not args.repo:
        args.revision = REVISIONS[args.size]
    if args.floor:
        return floor(args)

    if int(PIL.__version__.split(".")[0]) >= 13:
        raise SystemExit(f"Pillow {PIL.__version__} resizes in another order; install pillow<13")

    repo = args.repo or f"HuggingFaceTB/SmolVLM2-{args.size}-Video-Instruct"
    rev = {"revision": args.revision}
    args.out.mkdir(parents=True, exist_ok=True)

    image = Image.open(args.image).convert("RGB")
    image.save(args.out / "image.png")
    (args.out / "question.txt").write_text(args.question, encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(repo, **rev)
    processor = SmolVLMProcessor(
        SmolVLMImageProcessorPil.from_pretrained(repo, **rev),
        tokenizer,
        SmolVLMVideoProcessor.from_pretrained(repo, **rev),
        image_seq_len=64,
    )
    content = [{"type": "image"}, {"type": "text", "text": args.question}]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        chat_template=load_chat_template(repo, tokenizer, args.revision),
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[prompt],
        images=[[image]],
        images_kwargs={"do_image_splitting": args.split},
        add_special_tokens=False,
        return_tensors="pt",
    )

    model = load_model(repo, args.size, args.revision, torch.float32, "cpu")

    with torch.no_grad():
        features = model.model.get_image_features(
            inputs["pixel_values"], inputs["pixel_attention_mask"]
        ).pooler_output
        generated = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tokenizer.convert_tokens_to_ids("<end_of_utterance>"),
            return_dict_in_generate=True,
            output_logits=True,
        )

    prompt_ids = inputs["input_ids"][0]
    tokens = generated.sequences[0, len(prompt_ids) :]
    reference = {
        "pixels": inputs["pixel_values"][0],
        "prompt_ids": prompt_ids,
        "image_features": torch.cat(list(features)),
        "logits": torch.cat(generated.logits),
        "tokens": tokens,
    }
    save_file(
        {k: v.to(torch.float32).contiguous() for k, v in reference.items()},
        args.out / "reference.safetensors",
    )
    for name, value in reference.items():
        print(f"{name:15s} {list(value.shape)}")
    print(tokenizer.decode(tokens))


def load_model(repo: str, size: str, revision, dtype, device):
    """The weights are the file vAi reads, not a second download; FP16 / FP64 is a cast."""
    from safetensors.torch import load_file
    from transformers import AutoConfig

    ckpt = DATA_DIR / "ckpts" / "smolvlm2" / "huggingface" / size / "model.safetensors"
    config = AutoConfig.from_pretrained(repo, revision=revision)
    config._attn_implementation = "eager"
    model = SmolVLMForConditionalGeneration(config).to(torch.float32).eval()
    model.load_state_dict(load_file(ckpt), strict=True)
    return model.to(dtype=dtype, device=device)


def floor(args) -> None:
    """PyTorch's own error in --dtype against the FP32 golden GOLDEN, teacher-forced."""
    from safetensors.torch import load_file

    repo = args.repo or f"HuggingFaceTB/SmolVLM2-{args.size}-Video-Instruct"
    dtype = getattr(torch, args.dtype)
    gold = load_file(args.floor / "reference.safetensors")
    model = load_model(repo, args.size, args.revision, dtype, args.device)

    pixels = gold["pixels"][None].to(dtype=dtype, device=args.device)
    mask = torch.ones(pixels.shape[:2] + pixels.shape[3:], dtype=torch.bool, device=args.device)
    prompt = gold["prompt_ids"].long()
    tokens = gold["tokens"].long()
    ids = torch.cat([prompt, tokens[:-1]])[None].to(args.device)

    def rel_l2(a, b):
        a, b = a.cpu().double(), b.double()
        return float((a - b).norm() / b.norm())

    with torch.no_grad():
        features = model.model.get_image_features(pixels, mask).pooler_output
        logits = model(input_ids=ids, pixel_values=pixels, pixel_attention_mask=mask).logits[0]
    logits = logits[len(prompt) - 1 :]
    steps = [rel_l2(logits[i], gold["logits"][i]) for i in range(len(tokens))]
    same = int((logits.argmax(-1).cpu() == tokens).long().cumprod(0).sum())
    print(
        json.dumps(
            {
                "golden": str(args.floor),
                "size": args.size,
                "dtype": args.dtype,
                "device": args.device,
                "image_features": rel_l2(torch.cat(list(features)), gold["image_features"]),
                "logits_worst": max(steps),
                "steps": len(steps),
                "argmax_equal_from_start": same,
            }
        )
    )


def load_chat_template(repo: str, tokenizer, revision=None) -> str:
    """The checkpoint's own template; it sits in chat_template.json, beside the tokenizer."""
    if tokenizer.chat_template:
        return tokenizer.chat_template
    path = Path(repo) / "chat_template.json"
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo, "chat_template.json", revision=revision))
    return json.loads(path.read_text(encoding="utf-8"))["chat_template"]


if __name__ == "__main__":
    main()
