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

Needs: pip install torch torchvision transformers "pillow<13" num2words safetensors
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("image", nargs="?", default=str(DATA_DIR / "images" / "dog.jpg"))
    parser.add_argument("question", nargs="?", default="Describe this image.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", choices=["256M", "500M"], default="500M")
    parser.add_argument("--split", action="store_true", help="cut the image into tiles")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--repo", help="HuggingFace repo or local folder for the config files")
    args = parser.parse_args()

    if int(PIL.__version__.split(".")[0]) >= 13:
        raise SystemExit(f"Pillow {PIL.__version__} resizes in another order; install pillow<13")

    repo = args.repo or f"HuggingFaceTB/SmolVLM2-{args.size}-Video-Instruct"
    args.out.mkdir(parents=True, exist_ok=True)

    image = Image.open(args.image).convert("RGB")
    image.save(args.out / "image.png")
    (args.out / "question.txt").write_text(args.question, encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(repo)
    processor = SmolVLMProcessor(
        SmolVLMImageProcessorPil.from_pretrained(repo),
        tokenizer,
        SmolVLMVideoProcessor.from_pretrained(repo),
        image_seq_len=64,
    )
    content = [{"type": "image"}, {"type": "text", "text": args.question}]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        chat_template=load_chat_template(repo, tokenizer),
        add_generation_prompt=True,
    )
    inputs = processor(
        text=[prompt],
        images=[[image]],
        images_kwargs={"do_image_splitting": args.split},
        add_special_tokens=False,
        return_tensors="pt",
    )

    # The weights are the file vAi reads, not a second download.
    ckpt = DATA_DIR / "ckpts" / "smolvlm2" / "huggingface" / args.size / "model.safetensors"
    from safetensors.torch import load_file
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(repo)
    config._attn_implementation = "eager"
    model = SmolVLMForConditionalGeneration(config).to(torch.float32).eval()
    model.load_state_dict(load_file(ckpt), strict=True)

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


def load_chat_template(repo: str, tokenizer) -> str:
    """The checkpoint's own template; it sits in chat_template.json, beside the tokenizer."""
    if tokenizer.chat_template:
        return tokenizer.chat_template
    path = Path(repo) / "chat_template.json"
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo, "chat_template.json"))
    return json.loads(path.read_text(encoding="utf-8"))["chat_template"]


if __name__ == "__main__":
    main()
