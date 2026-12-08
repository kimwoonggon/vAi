"""SAM 3 tokenizer cases: Hugging Face tokenizers' ids for the CLIP tokenizer.json, for
test-sam3-tokenizer to compare vai::utils::Tokenizer against.

    python tokenizer-reference.py --out CASES [--model tiny-random/sam3] [--revision REV]
    python tokenizer-reference.py --out CASES --tokenizer-json PATH

Writes one case per line: the UTF-8 text as hex, a tab, the expected ids space-separated.
The ids are the full encode, the post-processor's BOS 49406 / EOS 49407 included, which is
what Sam3Processor feeds the model before padding to 32 with 49407 (no truncation). For
SAM 3 every case is also run through the processor's own tokenizer call
(padding="max_length", max_length=32) and must agree with the plain encode once the
padding is cut off by the attention mask.

--model takes facebook/sam3 (gated) or tiny-random/sam3: both ship the same 3642073-byte
tokenizer.json. --tokenizer-json takes any other tokenizer.json instead and only runs
tokenizers' encode (add_special_tokens=True), which makes the same cases usable to check
that other tokenizers still match.

Environment: tokenizers 0.23.3, transformers 5.26.0, huggingface_hub (see .ref-sam3 in the
worktree root).

    test-sam3-tokenizer tokenizer.json CASES
"""

import argparse
from pathlib import Path


def cases():
    """The strings to encode, in a fixed order, duplicates dropped."""
    prompts = [
        "person",
        "red cup",
        "yellow school bus",
        "dog",
        "cat",
        "a cat",
        "the dog",
        "car",
        "white car",
        "traffic light",
        "stop sign",
        "fire hydrant",
        "bicycle",
        "motorcycle",
        "airplane",
        "train",
        "boat",
        "bird",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
        "backpack",
        "umbrella",
        "handbag",
        "tie",
        "suitcase",
        "frisbee",
        "skis",
        "snowboard",
        "sports ball",
        "kite",
        "baseball bat",
        "baseball glove",
        "skateboard",
        "surfboard",
        "tennis racket",
        "bottle",
        "wine glass",
        "fork",
        "knife",
        "spoon",
        "bowl",
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
        "chair",
        "couch",
        "potted plant",
        "bed",
        "dining table",
        "toilet",
        "tv",
        "laptop",
        "mouse",
        "remote",
        "keyboard",
        "cell phone",
        "microwave",
        "oven",
        "toaster",
        "sink",
        "refrigerator",
        "book",
        "clock",
        "vase",
        "scissors",
        "teddy bear",
        "hair drier",
        "toothbrush",
        "striped red umbrella",
        "the leftmost person",
        "a man wearing a blue shirt",
        "small green frog on a leaf",
        "shadow of a tree",
        "license plate",
        "black-and-white cat",
        "t-shirt",
        "x-ray image",
        "red ball",
        "cup",
        "bus",
        "glass jar",
        "wooden chair",
        "white mug",
        "pedestrian",
        "construction worker in an orange vest",
        "window",
        "door handle",
        "tree",
        "sky",
    ]
    out = list(prompts)

    # Case: upper, title, mixed
    for p in prompts[:40]:
        out += [p.upper(), p.title()]
    out += ["Red Cup", "RED cup", "rEd CuP", "PERSON", "Yellow SCHOOL Bus", "iPhone", "McDonald's"]

    # Punctuation and apostrophes ('s 't 're 've 'm 'll 'd and their capitals)
    out += [
        "red cup.",
        "red, cup",
        "red cup!",
        "red cup?",
        "red-cup",
        "red_cup",
        "red/cup",
        "(red cup)",
        "[red cup]",
        "{red cup}",
        '"red cup"',
        "'red cup'",
        "red cup...",
        "red cup!!!",
        "red;cup:",
        "#1 red cup",
        "@person",
        "$5 bill",
        "50% off",
        "a & b",
        "a+b=c",
        "x*y",
        "~tilde~",
        "back\\slash",
        "pipe|bar",
        "<angle>",
        "a.b.c",
        "e.g.",
        "the dog's bone",
        "it's",
        "don't",
        "we're",
        "they've",
        "i'm",
        "you'll",
        "he'd",
        "IT'S",
        "DON'T",
        "WE'RE",
        "THEY'VE",
        "I'M",
        "YOU'LL",
        "HE'D",
        "dogs'",
        "'s",
        "'t",
        "''",
        "'''s",
        "rock 'n' roll",
        "o'clock",
        "can't won't shouldn't",
        "it’s",
        "“quoted”",
        "em—dash",
        "en–dash",
        "ellipsis…",
        "a's b't c're d've e'm f'll g'd",
        "'sa",
        "'lla",
        "'d'd'd",
    ]

    # Digits and numbers
    out += [
        "0",
        "1",
        "42",
        "2024",
        "3.14159",
        "1,000,000",
        "123456789012345678901234567890",
        "007 agent",
        "room 101",
        "4x4 truck",
        "a1b2c3",
        "v2.0",
        "1st place",
        "2nd",
        "9:30 am",
        "+82-10-1234-5678",
        "½ cup",
        "x²",
        "Ⅳ",
        "٣٤",
        "１２３",
        "3d",
        "100kg",
        "0.5",
        "-7",
        "1e10",
    ]

    # Whitespace: multiple, leading, trailing, tabs, newlines, Unicode spaces
    out += [
        "",
        " ",
        "  ",
        "\t",
        "\n",
        " \t\n ",
        "red  cup",
        "red   cup",
        " red cup",
        "red cup ",
        "   red cup   ",
        "red\tcup",
        "red\ncup",
        "red\r\ncup",
        "red cup",
        "red　cup",
        "red cup",
        "red​cup",
        "red\u0085cup",
        "red\u000bcup",
        "\n\nperson\n\n",
        "a \t b \n c",
        "red cup",
        "red cup",
    ]

    # Accented Latin, other scripts, emoji
    out += [
        "café",
        "café",
        "CAFÉ",
        "naïve",
        "élève",
        "Straße",
        "STRASSE",
        "ẞ",
        "İstanbul",
        "İ",
        "Ångström",
        "façade",
        "piñata",
        "Łódź",
        "řež",
        "smörgåsbord",
        "crème brûlée",
        "ǅ",
        "Ǆ",
        "ﬁsh",
        "ΑΒΓ",
        "ΟΔΟΣ",
        "γάτα",
        "КОШКА",
        "кошка",
        "Մարդ",
        "საქ",
        "猫",
        "狗",
        "红色的杯子",
        "赤いコップ",
        "ひらがな",
        "カタカナ",
        "ＲＥＤ",
        "고양이",
        "빨간 컵",
        "노란 스쿨버스",
        "한국어 텍스트입니다",
        "각",
        "مرحبا",
        "שלום",
        "नमस्ते",
        "สวัสดี",
        "\U0001f436",
        "\U0001f408 cat",
        "red \U0001f964",
        "\U0001f468‍\U0001f469‍\U0001f467",
        "\U0001f44d\U0001f3fd",
        "❤️",
        "\U0001f1f0\U0001f1f7",
        "☃",
        "© ® ™",
        "€10",
        "¥£",
        "→ ←",
        "∞",
        "\U0001d400\U0001d401",
        "\U00020000",
    ]

    # Long words and long sequences
    out += [
        "a" * 100,
        "supercalifragilisticexpialidocious",
        "pneumonoultramicroscopicsilicovolcanoconiosis",
        "antidisestablishmentarianism",
        "x" * 37,
        "ab" * 40,
        "猫" * 20,
        "고" * 15,
        "\U0001f436" * 10,
        "!" * 50,
        "9" * 60,
        "a red cup on a wooden table next to a yellow school bus parked near a person holding an "
        "umbrella in the rain while a dog runs across the street chasing a ball",
        " ".join(prompts[:30]),
        "the quick brown fox jumps over the lazy dog " * 4,
        ", ".join(["red cup"] * 20),
    ]

    # Special-token strings in the text
    out += [
        "<|endoftext|>",
        "red <|endoftext|> cup",
        "<|startoftext|>red cup",
        "<|startoftext|><|endoftext|>",
        "a<|endoftext|>b",
        "<|endoftext",
        "<|startoftext|",
    ]

    # Combinations: every prompt in a couple of framings
    for p in prompts[40:]:
        out += [f"a photo of a {p}", f"{p}s", f"The {p.upper()}'s edge."]

    seen, unique = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", required=True, type=Path, help="the cases file to write")
    parser.add_argument(
        "--model", default="tiny-random/sam3", help="Sam3 checkpoint holding tokenizer.json"
    )
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--tokenizer-json", type=Path, help="any tokenizer.json; skips the Sam3 processor check"
    )
    args = parser.parse_args()

    from tokenizers import Tokenizer

    processor_tokenizer = None
    if args.tokenizer_json:
        path = args.tokenizer_json
    else:
        from huggingface_hub import hf_hub_download
        from transformers import AutoTokenizer

        path = Path(hf_hub_download(args.model, "tokenizer.json", revision=args.revision))
        processor_tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)

    tokenizer = Tokenizer.from_file(str(path))
    texts = cases()
    lines = [
        f"# {path}",
        "# <UTF-8 text as hex> TAB <ids, the post-processor's special tokens included>",
    ]
    over32 = 0
    for text in texts:
        ids = tokenizer.encode(text, add_special_tokens=True).ids
        if processor_tokenizer is not None:
            # The call Sam3Processor makes (processing_sam3.py), padding cut back off.
            enc = processor_tokenizer(text, padding="max_length", max_length=32)
            unpadded = enc["input_ids"][: sum(enc["attention_mask"])]
            if unpadded != ids:
                raise SystemExit(
                    f"processor and tokenizers disagree on {text!r}: {unpadded} vs {ids}"
                )
        over32 += len(ids) > 32
        lines.append(text.encode("utf-8").hex() + "\t" + " ".join(map(str, ids)))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(texts)} cases ({over32} over 32 tokens) from {path} -> {args.out}")


if __name__ == "__main__":
    main()
