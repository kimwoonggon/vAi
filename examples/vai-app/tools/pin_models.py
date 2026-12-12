#!/usr/bin/env python3
"""Written by   (contributor)

Pins the app's model catalog to Hugging Face: for each repo, the current commit and,
for each file the app downloads, its size and SHA-256 (the LFS id for large files; small
files are fetched once and hashed). Prints Kotlin entries for ModelCatalog.kt and the
same as JSON; nothing is written into the repository.

  pin_models.py [--json]

Network: huggingface.co only, anonymous (every repo here is public; the gated originals
are listed in the catalog only as a notice).
"""

import hashlib
import json
import sys
import urllib.request

# (app id, repo, files the engine needs)
MODELS = [
    ("gemma3-1b", "unsloth/gemma-3-1b-it", ["model.safetensors", "tokenizer.json", "config.json"]),
    ("llama3-1b", "unsloth/Llama-3.2-1B-Instruct", ["model.safetensors", "tokenizer.json", "config.json"]),
    ("qwen3vl-2b", "Qwen/Qwen3-VL-2B-Instruct", ["model.safetensors", "tokenizer.json", "config.json"]),
    ("lfm2vl-450m", "LiquidAI/LFM2.5-VL-450M", ["model.safetensors", "tokenizer.json", "config.json"]),
    ("smolvlm2-500m", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct", ["model.safetensors", "tokenizer.json", "config.json"]),
    ("smolvlm2-256m", "HuggingFaceTB/SmolVLM2-256M-Video-Instruct", ["model.safetensors", "tokenizer.json", "config.json"]),
    # A fixed revision (4th item) instead of the repo's head.
    ("qwen3asr-0.6b", "Qwen/Qwen3-ASR-0.6B", ["model.safetensors", "config.json", "generation_config.json",
     "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.json"],
     "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"),
]

UA = {"User-Agent": "vai-app-pin/1.0"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def main():
    out = []
    for app_id, repo, files, *pinned in MODELS:
        api = f"https://huggingface.co/api/models/{repo}" + (f"/revision/{pinned[0]}" if pinned else "")
        meta = json.loads(get(api + "?blobs=true"))
        rev = meta["sha"]
        sib = {s["rfilename"]: s for s in meta["siblings"]}
        entries = []
        for name in files:
            s = sib[name]
            lfs = s.get("lfs")
            if lfs:
                sha, size = lfs["sha256"], lfs["size"]
            else:
                data = get(f"https://huggingface.co/{repo}/resolve/{rev}/{name}")
                sha, size = hashlib.sha256(data).hexdigest(), len(data)
            entries.append({"name": name, "size": size, "sha256": sha})
        out.append({"id": app_id, "repo": repo, "revision": rev, "files": entries})
    if "--json" in sys.argv:
        print(json.dumps(out, indent=2))
        return 0
    for m in out:
        print(f'// {m["id"]}: {m["repo"]} @ {m["revision"]}')
        for f in m["files"]:
            print(f'    ModelFile("{f["name"]}", {f["size"]}L, "{f["sha256"]}"),')
    return 0


if __name__ == "__main__":
    sys.exit(main())
