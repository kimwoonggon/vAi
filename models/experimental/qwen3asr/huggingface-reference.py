"""Writes the reference outputs `demo-qwen3asr --verify <dir>` compares with.

Runs Hugging Face transformers' Qwen3ASRForConditionalGeneration (PyTorch, FP32, CPU,
greedy) on one clip, from the same model.safetensors vAi loads, and saves to <out>:

  audio.wav              the clip as the model hears it: mono 16 kHz float32, so both
                         sides start from the same samples whatever their resamplers do
  language.txt           the forced language ("English", "Korean", ...), empty for auto
  reference.safetensors  all FP32, ids included (they are below 2^24, so exact)
    mel             [128, F]       Qwen3ASRFeatureExtractor's log-mel, its F valid frames
    encoder_states  [T, 896]       the audio tower's output (after ln_post)
    audio_features  [T, 1024]      the projector's output, one per <|audio_pad|>
    prompt_ids      [P]            the prompt, its audio placeholder expanded to T
    logits          [G, vocab]     per generated token, before sampling
    tokens          [G]            the generated ids, the end token included
    floor64         [3]            this golden's own FP32 noise: relative L2 of its encoder
                                   states, audio features and worst logits against the whole
                                   pipeline in float64 (log-mel included), teacher-forced

The checkpoint is the official one (Qwen/Qwen3-ASR-0.6B at REVISION, BF16), read from
data/ckpts/qwen3asr/qwen/0.6B/model.safetensors; its keys are renamed to transformers'
layout (thinker.audio_tower.proj1/2 are the projector's linear_1/2) and cast to FP32,
which is exact. The config is the checkpoint's config.json in transformers' terms; the
prompt is the checkpoint's own chat template with an empty system turn, as the official
qwen-asr package builds it, plus "language <NAME><asr_text>" when a language is forced.

  --tts VOICE      the clip is macOS `say -v VOICE` reading --text, made at 16 kHz
  --start/--end    a cut of the clip, in seconds, after resampling to 16 kHz
  --floor GOLDEN   the precision floor verify.h's limits are set from, instead of a
                   golden: the same model in --dtype float16 (or float64) on --device,
                   fed GOLDEN's clip, prompt and generated ids (teacher forcing), against
                   GOLDEN's FP32 stages, in the measures demo-qwen3asr --verify applies.
                   float64 makes the log-mel in float64 as well; float16 is fed the FP32
                   log-mel. Prints one JSON line.

Needs: pip install torch==2.15.0 transformers==5.26.0 safetensors soundfile librosa
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor

DATA_DIR = Path(__file__).resolve().parents[3] / "data"
CKPT = DATA_DIR / "ckpts" / "qwen3asr" / "qwen" / "0.6B" / "model.safetensors"

REPO = "Qwen/Qwen3-ASR-0.6B"
# 2026-10-16; model.safetensors sha256
# 79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea
REVISION = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
SAMPLE_RATE = 16000
EOS_IDS = [151643, 151645]   # <|endoftext|>, <|im_end|>
AUDIO_PAD = "<|audio_pad|>"


def snapshot_file(name: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(REPO, name, revision=REVISION))


def make_config() -> Qwen3ASRConfig:
    """config.json's thinker_config, in transformers' terms."""
    thinker = json.loads(snapshot_file("config.json").read_text())["thinker_config"]
    a, t = thinker["audio_config"], thinker["text_config"]
    audio = {
        k: a[k]
        for k in (
            "num_mel_bins",
            "encoder_layers",
            "encoder_attention_heads",
            "encoder_ffn_dim",
            "d_model",
            "output_dim",
            "n_window",
            "n_window_infer",
            "downsample_hidden_size",
            "activation_function",
            "scale_embedding",
        )
    }
    text = {
        k: t[k]
        for k in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "rms_norm_eps",
            "max_position_embeddings",
            "tie_word_embeddings",
            "attention_bias",
            "hidden_act",
        )
    }
    text["model_type"] = "qwen3"
    # MRoPE with the three positions equal, as every text and audio token has them, is
    # the 1D RoPE.
    text["rope_parameters"] = {"rope_type": "default", "rope_theta": float(t["rope_theta"])}
    config = Qwen3ASRConfig(
        audio_config=audio,
        text_config=text,
        audio_token_id=thinker["audio_token_id"],
        tie_word_embeddings=True,
    )
    config._attn_implementation = "eager"
    config.audio_config._attn_implementation = "eager"
    config.text_config._attn_implementation = "eager"
    return config


def rename(key: str) -> str:
    key = key.removeprefix("thinker.")
    if key.startswith("audio_tower.proj1."):
        return key.replace("audio_tower.proj1.", "model.multi_modal_projector.linear_1.")
    if key.startswith("audio_tower.proj2."):
        return key.replace("audio_tower.proj2.", "model.multi_modal_projector.linear_2.")
    if key.startswith("audio_tower."):
        return "model." + key
    if key.startswith("model."):
        return "model.language_model." + key.removeprefix("model.")
    return key   # lm_head.weight


def load_model(dtype, device):
    """The weights are the file vAi reads; FP32 / FP16 / FP64 is a cast."""
    model = Qwen3ASRForConditionalGeneration(make_config()).to(torch.float32).eval()
    state = {rename(k): v.to(torch.float32) for k, v in load_file(CKPT).items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    # The audio tower's sinusoid table is a buffer, not a weight.
    missing = [k for k in missing if not k.endswith("positional_embedding.positional_embedding")]
    if missing or unexpected:
        raise RuntimeError(f"weights do not fit: missing {missing}, unexpected {unexpected}")
    return model.to(dtype=dtype, device=device)


def load_clip(args) -> np.ndarray:
    if args.tts:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tts.wav"
            subprocess.run(
                ["say", "-v", args.tts, "--file-format=WAVE", "--data-format=LEF32@16000", "-o", str(path), args.text],
                check=True,
            )
            wav, sr = sf.read(path, dtype="float32", always_2d=True)
    else:
        wav, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE, res_type="soxr_hq")
    start = int(round(args.start * SAMPLE_RATE))
    end = int(round(args.end * SAMPLE_RATE)) if args.end else len(wav)
    return np.ascontiguousarray(wav[start:end], dtype=np.float32)


def features(wav: np.ndarray):
    """The processor's audio path: Qwen3ASRProcessor's audio kwargs."""
    extractor = Qwen3ASRFeatureExtractor()
    out = extractor(
        wav, sampling_rate=SAMPLE_RATE, padding=True, truncation=False, return_attention_mask=True, n_window=50
    )
    return out["input_features"], out["attention_mask"]


def num_audio_tokens(frames: int, n_window: int = 50) -> int:
    chunk = 2 * n_window
    rest = frames % chunk
    a = (rest - 1) // 2 + 1
    b = (a - 1) // 2 + 1
    return (b - 1) // 2 + 1 + (frames // chunk) * 13


def prompt_text(tokenizer, language: str, audio_tokens: int) -> str:
    template = json.loads(snapshot_file("chat_template.json").read_text())["chat_template"]
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    text = tokenizer.apply_chat_template(messages, chat_template=template, add_generation_prompt=True, tokenize=False)
    if language:
        text += f"language {language}<asr_text>"
    return text.replace(AUDIO_PAD, AUDIO_PAD * audio_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", nargs="?", help="a sound file (any rate; mixed down to mono)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--language", default="", help="force it, e.g. English; auto when left out")
    parser.add_argument("--tts", help="macOS voice to synthesize --text with, in place of a file")
    parser.add_argument("--text", default="")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--floor", type=Path, help="a golden to measure --dtype against")
    parser.add_argument("--dtype", choices=["float16", "float64"], default="float16")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.floor:
        return floor(args)
    if not args.out or not (args.audio or args.tts):
        parser.error("needs a clip (a file or --tts) and --out")

    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    wav = load_clip(args)
    sf.write(args.out / "audio.wav", wav, SAMPLE_RATE, subtype="FLOAT")
    wav, _ = sf.read(args.out / "audio.wav", dtype="float32")   # what vAi will read
    (args.out / "language.txt").write_text(args.language, encoding="utf-8")

    mel, mask = features(wav)
    frames = int(mask.sum())
    tokens_n = num_audio_tokens(frames)

    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    prompt = prompt_text(tokenizer, args.language, tokens_n)
    prompt_ids = torch.tensor([tokenizer.encode(prompt)])

    model = load_model(torch.float32, "cpu")
    with torch.no_grad():
        tower = model.model.audio_tower(input_features=mel, input_features_mask=mask).last_hidden_state
        audio = model.model.multi_modal_projector(tower)
        assert audio.shape[0] == tokens_n, (audio.shape, tokens_n)
        generated = model.generate(
            input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            input_features=mel,
            input_features_mask=mask,
            do_sample=False,
            max_new_tokens=args.max_new_tokens,
            eos_token_id=EOS_IDS,
            pad_token_id=EOS_IDS[0],
            return_dict_in_generate=True,
            output_logits=True,
        )

    tokens = generated.sequences[0, prompt_ids.shape[1] :]
    reference = {
        "mel": mel[0, :, :frames],
        "encoder_states": tower,
        "audio_features": audio,
        "prompt_ids": prompt_ids[0],
        "logits": torch.cat(generated.logits),
        "tokens": tokens,
    }
    # This golden's own FP32 noise: the whole pipeline in float64 against it (verify.h's FP32
    # limits allow 2x it where it is above the calibration clips').
    own = measure(reference, wav, torch.float64, "cpu")
    reference["floor64"] = torch.tensor([own["encoder_states"], own["audio_features"], own["logits_worst"]])
    print("floor64        ", json.dumps(own))
    save_file({k: v.to(torch.float32).contiguous() for k, v in reference.items()}, args.out / "reference.safetensors")
    print(f"audio           {len(wav) / SAMPLE_RATE:.2f} s, {frames} frames, {tokens_n} audio tokens")
    for name, value in reference.items():
        print(f"{name:15s} {list(value.shape)}")
    print(tokenizer.decode(tokens))


def measure(gold: dict, wav: np.ndarray, dtype, device: str) -> dict:
    """PyTorch's own error in dtype against the FP32 golden `gold`, teacher-forced on its ids."""
    mel, mask = features(wav)
    frames = int(mask.sum())
    exact_mel = mel64(wav)
    if dtype == torch.float64:
        # The whole pipeline in float64, the front-end included: vAi makes its own log-mel, so
        # the golden's FP32 noise is the mel's as well as the model's.
        mel = mel.double()
        mel[0, :, :frames] = exact_mel
    model = load_model(dtype, device)

    prompt = gold["prompt_ids"].long()
    tokens = gold["tokens"].long()
    ids = torch.cat([prompt, tokens[:-1]])[None].to(device)
    mel = mel.to(dtype=dtype, device=device)
    mask = mask.to(device)

    def rel_l2(a, b):
        a, b = a.cpu().double(), b.double()
        return float((a - b).norm() / b.norm())

    with torch.no_grad():
        tower = model.model.audio_tower(input_features=mel, input_features_mask=mask).last_hidden_state
        audio = model.model.multi_modal_projector(tower)
        logits = model(input_ids=ids, input_features=mel, input_features_mask=mask).logits[0]
    logits = logits[len(prompt) - 1 :]
    steps = [rel_l2(logits[i], gold["logits"][i]) for i in range(len(tokens))]
    return {
        "mel_fp64_max_abs": float((exact_mel - gold["mel"].double()).abs().max()),
        "encoder_states": rel_l2(tower, gold["encoder_states"]),
        "audio_features": rel_l2(audio, gold["audio_features"]),
        "logits_worst": max(steps),
        "steps": len(steps),
        "argmax_equal_from_start": int((logits.argmax(-1).cpu() == tokens).long().cumprod(0).sum()),
    }


def floor(args) -> None:
    """PyTorch's own error in --dtype against the FP32 golden GOLDEN, as one JSON line."""
    gold = load_file(args.floor / "reference.safetensors")
    wav, _ = sf.read(args.floor / "audio.wav", dtype="float32")
    result = measure(gold, wav, getattr(torch, args.dtype), args.device)
    print(json.dumps({"golden": str(args.floor), "dtype": args.dtype, "device": args.device, **result}))


def mel64(wav: np.ndarray) -> torch.Tensor:
    """Qwen3ASRFeatureExtractor's log-mel [128, F], its steps in float64."""
    extractor = Qwen3ASRFeatureExtractor()
    x = torch.from_numpy(np.pad(wav, (0, max(0, extractor.min_length - len(wav))))).double()
    stft = torch.stft(x, extractor.n_fft, extractor.hop_length, window=torch.hann_window(400, dtype=torch.float64),
                      return_complex=True)
    power = stft[..., :-1].abs() ** 2
    mel = torch.from_numpy(extractor.mel_filters).double().T @ power
    log = torch.clamp(mel, min=1e-10).log10()
    return (torch.maximum(log, log.max() - 8.0) + 4.0) / 4.0


if __name__ == "__main__":
    main()
