# Qwen3-ASR

Qwen3-ASR (Qwen) is a speech recognizer built as an audio LLM. A Whisper-style audio encoder turns a log-mel spectrogram into audio tokens,
which stand in for the `<|audio_pad|>` placeholders of a chat prompt, and a Qwen3 decoder writes the transcript, naming the language first.

The supported size is 0.6B. The implementation is experimental (`models/experimental/qwen3asr/`).
Transcription only: the forced-aligner head (timestamps) and the official package's chunked streaming state are not implemented.

**References**: [model card and checkpoint](https://huggingface.co/Qwen/Qwen3-ASR-0.6B) (Apache-2.0),
[official code](https://github.com/QwenLM/Qwen3-ASR)

## Assets

```
data/ckpts/qwen3asr/qwen/0.6B/model.safetensors   the official BF16 file, unchanged
data/tokenizers/qwen3asr/tokenizer.json            the repo's tokenizer files as one tokenizer.json
data/audio/jfk.wav                                 the demo's default clip
```

All from `Qwen/Qwen3-ASR-0.6B` at revision `5eb144179a02acc5e5ba31e748d22b0cf3e303b0`. BF16 widens to FP32 exactly; FP16 is a cast at load time.
The checkpoint ships `vocab.json` and `merges.txt`, not a `tokenizer.json`; save one with transformers:

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-ASR-0.6B", revision="5eb144179a02acc5e5ba31e748d22b0cf3e303b0")
tok.backend_tokenizer.save("data/tokenizers/qwen3asr/tokenizer.json")
```

## Input and output

16 kHz mono samples. The front-end ([`processing.h`](../../../models/experimental/qwen3asr/processing.h)) is Hugging Face's
`Qwen3ASRFeatureExtractor`: a clip shorter than 0.5 s is zero-padded to 0.5 s, then a 128-bin log-mel with Whisper's filters and STFT,
`n / 160` frames, floored 8 decades below the clip's own peak (no 30 s window).

The prompt is the checkpoint's chat template with an empty system turn, as the official `qwen-asr` package builds it:

```
<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|> x T<|audio_end|><|im_end|>\n<|im_start|>assistant\n
```

The model answers `language English<asr_text>The transcript.<|im_end|>`. A forced language goes into the prompt as
`language Korean<asr_text>` after `assistant\n`, and the answer is then the transcript alone. Generation ends at `<|im_end|>` or `<|endoftext|>`.

## Configuration

```cpp
namespace qwen3asr = model::experimental::qwen3asr;

qwen3asr::Net net({
    .device        = device,
    .wDefaultDtype = Dtype::Fp16,
    .oDefaultDtype = Dtype::Fp16,
}, qwen3asr::ModelConfig{}, {
    .kvCacheDtype      = Dtype::Fp16,
    .maxRuntimeContext = 4096,
});
loadWeights<"qwen">(net);
```

| Part | Shape |
|---|---|
| conv stack | three 3x3 stride-2 convs, 480 channels, exact GELU: one 1 s chunk `[1, 128, 100]` -> `[480, 16, 13]`, then `conv_out` to 896 and the chunk's sinusoids |
| encoder | 18 pre-LayerNorm blocks, width 896, 14 heads, GELU MLP 3584, no RoPE; `ln_post` |
| projector | 896 -> 896, GELU, -> 1024 |
| decoder | Qwen3: 28 blocks, width 1024, 16 Q / 8 KV heads of 128, QK-norm, SwiGLU 3072, RoPE base 1e6, head tied to the embedding |

A full chunk gives 13 audio tokens (10 ms frames, 8x down); attention runs within 8 s windows (`n_window_infer`), so the encoder
runs once per window and the whole prompt (text, every window's audio tokens, text) is one prefill forward. The checkpoint's MRoPE has its three
positions equal for text and audio tokens, which is the plain 1D RoPE the decoder uses.

## Use from an app

[`asr.h`](../../../models/experimental/qwen3asr/asr.h):

```cpp
qwen3asr::Transcriber asr(net, tokenizer);
asr.transcribe(samples, count, { .language = "" }, [](const qwen3asr::Token& t) {
    show(t.text);   // the transcript so far, whole UTF-8 characters; t.delta is what this token added
    return true;    // false stops the pass
});

qwen3asr::StreamingSession live(asr, { .asr = { .language = "" }, .stepSec = 0.5 });
live.pushAudio(chunk, n);                   // as the microphone delivers
qwen3asr::Partial p = live.poll(onToken);   // an update once 0.5 s of new audio is in
show(p.stableText, p.tentativeText);        // stable text normal weight, tentative lighter
qwen3asr::Result r = live.finish(onToken);  // at the segment's end: transcribe()'s result
```

`Result::timings` holds the log-mel, encoder, prefill, first token, decode and RTF figures.

### Streaming

A `StreamingSession` update redoes only what the new audio changed:

- **Encoder.** Its attention never crosses an 8 s window, so a window followed by another is final. Only windows whose
  input changed run again, which is normally just the last one. The input is compared exactly: a louder sound later raises the log-mel's
  floor (max - 8), and the windows it changes run again.
- **Decoder.** The KV cache keeps the prompt's head and the finished windows' audio tokens. The last window's tokens, the prompt's tail and
  the text so far go in as one prefill. The text attends to the new audio, so it goes in again. That prefill also picks the greedy token
  after each tentative token, as speculative decoding checks a draft. The text is kept up to the first token the model would no longer
  generate, and decoding continues from there, at most 32 tokens per update.
- **Stable text.** This follows the official streaming (`streaming_transcribe`, `unfixed_chunk_num` 2, `unfixed_token_num` 5). From the
  second update on, the ids this update and the last agree on, minus the last 5, become stable. Partial updates leave stable ids unchanged,
  so stable text only grows.
- **`finish()`.** It re-checks every id against the whole segment, stable ids included, and decodes on from the first one that differs.
  Its result is therefore offline `transcribe()`'s. On 4 of the 9 conformance clips, this final step changed a near-tie inside stable text:
  "Mhm." became "Hmm.", "안녕하세요" became "안녕하세요.", "," became ";", and one "이" was dropped. `Partial::revisions` counts these
  changes. The official streaming keeps its prefix to the end instead. With `recheckStable = false`, this session does the same; its final
  text then differs from the offline one on 3 of the 4 long clips tried.

`Utterance` keeps the older approach of re-transcribing the whole segment every time.

## Demo

```bash
demo-qwen3asr [--fp16] [--language NAME] [audio.wav]       # streams the text, then the timings
demo-qwen3asr --fp16 --bench [audio.wav]                    # the clip cut to 1, 5 and 12 s
demo-qwen3asr --fp16 --live 1000 [audio.wav]                # re-transcribed every 1 s of audio
demo-qwen3asr --fp16 --stream 500 [audio.wav]               # real time, simulated: StreamingSession vs re-transcription
demo-qwen3asr --verify DIR [--fp16]                         # stage-wise comparison with a reference
```

## Conformance

[`conformance.py`](../../../models/experimental/qwen3asr/conformance.py) runs Hugging Face transformers' `Qwen3ASRForConditionalGeneration`
(FP32, CPU, greedy) on the official weights as the golden of record ([`huggingface-reference.py`](../../../models/experimental/qwen3asr/huggingface-reference.py)),
then `demo-qwen3asr --verify` in FP16 and FP32 on English and Korean clips, short and long (two attention windows), forced and named languages,
and three held-out clips. The log-mel, prompt ids, encoder states, audio tokens and logits of every step are compared within
[`verify.h`](../../../models/experimental/qwen3asr/verify.h)'s limits (2x PyTorch's own error on calibration clips no case uses), and the
generated ids must be equal in both precisions. Must-fail mutations (RoPE base, the encoder's positions, the 8 s windows) and a corrupted
golden have to fail. Streamed cases (`--verify DIR --stream 500`) run the clip through a `StreamingSession` and require `finish()` to
match the golden and vAi's own offline pass: audio features bit-identical, ids equal.

The official `qwen-asr` package's transformers backend attends over the whole clip unless flash-attention is in use, so past 8 s its output
differs from the windowed attention of Hugging Face's port, which this one follows. Up to 8 s the two agree.

The clips are Qwen's own English sample (`asr_en.wav`, linked from the official examples) and a Korean synthetic-speech sample, under
`data/audio/qwen3asr/`, plus `data/audio/jfk.wav` and clips macOS `say` speaks; none are in git.
