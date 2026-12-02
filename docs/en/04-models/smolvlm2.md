# SmolVLM2

SmolVLM2 (HuggingFace) is a small vision-language model. A SigLIP vision tower reads each 512 x 512 view of an image,
a connector folds each 4 x 4 group of patches into one image token (pixel shuffle), 64 per view, and a Llama decoder generates text from the prompt with the image tokens in it.

The supported sizes are 256M and 500M. The implementation is experimental (`models/experimental/smolvlm2/`).
It takes image input only: the checkpoints also accept video, which is not implemented here.

**References**: [paper](https://arxiv.org/abs/2504.05299); model cards and checkpoints:
[256M](https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct),
[500M](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)

## Configuration

```cpp
namespace smolvlm2 = model::experimental::smolvlm2;

auto modelCfg = smolvlm2::ModelConfig::get("500M");

smolvlm2::Net net({
    .device        = device,
    .wDefaultDtype = Dtype::Fp16,
}, modelCfg, {
    .maxRuntimeContext = 2048,
});
```

### NeuralNetConfig

The defaults are weights in `wDefaultDtype` (FP16), norm coefficients in FP32 and activations in `oDefaultDtype` (FP16).
To run in FP32, as the demo does by default, set `wDefaultDtype`, `oDefaultDtype` and `RuntimeConfig::kvCacheDtype` to `Dtype::Fp32`.
For details, see [Using vAi > NeuralNet](../03-usage/neural-net.md).

### ModelConfig

`ModelConfig::get(variant)` returns the configuration of one size. `variant` is also the checkpoint folder.

| `variant` | Decoder blocks | `embedDim` | Q heads | K/V heads | `ffnHiddenDim` |
|---|---:|---:|---:|---:|---:|
| `256M` | 30 | 576 | 9 | 3 | 1536 |
| `500M` | 32 | 960 | 15 | 5 | 2560 |

The rest is the same for both sizes:

| Field | Value | Description |
|---|---|---|
| `visionTrf` | SigLIP base/16 at 512 | 12 blocks, width 768, 32 x 32 patches per view |
| `downsample` | 4 | Patches per side that one image token covers |
| `vocabSize` | 49280 | Vocabulary size |
| `maxTrainedContext` | 8192 | Trained context length |
| `imageTokenId` | 49190 | `<image>`, one per image token of the prompt |

`tokensPerView()` is the number of image tokens one view makes: `32 * 32 / (4 * 4) = 64`.

### RuntimeConfig

| Field | Default | Description |
|---|---|---|
| `kvCacheDtype` | `Fp16` | KV cache dtype |
| `maxRuntimeContext` | `uint32_t(-1)` | Tokens the KV cache holds, capped at the trained context |

## vAi graph

In vAi, a model is a DAG built by connecting nodes with `-`. For details, see [Using vAi > Node](../03-usage/node.md) and [NodeGroup](../03-usage/node-group.md).

*`Dv`: vision width (768), `D`: decoder width (`embedDim`), `T_text`: text tokens of one forward.*

### Model architecture

```cpp
input("inImage")  - patchEmbed - encoder - connector - "in0"/catTokens;   // [3, 512, 512] -> [1024, Dv] -> [1024, Dv] -> [64, D]
input("inTokenIds")                      - embedding - "in1"/catTokens;   // [T_text] -> [T_text, D]
catTokens - decoder - lmHead - topkSampling - output("nextTokenId");
```

`catTokens` ([`Concat`](../06-nodes.md#concat)) puts a view's image tokens ahead of the text. Its `allowPartialInputs` is on, so a forward without a view brings only `in1` and the vision nodes do not run.
`lmHead` has weights of its own, not tied to `embedding`.

`encoder` and `decoder` are the shared [`Transformer`](../../../vai/groups/transformer.h) group:

- **`encoder`**: `Transformer<Classic>`, with `LayerNorm` and a GELU (tanh approximation) `FeedForward`. It has no KV cache and no mask, and attends only among the patches of one view.
- **`decoder`**: `Transformer<Default>`, the Llama stack, with `RmsNorm`, grouped-query attention with RoPE (base 100,000), a SwiGLU `GatedFeedForward`, a KV cache and a causal mask.

### Prefill and decode

`prefill(views, promptTokenIds, &nextTokenId)` takes the views as `[3, 512, 512]` tensors and the whole prompt, which holds a run of 64 `imageTokenId` where each view goes.
The runs only mark the places: the image tokens the connector makes take their positions. The decoder is causal throughout, so the prompt goes in as pieces, one forward each:

1. The text ahead of the first view.
2. Each view, followed by the text up to the next view. The last view takes the rest of the prompt.

Only the last forward yields a token. The others close the decoder's gate, dropping the last block's FFN, the final norm, the LM head and the sampling.
Without views, the prompt is one forward.

`prefill()` reads the token ids on the host to find the runs, so with views `promptTokenIds` must have host data.
It throws `std::invalid_argument` when the prompt is empty or ends in an image, when the number of runs differs from the number of views, or when a run is not 64 tokens.
When the tokens already in the cache and the new ones exceed `maxRuntimeContext`, `prefill()` and `decode()` both throw `std::length_error` before running anything.

`decode(&nextTokenId)` feeds the previous token and replaces it with the next one. Call `resetCache()` before starting a new prompt.

### NodeGroup

#### PatchEmbedding

The shared [`PatchEmbedding`](../../../vai/groups/patch-embedding.h) group cuts a view into 16 x 16 patches, flattens each into a row and projects the rows with a single `Linear`.

```cpp
splitRows - splitCols - perPatches - mergePatches - project;   // [3, 512, 512] -> [1024, 768] -> [1024, Dv]
```

A view is always 512 x 512, so the loader adds the position embedding into `project`'s bias as a `[1024, Dv]` matrix, and no node adds the positions.

#### Connector

HF's `pixel_shuffle` and the projection after it, in [`net.h`](../../../models/experimental/smolvlm2/net.h). The split, the permute and the merge are the whole shuffle, and `project` has no bias.

```cpp
splitGrid - perToken - mergePatches - project;
// [1024, Dv] -> [8, 4, 8, 4, Dv] -> [8, 8, 4, 4, Dv] -> [64, 16 * Dv] -> [64, D]
```

### Model-specific nodes

None. SmolVLM2 uses only built-in nodes and has no shaders of its own.

### Nodes used

[`Linear`](../06-nodes.md#linear),
[`TokenEmbedding`](../06-nodes.md#tokenembedding),
[`Concat`](../06-nodes.md#concat),
[`Unflatten`](../06-nodes.md#unflatten),
[`Permute`](../06-nodes.md#permute),
[`Reshape`](../06-nodes.md#reshape),
[`Slice`](../06-nodes.md#slice),
[`Identity`](../06-nodes.md#identity),
[`RmsNorm`](../06-nodes.md#rmsnorm),
[`LayerNorm`](../06-nodes.md#layernorm),
[`Attention`](../06-nodes.md#attention),
[`CacheManager`](../06-nodes.md#cachemanager),
[`GatedMul`](../06-nodes.md#gatedmul),
[`Gate`](../06-nodes.md#gate),
[`TopKSampling`](../06-nodes.md#topksampling)

## Preprocessing

[`processing.h`](../../../models/experimental/smolvlm2/processing.h) is a port of HF's `SmolVLMImageProcessorPil` and of the prompt layout `SmolVLMProcessor` puts around an image.
`processImage(path, cfg)` turns an image file into views, each `[3, 512, 512]` in `[-1, 1]`. `ProcessorConfig::splitImage` chooses between two modes:

| `splitImage` | Views | Image tokens |
|---|---|---|
| `false` (single view) | The whole image | 64 |
| `true` (tiles) | 512 x 512 tiles in reading order, then the whole image | 64 per view |

Both modes first resize the image so that its longer side is `longestEdge` (2048), enlarging a smaller image.

- **Single view**: that image is resized to 512 x 512. The aspect ratio is not kept.
- **Tiles**: both sides are first rounded up to a multiple of 512 and the image is cut into tiles. The longer side is always 4 tiles and the shorter 1 to 4, so an image makes 5 to 17 views, the whole image at 512 x 512 included. This keeps finer detail and makes the prompt longer.

Every resize is Lanczos and starts from the uint8 result of the previous one, as in HF.
`splitImage` defaults to `true`, as `do_image_splitting` in the checkpoint's `preprocessor_config.json`. The demo turns it off unless `--split` is given.

`imagePrompt(views, tokensPerView)` returns the text that stands for the image in the prompt. `<image>` is repeated 64 times per view:

```
Single view:
<fake_token_around_image><global-img><image>...<image><fake_token_around_image>

Tiles (one line per row of tiles, then an empty line and the whole image):
<fake_token_around_image><row_1_col_1><image>...<image><fake_token_around_image><row_1_col_2><image>...<image>...
<fake_token_around_image><row_2_col_1><image>...<image>...

<fake_token_around_image><global-img><image>...<image><fake_token_around_image>
```

The demo places it in the chat template right after `User:`:

```cpp
"<|im_start|>User:" + smolvlm2::imagePrompt(image, modelCfg.tokensPerView()) + question + "<end_of_utterance>\nAssistant:"
```

## Checkpoints

Place checkpoints in size-specific folders (`ModelConfig::variant`) under `data/ckpts/smolvlm2/huggingface/`, with the tokenizer in `data/tokenizers/smolvlm2/`.
Both sizes share `tokenizer.json`. The demo input image is in `data/images/`.

```
data/
├── ckpts/smolvlm2/huggingface/
│   ├── 256M/
│   │   └── model.safetensors
│   └── 500M/
│       └── model.safetensors
├── tokenizers/smolvlm2/
│   └── tokenizer.json
└── images/
    └── dog.jpg                   Demo input
```

Download the files from each size's repository (`HuggingFaceTB/SmolVLM2-<size>-Video-Instruct`) and use them without conversion (FP32). The weights are licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).

```bash
mkdir -p data/ckpts/smolvlm2/huggingface/500M data/tokenizers/smolvlm2
curl -L -o data/tokenizers/smolvlm2/tokenizer.json https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/resolve/main/tokenizer.json
curl -L -o data/ckpts/smolvlm2/huggingface/500M/model.safetensors \
  https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/resolve/main/model.safetensors
```

Download `model.safetensors` and `tokenizer.json` directly from the HuggingFace repository's **Files and versions** tab or use the commands above. For the 256M, replace `500M` with `256M` in the commands.

### Loading weights

```cpp
#include "net.h"
#include "huggingface-weights.h"

loadWeights<"huggingface">(net);   // data/ckpts/smolvlm2/huggingface/<variant>/
```

## Running

### Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target demo-smolvlm2
./build/bin/demo-smolvlm2
# Windows (Visual Studio): build\bin\Release\demo-smolvlm2.exe
```

### demo-smolvlm2

Answers one question about one image and prints the prefill and decode times with the answer. Sampling is greedy (`k = 1`), so a run repeats.

```
demo-smolvlm2 [--size 256M|500M] [--fp16] [--split] [--verify <dir>] [image] [question]
```

| Argument | Default | Description |
|---|---|---|
| `--size` | `500M` | Model size |
| `--fp16` | off (FP32) | FP16 weights, activations and KV cache |
| `--split` | off (single view) | Cut the image into tiles, see [Preprocessing](#preprocessing) |
| `--verify <dir>` | off | Compare the output with the reference in `<dir>`, see [Verification](#verification) |
| `image` | `data/images/dog.jpg` | Input image |
| `question` | `"Describe this image."` | Question about the image |

```bash
./build/bin/demo-smolvlm2 --size 256M --split data/images/dog.jpg "What animal is this?"
```

## Verification

[`huggingface-reference.py`](../../../models/experimental/smolvlm2/huggingface-reference.py) runs the HuggingFace implementation (PyTorch, FP32, CPU, greedy) on the same `model.safetensors` and writes its outputs to a folder, with the input image and the question.
`--verify` compares vAi's output with them. Give both commands the same `--size`; the image, the question and the tiling come from the folder. The exit code is 1 when any check is out of tolerance.

```bash
pip install torch torchvision transformers "pillow<13" num2words safetensors
python models/experimental/smolvlm2/huggingface-reference.py --out smolvlm2-reference --size 500M
./build/bin/demo-smolvlm2 --size 500M --verify smolvlm2-reference
```

The checks and their tolerances are in [`verify.h`](../../../models/experimental/smolvlm2/verify.h). Logits are compared over the whole vocabulary at every generated step.

Measured on an Apple M3 Pro (Mesa KosmicKrisp 26.3.1), the largest error over four single-view inputs and one tiled input (17 views).

| Check | Tolerance FP32 / FP16 | 500M FP32 | 500M FP16 | 256M FP32 | 256M FP16 |
|---|---|---|---|---|---|
| Inputs | | 5 | 5 | 1 | 1 |
| Pixels, max difference | 1e-6 / 1e-6 | 5.9e-8 | 5.9e-8 | 5.9e-8 | 5.9e-8 |
| Prompt ids | equal | equal | equal | equal | equal |
| Image features, relative L2 | 1e-4 / 2e-2 | 3.7e-6 | 2.0e-3 | 2.6e-6 | 9.4e-4 |
| Logits, relative L2 | 1e-4 / 2e-2 | 6.2e-6 | 4.5e-3 | 7.5e-6 | 4.8e-3 |
| Generated ids | equal / reported only | all equal | all equal | all 201 equal | first 115 equal |
