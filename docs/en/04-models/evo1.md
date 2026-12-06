# Evo-1

Evo-1 (MINT-SJTU, CVPR 2026) is a small vision-language-action model. InternVL3-1B reads up to three camera views and the task:
InternViT-300M turns each 448 x 448 view into 256 image tokens, and Qwen2.5-0.5B, cut to its first 14 blocks, reads them inside a 1024-token prompt.
A flow-matching action head then cross-attends to every row of that context, plus one token for the robot's state, and turns uniform noise into a chunk of 50 actions in a fixed number of Euler steps.

The supported checkpoint is LIBERO (`MINT-SJTU/Evo1_LIBERO`, 776M parameters, 2 cameras, 7-dim actions). The implementation is experimental (`models/experimental/evo1/`).
It needs no model-specific nodes or shaders.

**References**: [paper](https://arxiv.org/abs/2511.04555), [code](https://github.com/MINT-SJTU/Evo-1) (branch `evo1-flash`),
[checkpoint](https://huggingface.co/MINT-SJTU/Evo1_LIBERO), [InternVL3-1B](https://huggingface.co/OpenGVLab/InternVL3-1B)

**License**: the Evo-1 code is MIT, InternVL3-1B (whose tokenizer the demo uses) Apache-2.0.
The weight repository `MINT-SJTU/Evo1_LIBERO` has **no license card**: its terms are unknown. Check them with the authors before redistributing the weights or anything converted from them.
The converted files stay under `data/`, which `.gitignore` keeps out of git.

## Configuration

```cpp
namespace evo1 = model::experimental::evo1;

auto modelCfg = evo1::ModelConfig::libero();
modelCfg.cameras = 2;   // views the robot gives (1 to 3); the rest are black and masked

evo1::Net net({
    .wDefaultDtype = Dtype::Fp16,
    .oDefaultDtype = Dtype::Fp16,
}, modelCfg, {
    .denoiseSteps = 50,
});
```

### NeuralNetConfig

Weights and activations follow `wDefaultDtype` and `oDefaultDtype` (FP16 or FP32). Whatever they are, the norm coefficients, InternViT's position bias,
the per-step table of the head and the action chunk carried across the Euler steps stay FP32.
The checkpoint is BF16; the loader converts it, so a GPU without BF16 runs it in FP16.

### ModelConfig

| Field | Value | Description |
|---|---|---|
| `variant` / `armKey` | `LIBERO` / `libero_robot` | Checkpoint folder / the robot's entry in `norm_stats.json` |
| `views` / `cameras` | 3 / 2 | Image places in the prompt / views the robot gives |
| `imageSize`, `patchSize` | 448, 14 | One tile per view: 32 x 32 patches, 256 image tokens after the pixel shuffle |
| `promptTokens` | 1024 | The prompt is padded to this length (`max_text_length`) |
| `horizon`, `actionDim` | 50, 24 | Actions per chunk, per-action width (padded; the robot uses 7) |
| `stateDim` | 24 | State width (padded; the robot gives 8) |
| `vision` | InternViT-300M | 24 blocks, width 1024, LayerNorm, GELU |
| `language` | Qwen2.5-0.5B, 14 blocks | Width 896, 14 Q / 2 KV heads, SwiGLU 4864, RoPE base 1e6 |
| `action` | 8 head blocks | Width 896, 8 heads, GELU 3584 |

### RuntimeConfig

| Field | Default | Description |
|---|---|---|
| `denoiseSteps` | `50` | Euler steps (`num_inference_timesteps`): the official server uses 50, LeRobot's port 32 |

## Inputs and outputs

| | Shape | Description |
|---|---|---|
| Views | 1 to 3 RGB images, any size | Each resized to 448 x 448 (bicubic, antialiased, aspect ratio not kept) and ImageNet-normalized. Missing views are black and masked |
| Task | text | Placed after the image placeholders; the whole prompt must fit 1024 tokens |
| State | 8 floats | Min/max-normalized to [-1, 1] with `norm_stats.json`, clamped, zero-padded to 24 |
| Noise | [50, 24] | Uniform in [-1, 1) (the demo seeds it; `--verify` takes the reference's) |
| **Output** | [50, 7] | The action chunk, unnormalized: xyz, rpy, gripper |

### Which "original" this follows

- **flash-attn semantics.** The official code pads the prompt to 1024 tokens and masks the padding and the image tokens of the missing view.
  With flash-attn, which the official README calls critical, those masked rows get an attention output of zero in every decoder block; the eager fallback lets them attend.
  The head then cross-attends to all 1024 rows, masked ones included, so the two paths give different actions (relative L2 0.49 on the test input).
  vAi follows flash-attn: masked rows skip attention. LeRobot's port, which drops the masked rows in the head instead, is a third function and is not what this matches.
- **Image preprocessing.** vAi does what Evo-1's embedder does (RGB, torchvision bicubic with antialias), the path the model was trained with.
  The official LIBERO server (`Evo1_server.py`) resizes with `cv2.resize` (bilinear) and calls `cvtColor(BGR2RGB)` on images the client already sent as RGB, so the model there sees BGR.
  On the same frame this moves the actions by up to 1.0 (relative L2 0.48). To reproduce the server's simulator numbers, feed the views the way the server does.

## vAi graph

In vAi, a model is a DAG built by connecting nodes with `-`. For details, see [Using vAi > Node](../03-usage/node.md) and [NodeGroup](../03-usage/node-group.md).

### Model architecture

`Net` runs two graphs: `prefill()` once per chunk, then `decode()` (`denoiseSteps` calls of `denoise()`).

```cpp
// prefill: views and prompt -> the head's keys and values, one pair per head block
input("inTokenIds") - embedding -       "in0"/imageCopy;   // [1024] -> [1024, 896]
input("inImages")   - visionEncoder -   "in1"/imageCopy;   // [3, 3, 448, 448] -> [768, 896]
imageCopy - decoder -                   "in0"/catContext;  // image tokens placed, 14 blocks + final norm
input("inState") - stateEncoder -       "in1"/catContext;  // [1, 24] -> [1, 896]
catContext - crossKv[j];                                   // [1025, 896] -> K, V of head block j

// denoise: one Euler step, x <- x + v(x, t) / steps
input("inActions") - actionHead - output("outActions");                  // [50, 24], FP32
input("inActions") - stepTable -     "cond"/actionHead;                  // the step's norm2 scale and shift
input("inActions") - positionTable - "positions"/actionHead;             // the action encoder's sinusoids
```

- **`imageCopy`** ([`IndexCopy`](../06-nodes.md#indexcopy)) writes the 768 image tokens into the `<IMG_CONTEXT>` rows of the token embeddings.
- **`decoder`** reads its rows in another order than the prompt's: the rows attention reads first, then the masked ones. `prefill()` computes the order on the host from the prompt; the head's cross-attention does not depend on row order, so nothing downstream needs it undone. RoPE uses the original prompt positions.
- **`stepTable`** ([`CyclicTableReader`](../06-nodes.md#cyclictablereader)) holds, per Euler step and head block, norm2's scale and its shift plus the time embedding row `int(i / steps * 999)`. The loader builds it, so the time embedding costs no node.
- **`actionHead`**'s last `Linear` takes the chunk as its residual with `scalarScale = 1 / steps`, so the Euler update is part of the velocity projection. Its rows for the 17 padded action dims are zero (the official action mask).

### NodeGroup

| Group | File | Contents |
|---|---|---|
| `VisionEncoder` | [`groups/vision-encoder.h`](../../../models/experimental/evo1/groups/vision-encoder.h) | `PatchEmbedding` (patches in 2 x 2 tile order) + class token, 24 `TransformerBlock<Classic>` (LayerScale folded into the weights), the pixel shuffle as one `Reshape`, mlp1 (LayerNorm + GELU MLP) |
| `DecoderBlock` / `Decoder` | [`groups/decoder.h`](../../../models/experimental/evo1/groups/decoder.h) | A Qwen2 block in which `Slice` splits the attended rows (RMSNorm, causal GQA attention, MRoPE with equal sections) from the masked rows, which skip attention; `Concat` joins them before the SwiGLU FFN |
| `ActionEncoder`, `HeadBlock`, `ActionHead` | [`groups/action-head.h`](../../../models/experimental/evo1/groups/action-head.h) | Three `Linear`s with the position table as residual; LayerNorm, cross-attention (gr00t17's `CrossAttention`, `KvProjection`), LayerNorm with per-step coefficients, GELU FFN; norm_out, seq_pool, MLP head |

### Nodes used

[`Linear`](../06-nodes.md#linear),
[`TokenEmbedding`](../06-nodes.md#tokenembedding),
[`IndexCopy`](../06-nodes.md#indexcopy),
[`Concat`](../06-nodes.md#concat),
[`Slice`](../06-nodes.md#slice),
[`Reshape`](../06-nodes.md#reshape),
[`Unflatten`](../06-nodes.md#unflatten),
[`Permute`](../06-nodes.md#permute),
[`Identity`](../06-nodes.md#identity),
[`LayerNorm`](../06-nodes.md#layernorm),
[`RmsNorm`](../06-nodes.md#rmsnorm),
[`Rope`](../06-nodes.md#rope),
[`Attention`](../06-nodes.md#attention),
[`GatedMul`](../06-nodes.md#gatedmul),
[`CyclicTableReader`](../06-nodes.md#cyclictablereader)

## Checkpoints

```
data/
├── ckpts/evo1/mint/LIBERO/
│   ├── model.safetensors         converted from mp_rank_00_model_states.pt (BF16, 1.45 GiB)
│   ├── config.json
│   └── norm_stats.json           the robot's state and action min/max
├── tokenizers/internvl3/
│   └── tokenizer.json            InternVL3-1B's
└── images/
    ├── cam_high.jpg              demo input
    └── cam_left_wrist.jpg
```

The official checkpoint is a DeepSpeed `mp_rank_00_model_states.pt`. [`prepare-assets.py`](../../../models/experimental/evo1/prepare-assets.py) downloads it and the tokenizer from Hugging Face,
then converts it with [`mint-weights-convertor.py`](../../../models/experimental/evo1/mint-weights-convertor.py), which opens the pickle with `torch.load(weights_only=True)` and saves the module's tensors, names and BF16 values unchanged.
Both write plain files (no symlinks), so the same commands work on Windows. Both repositories are pinned to the commits the port was verified with.

```bash
pip install torch safetensors huggingface_hub
python models/experimental/evo1/prepare-assets.py
```

| Option | Description |
|---|---|
| `--data DIR` | Another data folder (default: the repository's `data/`); point the demo at it with `--ckpt` and `--tokenizer` |
| `--revision`, `--tokenizer-revision` | Other commits of the two repositories (`main` for the latest) |
| `--skip-weights` | Fetch the tokenizer only |
| `--force` | Convert again over an existing `model.safetensors` |

The download goes through the Hugging Face cache (`HF_HOME`); `HF_HUB_OFFLINE=1` reuses it without the network.

### Loading weights

```cpp
#include "net.h"
#include "mint-weights.h"

loadWeights<"mint">(net);   // data/ckpts/evo1/mint/<variant>/
```

The loader folds InternViT's LayerScale into the projections, adds the position embedding into the patch projection's bias, splits `nn.MultiheadAttention`'s `in_proj` into Q, K and V, and builds the step table.

## Running

`VAI_DATA_DIR`, the folder the demo reads its default assets from, is the repository's `data/` as an absolute path, fixed when CMake configures.
The demo runs from any working directory; `--ckpt` and `--tokenizer` override it.

### Linux

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target demo-evo1 test-evo1-blocks
./build/bin/demo-evo1
```

The NVIDIA driver installs its own Vulkan ICD. glslc should come from the Vulkan SDK, as in CI: the shaderc 2023.8 that Ubuntu 24.04 packages fails to optimize `vai/shaders/linear-cm-amd.comp` ("Cooperative matrix type must be B Type"), which stops the build.

### Windows (PowerShell)

```powershell
python models\experimental\evo1\prepare-assets.py
cmake -S . -B build -G "Ninja Multi-Config"     # from a VS 2022 developer shell; or -G "Visual Studio 17 2022"
cmake --build build --config Release --target demo-evo1 test-evo1-blocks
.\build\bin\Release\demo-evo1.exe
```

Use a Release build; the demo reports the peak working set as its peak memory.

### macOS

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target demo-evo1 test-evo1-blocks
VK_ICD_FILENAMES=/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json ./build-release/bin/demo-evo1
```

Only Release builds were run on macOS. `VK_ICD_FILENAMES` selects Mesa's KosmicKrisp driver (Homebrew `mesa`); adjust the path to where it is installed.

### demo-evo1

Turns two camera views, a task and a made-up robot state into one action chunk and prints the prefill and denoise times, the peak memory and every 5th action.

```
demo-evo1 [--fp32] [--steps n] [--repeats n] [--task text] [--ckpt dir] [--tokenizer file]
          [--verify dir] [--perturb layerscale|timerow|noise|rope] [image image2]
```

| Argument | Default | Description |
|---|---|---|
| `--fp32` | off (FP16) | FP32 weights and activations |
| `--steps` | `50` | Euler steps |
| `--repeats` | `5` | Timed runs after a warm-up |
| `--task` | `"pick up the black bowl and place it on the plate"` | Task text |
| `--ckpt` | `data/ckpts/evo1/mint/LIBERO` | Folder of `model.safetensors` and `norm_stats.json` |
| `--tokenizer` | `data/tokenizers/internvl3/tokenizer.json` | InternVL3's tokenizer |
| `--verify <dir>` | off | Compare every stage with a reference, see [Verification](#verification) |
| `--perturb` | off | A deliberate fault, to see `--verify` catch it |
| `image image2` | `data/images/cam_high.jpg`, `cam_left_wrist.jpg` | Camera views (1 to 3) |

### NVIDIA RTX 2070 (Turing, 8 GB)

Not measured yet; these are estimates.

- Use FP16 (the default). Turing has no BF16, and none is needed: the loader converts the BF16 checkpoint, and the FP16 path is verified below.
- Memory: FP16 weights are 1.45 GiB; with activations and workspaces the model should need about 2 GB of VRAM. FP32 (`--fp32`, about 2.9 GiB of weights) should also fit.
- On Apple M3 Pro (KosmicKrisp) a chunk takes about 6.6 s (FP16, 32 steps), dominated by prefill (about 2.6 TFLOP, mostly InternViT, a third of whose work goes to the black third view).
  The demo's own timings are the numbers to collect on the RTX 2070.

## Verification

[`mint-reference.py`](../../../models/experimental/evo1/mint-reference.py) runs the official Evo-1 code (branch `evo1-flash`, transformers 4.39, InternVL3-1B remote code) in FP32 on the CPU, with flash-attn's masking reproduced and BF16 off,
and saves every stage to a folder with its inputs. `--verify` reads the images, task, state, noise and step count from there and compares stage by stage; the exit code is 1 on a mismatch.

```bash
git clone https://github.com/MINT-SJTU/Evo-1
pip install torch==2.5.1 torchvision==0.20.1 transformers==4.39.0 "accelerate<1" timm einops safetensors pillow
python models/experimental/evo1/mint-reference.py --evo1 Evo-1 --out evo1-reference
./build/bin/demo-evo1 --verify evo1-reference            # FP16
./build/bin/demo-evo1 --verify evo1-reference --fp32
```

Block tests compare one InternViT block, one Qwen2 block under flash-attn's varlen semantics and one head block, with seeded random weights, against the official PyTorch modules in float64:

```bash
python models/experimental/evo1/tests/blocks.py --evo1 Evo-1 --out evo1-blocks
./build/bin/test-evo1-blocks evo1-blocks
```

[`tests/golden.py`](../../../models/experimental/evo1/tests/golden.py) makes held-out references with 1 to 3 views and its own flash-attn emulation; [`tests/mutate.py`](../../../models/experimental/evo1/tests/mutate.py) applies 12 plausible porting bugs one at a time and checks that the tests catch each (all 12 do).

The tolerances and their reasons are in [`verify.h`](../../../models/experimental/evo1/verify.h). Measured on Apple M3 Pro (Mesa KosmicKrisp), 2 views, 50 steps:

| Check | Tolerance FP32 / FP16 | FP32 | FP16 |
|---|---|---|---|
| Prompt ids, attention layout, time rows | equal | equal | equal |
| Pixels, max difference | 3e-4 | 4.6e-5 | 4.6e-5 |
| InternViT output, relative L2 | 1e-3 / 1e-2 | 2.3e-6 | 2.0e-3 |
| Context (final norm), relative L2 | 2e-3 / 1e-2 | 7.8e-4 | 2.2e-3 |
| Worst Euler step, relative L2 | 1e-3 / 1e-2 | 4.7e-4 | 1.2e-3 |
| Robot actions, max difference | 5e-3 / 2e-2 | 6.5e-4 | 1.5e-3 |
| Same inputs twice | bit-identical | yes | yes |

Also passing: held-out references with 1 view, 3 views and 448 x 448 inputs, 32 and 50 steps, FP16 and FP32; the block tests on KosmicKrisp (FP32 4-6e-7, FP16 3.3-4.1e-4 relative L2)
and, as a second driver, on Mesa lavapipe (llvmpipe, Linux arm64): FP32 4.2-5.7e-7, FP16 3.3-4.1e-4.
