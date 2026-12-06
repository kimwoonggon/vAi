# VLA-Adapter

VLA-Adapter (OpenHelix, AAAI 2026) is a small vision-language-action (VLA) model. Two vision towers, DINOv2 ViT-L/14 with registers and SigLIP So400m/14, read each camera view; a fused-GELU MLP projects their concatenated features into Qwen2.5-0.5B, which reads the image tokens, the task and 64 learned action queries. A 24-block "Pro" action head then attends to every one of the LLM's layers (bridge attention) and regresses a chunk of 8 actions of 7 dimensions in one forward, with no denoising loop.

The supported checkpoint is LIBERO-Spatial-Pro (1.4B parameters in all). The implementation is experimental (`models/experimental/vla_adapter/`).

**References**: [Paper](https://arxiv.org/abs/2509.09372), [Project page](https://vla-adapter.github.io/), [Repository](https://github.com/OpenHelix-Team/VLA-Adapter), [Checkpoint (HuggingFace)](https://huggingface.co/VLA-Adapter/LIBERO-Spatial-Pro)

**License**: the code and the checkpoint are MIT; the backbones they build on (DINOv2, SigLIP, Qwen2.5-0.5B) are Apache-2.0.

## Inputs and outputs

One policy step takes:

| Input | Shape | Description |
|---|---|---|
| Third-person view | 224 x 224 RGB | LIBERO's `agentview` camera |
| Wrist view | 224 x 224 RGB | LIBERO's wrist camera |
| Task | text | e.g. `"pick up the black bowl between the plate and the ramekin and place it on the plate"` |
| State | 8 floats | End-effector position (3), axis-angle (3), gripper joints (2), in robot units |

and returns an action chunk `[8, 7]`: the end-effector's delta position (3) and delta rotation (3), and the gripper. The demo prints it in robot units and, as the LIBERO environment receives it, with the gripper as -1 (open) / +1 (close).

## Configuration

```cpp
namespace va = model::experimental::vla_adapter;

constexpr auto modelCfg = va::ModelConfig::liberoSpatial();

va::Net net({
    .wDefaultDtype = Dtype::Fp16,
    .oDefaultDtype = Dtype::Fp16,
}, modelCfg);
```

### NeuralNetConfig

Weights and activations follow `wDefaultDtype` and `oDefaultDtype`; FP16 and FP32 are both verified. Norm coefficients, the position biases and the action head's RoPE tables stay FP32, and the action chunk leaves the head in FP32 under FP16.
For details, see [NeuralNet](../03-usage/neural-net.md).

### ModelConfig

`ModelConfig::liberoSpatial()` is the one factory: `variant` `"LIBERO-Spatial-Pro"` (the checkpoint folder) and `suiteKey` `"libero_spatial_no_noops"` (the entry of `dataset_statistics.json`).

| Field | Value | Description |
|---|---|---|
| `views` | 2 | Third-person and wrist view |
| `imageSize` / `patchSize` | 224 / 14 | 256 patches per view and tower, 512 in all (`NUM_PATCHES`) |
| `vocabSize` | 151,936 | Qwen2.5's embedding rows; the 64 action queries are appended after them |
| `actionQueries` | 64 | Learned query tokens the head reads |
| `taskRows` | 512 | Rows `[0, 512)` of each hidden state the head reads as the task |
| `chunk` / `actionDim` | 8 / 7 | Actions per chunk, dimensions per action |
| `proprioDim` | 8 | Robot state dimensions |

| Member | `nBlocks` (run) | `embedDim` | `headDim` | Q / KV heads | `ffnHiddenDim` | Activation |
|---|---|---|---|---|---|---|
| `dino` (DINOv2 ViT-L/14 reg4) | 23 of 24 | 1024 | 64 | 16 / 16 | 4096 | exact GELU |
| `siglip` (SigLIP So400m/14) | 26 of 27 | 1152 | 72 | 16 / 16 | 4304 | exact GELU |
| `language` (Qwen2.5-0.5B) | 24 | 896 | 64 | 14 / 2 | 4864 | SwiGLU |

Prismatic reads each tower at its second to last block, so only the blocks up to that one are built and loaded.

## vAi graph

In vAi, a model is a DAG built by connecting nodes with `-`. For details, see [Node](../03-usage/node.md) and [NodeGroup](../03-usage/node-group.md).

*`V`: views (2), `P`: prompt tokens, `N = P + 577`: sequence rows, `D`: LLM width (896).*

### Model architecture

```cpp
input("inDino") -   "in0"/dino;
input("inPrefix") - "prefixIds"/dino;
input("inSiglip") - siglip;
dino -   "in0"/catFeatures;
siglip - "in1"/catFeatures;
catFeatures - flatPatches - proj1 - proj2 - proj3 - "in1"/patchCopy;   // [V, 256, 2176] -> [512, D]
input("inTokenIds") - embedding -                    "in0"/patchCopy;   // [N] -> [N, D]
patchCopy - decoder;
input("inProprio") - proprioProjector;                                    // [1, 8] -> [1, D]
input("inChunk") - head - output("outActions");                           // [8, 7 D] zeros -> [8, 7]

// head block i reads hidden_states[i + 1]
decoder.blocks[i] - taskRows[i] -                  ("task" + n)/head;     // rows [0, 512)
decoder.blocks[i] - actionRows[i] - "in0"/catAdapter[i];                  // rows [512 + P - 1, + 64)
proprioProjector -                  "in1"/catAdapter[i] - ("adapter" + n)/head;
```

- **Vision**: the host splits each view's 6 normalized channels: the first 3 (DINOv2's normalization) go to `dino`, the last 3 (SigLIP's) to `siglip`. Both towers are a `VisionTower` group: a `PatchEmbedding`, DINOv2's 5 prefix rows (class token and 4 registers, a `TokenEmbedding`), the `Transformer<Classic>` blocks up to the one read, and a `Slice` that drops the prefix rows. DINOv2's LayerScale is folded into `attn.proj` and `mlp.fc2` by the loader; the conv bias and the position table are one `[256, D]` bias of the patch projection.
- **Sequence**: the rows are `[prompt token 0, 512 patches, prompt tokens 1 .. P-1, 64 action queries, stop]`, the layout Prismatic builds. `embedding` holds Qwen's table with the 64 action queries appended as rows `vocabSize + q`, so the queries are ordinary token ids. `patchCopy` ([`IndexCopy`](../06-nodes.md#indexcopy)) writes the projected patches into rows 1 .. 512.
- **LLM**: `decoder` is the shared `Transformer<Default>` (Qwen2.5: RMSNorm, GQA with RoPE base 1e6, SwiGLU) with a causal mask. It runs once over all `N` rows; there is no generation.
- **Action head**: `ActionHead` is `LayerNorm -> fc1 -> ReLU -> 24 HeadBlocks -> LayerNorm -> fc2`, starting from an all-zero `[8, 7 D]` input. Block `i` reads the LLM's `hidden_states[i + 1]` (the last one after the final RMSNorm): its first 512 rows as the task, and 64 rows plus the proprio token as the adapter.

### HeadBlock (MLPResNetBlock_Pro)

```cpp
input -   projQ -        splitQ - perQ - "Q"/attn;
input -   projKSelf -    "in0"/catK;
adapter - projKAdapter - "in1"/catK;
task -    projKTask -    "in2"/catK;
input -   projVSelf -    "in0"/catV;
adapter - projVAdapter - "in1"/catV;
task -    projVTask -    "in2"/catV;
catK - splitK - perK - "K"/attn;
catV - splitV - perV - "V"/attn;
attn - mergeOut - projOut - norm - ffn;   // out = relu(W2 LN(o_proj(attn) + x) + b2)
input - "residual"/projOut;
```

The official block computes one softmax across three groups of scores, `[q k_self | q k_adapter | tanh(g) q k_task] / sqrt(Dh)`. `tanh(g)` multiplies `k_task`, and RoPE is linear, so the loader folds it into `k_task`'s weight and bias. One [`Attention`](../06-nodes.md#attention) over the 8 + 65 + 512 concatenated keys, unmasked and with no RoPE of its own, is then exactly the three-part softmax.

#### The non-standard RoPE as Linear + Mul

The head's `apply_rope` is not the usual rotation. Its tables are cos / sin of `cat(freqs, freqs)` (the half-split layout: channel `d` of a head turns by frequency `d mod Dh/2`), but its `rotate_half` swaps neighbours, interleaved:

```
swap(y)[2j] = -y[2j + 1],   swap(y)[2j + 1] = y[2j]
out = cos[l] * y + sin[l] * swap(y)
```

So a pair `(2j, 2j + 1)` mixes under two different angles, and no permutation of the channels turns it into the [`Rope`](../06-nodes.md#rope) node's half-split rotation. Written out, it is linear in `y` with per-row tables, and `swap` is a signed permutation `P`, so `swap(W x + b) = (P W) x + P b`. `RopedLinear` expresses it with built-in nodes only:

```cpp
input - lin -  cosTerm - "shift"/sinTerm;   // cosTerm = C * (W x + b)
input - swap -           sinTerm;           // out = S * ((P W) x + P b) + cosTerm
```

The loader fills `lin` with `(W, b)`, `swap` with `(P W, P b)` and the two [`EleAffine`](../06-nodes.md#eleaffine) scales with the FP32 tables `C`, `S` `[L, D]`. It costs a second `[D, D]` projection per roped input (77M extra values, about 150 MB in FP16).

### Nodes used

No model-specific nodes or shaders: [`Linear`](../06-nodes.md#linear), [`TokenEmbedding`](../06-nodes.md#tokenembedding), [`IndexCopy`](../06-nodes.md#indexcopy), [`Concat`](../06-nodes.md#concat), [`Slice`](../06-nodes.md#slice), [`Reshape`](../06-nodes.md#reshape), [`Permute`](../06-nodes.md#permute), [`EleAffine`](../06-nodes.md#eleaffine), [`LayerNorm`](../06-nodes.md#layernorm), [`RmsNorm`](../06-nodes.md#rmsnorm), [`Attention`](../06-nodes.md#attention), and the shared `PatchEmbedding`, `Transformer` and `FeedForward` groups.

### Reproduced quirks of the official code

The port reproduces these, and the verification checks each:

- **Action rows off by one**: the head's action rows start at `NUM_PATCHES + NUM_PROMPT_TOKENS = 512 + P - 1`, so it reads the last prompt token and the first 63 action queries, not the 64 queries. The rows move with the prompt length, so `Net::setPromptLength()` re-records the graph when `P` changes (the forward calls it).
- **BF16-rounded DINOv2 statistics**: the checkpoint's `preprocessor_config.json` saved ImageNet's mean / std rounded to BF16 (`0.484375, 0.455078125, 0.40625` / `0.228515625, 0.2236328125, 0.224609375`), and the processor uses those, not the exact ImageNet values.
- **Exact GELU in SigLIP**: timm 0.9.10's `vit_so400m_patch14_siglip_224` sets no `act_layer` and Prismatic passes `act_layer = None`, so `nn.GELU` (erf) runs, not SigLIP's tanh GELU. With the tanh form, SigLIP is off by rel L2 7.7e-3.
- **No BOS** for Qwen2.5, and the task lower-cased inside Qwen's chat template; the LLM sequence ends with 64 placeholders (id 1) and the stop id 2.

## Preprocessing

[`processing.h`](../../../models/experimental/vla_adapter/processing.h) ports `get_vla_action` and `run_libero_eval.process_action`:

- **Views**: `center_crop_image` (TF's `crop_and_resize` of the central 0.9 area back to 224, bilinear, with the float operations in TF's order and floating-point contraction off), then to_tensor and the two normalizations stacked as 6 channels. The pixels match the official ones bit for bit.
- **Prompt**: `"What action should the robot take to {task.lower()}?"` in Qwen's chat template.
- **State**: q01 / q99 normalization to `[-1, 1]` with clipping; **actions**: the inverse, the gripper passed through; then the environment's gripper mapping.

!!! warning "Only 224 x 224 views are verified"
    The official client resizes views to 224 with a JPEG round trip and TF's lanczos3 (`resize_image_for_policy`) before the policy. This port does not reproduce that: a 224 x 224 view goes in as it is (as LIBERO's are), and a view of any other size is resized with Pillow-style Lanczos, which is close to the client's resize but not equal to it (a held-out 256 x 256 input differs by up to 0.33 in the normalized pixels and 1.9e-2 in the chunk). Feed 224 x 224 views for results that match the official policy.

## Checkpoints

```
data/
├── ckpts/vla_adapter/openhelix/LIBERO-Spatial-Pro/
│   ├── model.safetensors               the Prismatic VLM, as published (BF16)
│   ├── action_head.safetensors         from action_head--checkpoint.pt
│   ├── proprio_projector.safetensors   from proprio_projector--checkpoint.pt
│   ├── config.json
│   └── dataset_statistics.json         q01 / q99 of the suite
├── tokenizers/vla_adapter/
│   └── tokenizer.json                  Qwen2.5's, from the same repo
└── images/
    ├── cam_high.jpg                    demo input (third-person)
    └── cam_left_wrist.jpg              demo input (wrist)
```

[`prepare-assets.py`](../../../models/experimental/vla_adapter/prepare-assets.py) downloads the repository's files (about 2.9 GB) as real files, with no symlinks, and runs [`openhelix-weights-convertor.py`](../../../models/experimental/vla_adapter/openhelix-weights-convertor.py), which turns the two `.pt` heads (DDP pickles, opened with `weights_only=True`) into safetensors with their BF16 values untouched. It works the same on Linux, Windows and macOS. `data/` is ignored by git, so the weights cannot be committed.

```bash
pip install torch safetensors "huggingface_hub>=0.23"   # the CPU build of torch is enough
python models/experimental/vla_adapter/prepare-assets.py
# elsewhere: --data <dir>, then run the demo with --data <dir>
```

### Loading weights

```cpp
#include "net.h"
#include "openhelix-weights.h"

loadWeights<"openhelix">(net);   // data/ckpts/vla_adapter/openhelix/<variant>/
// or, from any folder:
va::openhelix::loadWeights(net, vai::Checkpoint(dir));
```

## Running

### Build and run

Build in Release (on Windows, `--config Release`); the demo is only verified in Release builds.

**Linux** (GCC 14 or later):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target demo-vla_adapter
./build/bin/demo-vla_adapter
```

**Windows** (Visual Studio 2022, PowerShell, from a Developer PowerShell so Ninja and MSVC are on the path):

```powershell
cmake -S . -B build -G "Ninja Multi-Config"
cmake --build build --config Release --target demo-vla_adapter
.\build\bin\Release\demo-vla_adapter.exe
```

**macOS** (Mesa KosmicKrisp, which the verification below ran on):

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target demo-vla_adapter
# KosmicKrisp: point the loader at its ICD (Homebrew's path shown)
VK_ICD_FILENAMES=/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json ./build-release/bin/demo-vla_adapter
```

### demo-vla_adapter

Runs one policy step on two views, prints the mean time of the step (views to chunk), the peak resident memory and the 8 x 7 action chunk.

```
demo-vla_adapter [--fp32] [--verify dir] [--repeats n] [--data dir]
                 [--perturb rope|gate|layer|layerscale|encoder] [--task text] [image wrist_image]
```

| Argument | Default | Description |
|---|---|---|
| `--fp32` | off (FP16) | FP32 weights and activations |
| `--verify <dir>` | off | Compare every stage with the reference in `<dir>`, see [Verification](#verification) |
| `--repeats <n>` | 5 | Timed runs after one warm-up |
| `--data <dir>` | the repo's `data/` | Data root holding `ckpts/`, `tokenizers/` and `images/` |
| `--perturb <fault>` | off | A deliberate fault, to see `--verify` catch it |
| `--task <text>` | LIBERO-Spatial's sample task | The instruction |
| `image wrist_image` | `data/images/cam_high.jpg`, `cam_left_wrist.jpg` | The two views; 224 x 224 for exact results |

The state is the official sample observation's; `--verify` takes the views, the task and the state from the reference folder instead.

### NVIDIA RTX 2070 (Turing, 8 GB)

Turing has FP16 but no BF16, so run FP16 (the default); the BF16 checkpoint is converted to FP16 on load, and FP16 is verified against the FP32 reference (below). The GPU-resident estimate in FP16 is about 3 GB: 2.7 GiB of weights (1.39B parameters used plus the RoPE swap copies), 97 MiB of FP32 RoPE tables and tens of MB of activations; FP32 needs about twice as much and is for verification. These numbers are computed, not measured on the card, and the step latency on NVIDIA has not been measured yet.

## Verification

[`openhelix-reference.py`](../../../models/experimental/vla_adapter/openhelix-reference.py) runs the official code (`prismatic/extern/hf`, `get_vla_action` itself) in FP32 on the CPU, with the policy's BF16 casts turned off, and writes every stage to a folder. `--verify` compares the port with it stage by stage, in forward order, so the first stage that goes red names the part that is wrong; the exit code is 1 on any failure. Run it in both precisions: FP32 shows the math is the same, FP16 that the deployment precision stays within limits.

```bash
git clone https://github.com/OpenHelix-Team/VLA-Adapter
pip install torch==2.2.0 torchvision==0.17.0 timm==0.9.10 transformers==4.40.1 tokenizers==0.19.1 \
            numpy==1.26.4 tensorflow==2.15.0 safetensors pillow json-numpy requests msgpack msgpack-numpy
python models/experimental/vla_adapter/openhelix-reference.py --vla-adapter VLA-Adapter --out data/verify/vla_adapter
python models/experimental/vla_adapter/openhelix-reference.py --vla-adapter VLA-Adapter --out data/verify/vla_adapter --block-test

./build/bin/demo-vla_adapter --verify data/verify/vla_adapter          # FP16
./build/bin/demo-vla_adapter --verify data/verify/vla_adapter --fp32   # FP32
```

`--images A B --state ... --task ...` writes a reference for other inputs. `test-vla_adapter [--fp32] DIR` runs the whole network with random weights (written by [`random-net-reference.py`](../../../models/experimental/vla_adapter/random-net-reference.py)) against the official classes at three prompt lengths, which pins LayerScale, the registers and the head gates at values far from the trained ones.

The checks and their limits are in [`verify.h`](../../../models/experimental/vla_adapter/verify.h). Measured on an Apple M3 Pro (Mesa KosmicKrisp), on the official LIBERO-Spatial sample observation (P = 56, N = 633):

| Check | Limit FP32 / FP16 | FP32 | FP16 |
|---|---|---|---|
| Prompt ids, LLM ids, head row layout | equal | equal | equal |
| Pixels (6 channels x 2 views), max difference | 1e-5 | 0 | 0 |
| Normalized state, unnormalized and env actions, max difference | 1e-6 | 1.2e-7 | 1.2e-7 |
| Head block alone, random weights, rel L2 | 3e-6 / 2.5e-3 | 5.7e-7 | 4.6e-4 |
| DINOv2 block 22 / SigLIP block 25, rel L2 | 5e-5 / 2e-2 | 1.0e-5 / 5.8e-6 | 3.2e-3 / 3.4e-3 |
| Projector, rel L2 | 3e-5 / 1.5e-2 | 5.1e-6 | 2.5e-3 |
| LLM inputs and hidden states 1 / 12 / 23 / 24, rel L2 | 3e-5 / 1.5e-2 | ≤ 6.5e-6 | ≤ 2.7e-3 |
| Head x0, blocks 0 / 1 / 22, rel L2 | 1e-5 / 2.5e-3 | ≤ 1.9e-6 | ≤ 4.6e-4 |
| Head block 11, rel L2 | 2e-5 / 2e-2 | 3.8e-6 | 3.4e-3 |
| Normalized chunk `[8, 7]`, max difference | 5e-5 / 2e-2 | 2.0e-6 | 6.7e-4 |
| Repeated runs | bit-identical | yes | yes |

Three held-out inputs of 224 x 224 (out-of-distribution views with a clipped state, an upper-case task, mirrored and swapped views) also pass, with the chunk within 1.4e-5 (FP32) and 1.05e-2 (FP16). For comparison, the official BF16 deployment itself differs from the FP32 reference by up to 2.5e-2 on the sample. Each `--perturb` fault fails at the stage that holds it. The same FP16 verification also passes on Linux (GCC 14 build, Mesa lavapipe on the CPU; chunk 5.4e-4), as a second driver.
