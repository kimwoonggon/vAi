# VLA-JEPA

VLA-JEPA is a vision-language-action (VLA) model. Qwen3-VL-2B reads two camera views and the task instruction, and its last decoder block's output at 32 `<|embodied_action|>` tokens conditions a GR00T-style flow-matching DiT-B action head.
Starting from noise, the action head integrates a velocity field in 4 Euler steps and returns one chunk of 7 actions of 7 dimensions (xyz, rpy, gripper).
In training, a V-JEPA 2 world model predicts future video latents from the action tokens; inference does not use it.

The supported checkpoint is LeRobot's LIBERO policy. The implementation is experimental (`models/experimental/vla_jepa/`).

**References**: [checkpoint (`lerobot/VLA-JEPA-LIBERO`)](https://huggingface.co/lerobot/VLA-JEPA-LIBERO), [original repository](https://github.com/ginwind/VLA-JEPA), [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (tokenizer).
The checkpoint and the tokenizer are licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Inputs and outputs

| | Shape | Description |
|---|---|---|
| Camera views | 2 images, any size | `observation.images.image`, `observation.images.image2`, resized to 224 x 224, then to 256 x 256 as Qwen3-VL's processor does |
| Task | text | Placed in LeRobot's prompt template, see [Preprocessing](#preprocessing) |
| State | `[8]` | The robot's state, normalized with the checkpoint's mean and std |
| Noise | `[7, 7]` | Where the flow starts; the demo samples it from a seed |
| Action chunk | `[7, 7]` | Normalized, then post-processed into robot actions: clip, min/max unnormalize, gripper as -1 (close) / +1 (open) |

## Configuration

```cpp
namespace jepa = model::experimental::vla_jepa;

constexpr auto modelCfg = jepa::ModelConfig::libero();

jepa::Net net({
    .wDefaultDtype = Dtype::Fp16,
    .oDefaultDtype = Dtype::Fp16,
}, modelCfg);
```

### NeuralNetConfig

FP16 weights and activations are the default. Norm coefficients, the step table and the velocity output (`velocityHead`) stay FP32.
FP32 throughout (`--fp32` in the demo) is the reference-accuracy mode. BF16 is not used, so GPUs without BF16 support (for example NVIDIA Turing) run it.
For details, see [Using vAi > NeuralNet](../03-usage/neural-net.md).

### ModelConfig

`ModelConfig::libero()` is the only preset. `variant` (`"LIBERO"`) is also the checkpoint folder.

| Field | Value | Description |
|---|---|---|
| `vision` | 24 blocks, width 1024, 16 heads | Qwen3-VL-2B's ViT, 2D RoPE, patch 16, 2 x 2 merge |
| `language` | 28 blocks, width 2048, 16 Q / 8 KV heads, head 128 | Qwen3-VL-2B's decoder, QK norm, SwiGLU, interleaved MRoPE |
| `action` | 16 blocks, width 768, 12 heads | DiT-B; even blocks cross-attend to the conditioning, odd blocks self-attend |
| `deepstack` | `{5, 11, 17}` | Vision blocks whose taps are added to decoder blocks 0, 1, 2 |
| `cameras` | 2 | Views per observation |
| `imageSize` / `visionSize` | 224 / 256 | LeRobot's resize, then Qwen3-VL's `smart_resize` |
| `condTokens` | 32 | `<|embodied_action|>` rows that condition the DiT |
| `stateDim` / `actionDim` / `actionChunk` | 8 / 7 / 7 | State size, action size, actions per chunk |

`tokensPerImage()` is `(256 / 32)^2 = 64`, so the two views take 128 prompt tokens.

### RuntimeConfig

| Field | Default | Description |
|---|---|---|
| `maxTokens` | 512 | Prompt tokens (images and text) the buffers hold |
| `denoiseSteps` | 4 | Euler steps (`num_inference_timesteps`) |

## vAi graph

*`D`: decoder width (2048), `Da`: DiT width (768), `T`: prompt tokens.*

### Model architecture

```cpp
// prefill
input("inTokenIds") - embedding -     "in0"/imageCopy;   // [T] -> [T, D]
input("inImages")   - visionEncoder - "in1"/imageCopy;   // [2, 3, 256, 256] -> [128, D], plus deep0..2
imageCopy - decoder - condRows;                          // [T, D] -> [32, D]
condRows - crossKv[j];                                   // K, V of cross block j, kept for the denoise steps
input("inState") - stateEncoder - "in0"/catPrefix;       // [1, 8] -> [1, Da]
input("inFutureIds") - futureTokens - "in1"/catPrefix;   // the DiT's 32 learned queries -> [33, Da]

// one denoise step
input("inPrefix") -                  "in0"/catSequence;
input("inActions") - actionEncoder - "in1"/catSequence;  // [7, 7] -> [7, Da]
catSequence - actionDiT - actionRows - actionDecoder - velocityHead - output("outActions");
input("inActions") - "residual"/velocityHead;            // x + v / 4
stepTable - ditCond / timeBias / positions;              // this step's rows of the host-built table
```

- **`visionEncoder`**: GR00T N1.7's Qwen3-VL vision tower (`models/experimental/gr00t17/groups/vision-encoder.h`), with its DeepStack mergers and its `InterpPosEmbed` node.
- **`imageCopy`** ([`IndexCopy`](../06-nodes.md#indexcopy)) writes the image tokens over the `<|image_pad|>` rows of the token embeddings.
- **`decoder`** ([`groups/decoder.h`](../../../models/experimental/vla_jepa/groups/decoder.h)): 28 `TransformerBlock`s, causal, with MRoPE positions the host writes per token. After blocks 0, 1 and 2 an `IndexCopy` (accumulate) adds the DeepStack taps at the image rows. VLA-JEPA reads the last block's output before the final RMSNorm, so that norm does not run.
- **`condRows`** ([`Slice`](../06-nodes.md#slice)) takes the 32 `<|embodied_action|>` rows. The template puts them 6 tokens before the end, so the slice starts at `-38`; `prefill()` checks the prompt and throws otherwise.
- **`actionDiT`**, **`actionEncoder`**, **`crossKv`**: GR00T N1.7's DiT groups (`models/experimental/gr00t17/groups/`). AdaLayerNorm takes each block's `(1 + scale, shift)` from the step table.
- **`stepTable`** ([`CyclicTableReader`](../06-nodes.md#cyclictablereader)): t is fixed per step (0, 250, 500, 750 of 1000 buckets), so everything that depends only on t (timestep MLP, AdaLN modulation, the action encoder's time half, the position rows) is computed once on the host at load time.

`prefill(images, promptTokenIds, state)` runs the views and the prompt once per observation. `decode(&actions)` runs the 4 Euler steps on the noise in place; `rewind()` and `denoise()` run them one at a time.

### Model-specific nodes

None. VLA-JEPA uses built-in nodes and GR00T N1.7's groups and `InterpPosEmbed` node, so its demo depends on `experimental-gr00t17-shaders`. It needs no optional Vulkan extension.

### Nodes used

[`Linear`](../06-nodes.md#linear),
[`TokenEmbedding`](../06-nodes.md#tokenembedding),
[`IndexCopy`](../06-nodes.md#indexcopy),
[`Slice`](../06-nodes.md#slice),
[`Concat`](../06-nodes.md#concat),
[`Permute`](../06-nodes.md#permute),
[`LayerNorm`](../06-nodes.md#layernorm),
[`RmsNorm`](../06-nodes.md#rmsnorm),
[`Attention`](../06-nodes.md#attention),
[`CacheManager`](../06-nodes.md#cachemanager),
[`GatedMul`](../06-nodes.md#gatedmul),
[`CyclicTableReader`](../06-nodes.md#cyclictablereader)

## Preprocessing

[`processing.h`](../../../models/experimental/vla_jepa/processing.h) ports LeRobot's pre- and post-processor:

1. **Views**: pixels to `[0, 1]`, area resize to 224 x 224 (`F.interpolate(mode="area")`), Qwen3-VL's `smart_resize` to 256 x 256 (bicubic with antialias, as torchvision), then `(x - 0.5) / 0.5`.
2. **Prompt**: one user turn of Qwen3-VL's chat template, images first, reply opened:
   `Your task is {task}. Infer the temporal dynamics from frames {3 x 8 <|action_k|>} and produce the corresponding policy actions {32 x <|embodied_action|>}.`
   The added tokens are inserted by id (151669 on), so the stock Qwen3-VL `tokenizer.json` is enough. Each `<|image_pad|>` is expanded to 64.
3. **State**: `(x - mean) / (std + 1e-8)`.
4. **Actions**: clip to `[-1, 1]`, snap the gripper at 0.5, min/max unnormalize, gripper to `1 - 2 * (a > 0.5)`.

## Assets

```
data/
├── ckpts/vla_jepa/lerobot/LIBERO/        ModelConfig::variant
│   ├── model.safetensors                  6.2 GB, BF16
│   └── policy_preprocessor_step_3_normalizer_processor.safetensors
├── tokenizers/qwen3vl/
│   └── tokenizer.json
└── images/
    ├── cam_high.jpg                       Demo input (in the repository)
    └── cam_left_wrist.jpg
```

[`prepare-assets.py`](../../../models/experimental/vla_jepa/prepare-assets.py) downloads the files from Hugging Face (public, no login) into this layout as real files, with the revisions the port was verified against. It runs the same on Linux, Windows and macOS:

```bash
pip install "huggingface_hub>=0.23"
python models/experimental/vla_jepa/prepare-assets.py                # into the repo's data/
python models/experimental/vla_jepa/prepare-assets.py --data D:/vai-data   # elsewhere; pass the same --data to the demo
```

The checkpoint is used as it is. It also holds the world model and Qwen's LM head, which the loader never reads.
`data/` is git-ignored apart from a few named small files, so checkpoints and tokenizers are never committed.

### Loading weights

[`lerobot-weights.h`](../../../models/experimental/vla_jepa/lerobot-weights.h) maps the checkpoint to the graph. Every `*.safetensors` in the folder is opened, which is how the normalizer statistics are found; keep no other `.safetensors` files there.

```cpp
loadWeights<"lerobot">(net);   // VAI_DATA_DIR "/ckpts/vla_jepa/lerobot/LIBERO"

// or from any folder
const vai::Checkpoint ckpt(dir);
jepa::lerobot::loadWeights(net, ckpt);
const jepa::Normalizer normalizer = jepa::Normalizer::load(ckpt);
```

## Running

Build `Release`: the host-side preprocessing and weight conversion are slow in a Debug build.

### Linux

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target demo-vla_jepa test-vla_jepa-blocks
./build/bin/demo-vla_jepa
```

GCC 14 (as in CI), the Vulkan loader and headers (`libvulkan-dev`) and a recent `glslc` (the Vulkan SDK's; older distribution `glslc` builds can fail to optimize some of vAi's cooperative-matrix shaders).

### Windows (PowerShell, Visual Studio 2022)

From a *Developer PowerShell for VS 2022* with the Vulkan SDK installed (`VULKAN_SDK` set):

```powershell
cmake -S . -B build -G "Ninja Multi-Config"
cmake --build build --config Release --target demo-vla_jepa test-vla_jepa-blocks
.\build\bin\Release\demo-vla_jepa.exe
python models\experimental\vla_jepa\prepare-assets.py   # before the first run
```

### macOS

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target demo-vla_jepa test-vla_jepa-blocks
VK_ICD_FILENAMES=/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json ./build-release/bin/demo-vla_jepa
```

`VK_ICD_FILENAMES` selects Mesa's KosmicKrisp driver (Homebrew `mesa`); the path depends on the Homebrew prefix. Leave it out to use the default ICD.

### demo-vla_jepa

Runs one observation (two views, a task, a fixed example state, noise from seed 0), times the prefill and the 4 denoise steps, and prints the normalized and robot action chunk.

```
demo-vla_jepa [--fp32] [--verify dir] [--profile] [--repeats n] [--task text] [--data dir] [--dump file] [image image2]
```

| Argument | Default | Description |
|---|---|---|
| `--fp32` | off (FP16) | FP32 weights and activations |
| `--verify <dir>` | off | Compare every stage with a reference folder, see [Verification](#verification). The images, task, state and noise come from the folder |
| `--profile` | off | Per-kernel GPU times of one prefill and one decode |
| `--repeats <n>` | 5 | Timed runs |
| `--task <text>` | `put the bowl on the plate` | Instruction |
| `--data <dir>` | the repo's `data/` | Data root for the checkpoint, tokenizer and default images |
| `--dump <file>` | off | Write the normalized chunk's FP32 bytes, for comparing reruns |
| `image image2` | `data/images/cam_high.jpg`, `cam_left_wrist.jpg` | The two views |

The default data root is the repository's `data/` as an absolute path fixed at configure time (`VAI_DATA_DIR`), so the demo runs from any working directory. Use `--data` when the binary or the assets move.

### NVIDIA RTX 2070 (Turing, 8 GB)

Use the default FP16 mode; Turing has no BF16, and nothing here needs it.
The weights the graph reads are 2.28 B parameters, 4.25 GiB in FP16; with activations and workspace for a ~230-token prompt the estimate is about 5 GB of VRAM, which fits in 8 GB. FP32 (`--fp32`, ~8.5 GiB of weights) does not fit.
The loader converts the BF16 checkpoint tensor by tensor on the host, so host RAM needs are well below the checkpoint size.
**These figures are estimates; the port has not yet been measured on an RTX 2070.** On that GPU, `--verify` runs in FP16; for FP32 coverage use the block test, whose random-weight blocks are small.

## Verification

[`lerobot-reference.py`](../../../models/experimental/vla_jepa/lerobot-reference.py) runs LeRobot's own policy, pre- and post-processor and sampler in FP32 on the CPU (BF16 autocast off) and writes the inputs and every stage's output to a folder. `--verify` compares vAi with it and exits with 1 on a mismatch.
[`block-test-reference.py`](../../../models/experimental/vla_jepa/block-test-reference.py) and `test-vla_jepa-blocks` check one cross-attention DiT block, one self-attention DiT block, one Qwen3-VL decoder block (FP32 and FP16) and the host step table against PyTorch with random weights.

```bash
pip install "lerobot[vla_jepa]"   # LeRobot >= 0.7.1
python models/experimental/vla_jepa/lerobot-reference.py --out vla_jepa-reference
python models/experimental/vla_jepa/block-test-reference.py --out vla_jepa-blocks

./build/bin/demo-vla_jepa --verify vla_jepa-reference           # FP16
./build/bin/demo-vla_jepa --verify vla_jepa-reference --fp32    # FP32
./build/bin/test-vla_jepa-blocks vla_jepa-blocks
```

The checks and tolerances are in [`verify.h`](../../../models/experimental/vla_jepa/verify.h).
Measured on an Apple M3 Pro (Mesa KosmicKrisp 26.3.1). Set A: `cam_high.jpg` + `cam_left_wrist.jpg`, 221 tokens. Set B: another view pair, a longer task, 234 tokens. Held-out: four further sets (odd image sizes, grayscale, long task), worst value.

| Check | Tolerance FP32 / FP16 | FP32 A / B | FP16 A / B | FP16 held-out (worst) |
|---|---|---|---|---|
| Pixels, max difference | 1e-5 / 1e-5 | 4.8e-7 / 4.8e-7 | 4.8e-7 / 4.8e-7 | |
| Prompt ids | equal | equal | equal | equal |
| Image tokens, relative L2 | 1e-4 / 2e-2 | 4.2e-6 / 4.3e-6 | 1.9e-3 / 2.0e-3 | |
| Decoder block 13, relative L2 | 1e-4 / 5e-2 | 3.5e-7 / 3.8e-7 | 1.1e-3 / 1.1e-3 | |
| Conditioning tokens, relative L2 | 1e-4 / 5e-2 | 5.2e-6 / 5.0e-6 | 2.4e-2 / 2.3e-2 | 2.5e-2 |
| Actions after step 4, relative L2 | 1e-4 / 5e-2 | ≤ 3.0e-6 | ≤ 4.3e-3 | 1.3e-2 |
| Normalized actions, max difference | 5e-4 / 5e-2 | 1.6e-6 / 5.6e-7 | 1.7e-3 / 1.3e-3 | |
| Robot actions, max difference | 5e-4 / 5e-2 | 1.0e-6 / 4.0e-7 | 8.8e-4 / 1.2e-3 | 2.2e-3 |
| Gripper (open / close) | equal | equal | equal | equal |

Block test (random weights): step table relative error 4.5e-8; DiT cross / self and decoder blocks relative L2 ≤ 1.3e-6 in FP32 and ≤ 1.1e-3 in FP16. Repeated runs are bit-identical.

FP16's largest error is at the conditioning tokens, accumulated over 28 decoder blocks; it reaches the actions at about 1e-3. For comparison, LeRobot's own BF16 deployment path is further from the FP32 math (conditioning 5.9e-2) than vAi's FP16.

On M3 Pro with KosmicKrisp, one chunk takes about 1.8 s of prefill and 0.2 s of denoising in FP16.
