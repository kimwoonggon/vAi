# Evo-1

Evo-1(MINT-SJTU, CVPR 2026)은 소형 비전-언어-행동(VLA) 모델입니다. InternVL3-1B가 카메라 뷰 최대 3개와 작업 지시문을 읽습니다.
InternViT-300M이 448 x 448 뷰 하나를 이미지 토큰 256개로 바꾸고, 앞 14블록만 남긴 Qwen2.5-0.5B가 이 토큰이 들어간 1024토큰 프롬프트를 읽습니다.
flow-matching 액션 헤드는 이 컨텍스트의 모든 행과 로봇 상태 토큰 하나에 cross-attention하며, 균등분포 노이즈를 정해진 수의 Euler step으로 50개짜리 액션 chunk로 바꿉니다.

지원 체크포인트는 LIBERO(`MINT-SJTU/Evo1_LIBERO`, 파라미터 776M, 카메라 2대, 7차원 액션)입니다. 구현은 실험 단계입니다(`models/experimental/evo1/`).
모델 전용 노드나 셰이더는 없습니다.

**참고**: [논문](https://arxiv.org/abs/2511.04555), [코드](https://github.com/MINT-SJTU/Evo-1)(`evo1-flash` 브랜치),
[체크포인트](https://huggingface.co/MINT-SJTU/Evo1_LIBERO), [InternVL3-1B](https://huggingface.co/OpenGVLab/InternVL3-1B)

**라이선스**: Evo-1 코드는 MIT, 데모가 토크나이저를 쓰는 InternVL3-1B는 Apache-2.0입니다.
가중치 저장소 `MINT-SJTU/Evo1_LIBERO`에는 **라이선스 카드가 없어** 사용 조건을 알 수 없습니다. 가중치나 변환한 파일을 재배포하기 전에 저자에게 확인하세요.
변환한 파일은 `data/` 아래에 두며, `.gitignore`가 이 폴더를 git에서 제외합니다.

## 구성

```cpp
namespace evo1 = model::experimental::evo1;

auto modelCfg = evo1::ModelConfig::libero();
modelCfg.cameras = 2;   // 로봇이 주는 뷰 수(1~3). 나머지는 검은 뷰로 채우고 mask합니다

evo1::Net net({
    .wDefaultDtype = Dtype::Fp16,
    .oDefaultDtype = Dtype::Fp16,
}, modelCfg, {
    .denoiseSteps = 50,
});
```

### NeuralNetConfig

가중치와 활성값은 `wDefaultDtype`, `oDefaultDtype`(FP16 또는 FP32)을 따릅니다. 이와 상관없이 norm 계수, InternViT의 position bias,
헤드의 step별 테이블, Euler step 사이에 이어지는 액션 chunk는 FP32로 유지합니다.
체크포인트는 BF16이지만 로더가 변환하므로, BF16을 지원하지 않는 GPU에서도 FP16으로 실행됩니다.

### ModelConfig

| 필드 | 값 | 설명 |
|---|---|---|
| `variant` / `armKey` | `LIBERO` / `libero_robot` | 체크포인트 폴더 / `norm_stats.json`의 로봇 항목 |
| `views` / `cameras` | 3 / 2 | 프롬프트의 이미지 자리 수 / 로봇이 주는 뷰 수 |
| `imageSize`, `patchSize` | 448, 14 | 뷰당 타일 1개: 패치 32 x 32, pixel shuffle 뒤 이미지 토큰 256개 |
| `promptTokens` | 1024 | 프롬프트를 이 길이까지 pad합니다(`max_text_length`) |
| `horizon`, `actionDim` | 50, 24 | chunk당 액션 수, 액션 하나의 폭(pad 포함. 로봇은 7차원을 씀) |
| `stateDim` | 24 | 상태 폭(pad 포함. 로봇은 8차원을 줌) |
| `vision` | InternViT-300M | 24블록, 폭 1024, LayerNorm, GELU |
| `language` | Qwen2.5-0.5B, 14블록 | 폭 896, Q 14 / KV 2 헤드, SwiGLU 4864, RoPE base 1e6 |
| `action` | 헤드 블록 8개 | 폭 896, 8헤드, GELU 3584 |

### RuntimeConfig

| 필드 | 기본값 | 설명 |
|---|---|---|
| `denoiseSteps` | `50` | Euler step 수(`num_inference_timesteps`). 공식 서버는 50, LeRobot 포트는 32 |

## 입력과 출력

| | 형태 | 설명 |
|---|---|---|
| 뷰 | RGB 이미지 1~3장, 크기 무관 | 각각 448 x 448로 resize(bicubic, antialias, 종횡비 무시)한 뒤 ImageNet 정규화. 없는 뷰는 검은 이미지로 채우고 mask |
| 작업 지시문 | 텍스트 | 이미지 자리 뒤에 붙습니다. 프롬프트 전체가 1024토큰 안에 들어가야 합니다 |
| 상태 | float 8개 | `norm_stats.json`의 min/max로 [-1, 1]에 정규화, clamp, 24까지 0으로 pad |
| 노이즈 | [50, 24] | [-1, 1) 균등분포(데모는 seed를 고정하고, `--verify`는 기준 출력의 노이즈를 씀) |
| **출력** | [50, 7] | 역정규화한 액션 chunk: xyz, rpy, gripper |

### 어떤 "원본"을 따르는가

- **flash-attn 의미론.** 공식 코드는 프롬프트를 1024토큰까지 pad하고, padding과 빠진 뷰의 이미지 토큰을 mask합니다.
  공식 README가 필수라고 적은 flash-attn을 쓰면, mask된 행은 모든 디코더 블록에서 attention 출력이 0이 됩니다. eager fallback에서는 이 행들도 attention을 합니다.
  헤드는 mask된 행까지 1024행 전부에 cross-attention하므로 두 경로의 액션이 달라집니다(테스트 입력에서 relative L2 0.49).
  vAi는 flash-attn을 따릅니다. mask된 행은 attention을 건너뜁니다. mask된 행을 헤드에서 버리는 LeRobot 포트는 또 다른 함수이며, 여기서 맞추는 대상이 아닙니다.
- **이미지 전처리.** vAi는 Evo-1 embedder의 경로(RGB, torchvision bicubic + antialias)를 따릅니다. 모델이 학습된 경로입니다.
  공식 LIBERO 서버(`Evo1_server.py`)는 `cv2.resize`(bilinear)로 resize하고, 클라이언트가 이미 RGB로 보낸 이미지에 `cvtColor(BGR2RGB)`를 적용합니다. 그래서 서버에서는 모델에 BGR이 들어갑니다.
  같은 프레임에서 액션이 최대 1.0(relative L2 0.48)까지 달라집니다. 서버의 시뮬레이터 성공률을 재현하려면 뷰를 서버와 같은 방식으로 넣어야 합니다.

## vAi 그래프

vAi에서 모델은 노드를 `-`로 연결해 만든 DAG입니다. 자세한 내용은 [vAi 사용법 > Node](../03-usage/node.md)와 [NodeGroup](../03-usage/node-group.md)을 참조하세요.

### 모델 구조

`Net`은 그래프 두 개를 실행합니다. chunk마다 `prefill()`을 한 번, 그다음 `decode()`(`denoise()`를 `denoiseSteps`번 호출)를 실행합니다.

```cpp
// prefill: 뷰와 프롬프트 -> 헤드 블록마다 key, value 한 쌍
input("inTokenIds") - embedding -       "in0"/imageCopy;   // [1024] -> [1024, 896]
input("inImages")   - visionEncoder -   "in1"/imageCopy;   // [3, 3, 448, 448] -> [768, 896]
imageCopy - decoder -                   "in0"/catContext;  // 이미지 토큰 배치, 14블록 + final norm
input("inState") - stateEncoder -       "in1"/catContext;  // [1, 24] -> [1, 896]
catContext - crossKv[j];                                   // [1025, 896] -> 헤드 블록 j의 K, V

// denoise: Euler step 하나, x <- x + v(x, t) / steps
input("inActions") - actionHead - output("outActions");                  // [50, 24], FP32
input("inActions") - stepTable -     "cond"/actionHead;                  // 이 step의 norm2 scale, shift
input("inActions") - positionTable - "positions"/actionHead;             // 액션 인코더의 sinusoid
```

- **`imageCopy`**([`IndexCopy`](../06-nodes.md#indexcopy))는 이미지 토큰 768개를 토큰 임베딩의 `<IMG_CONTEXT>` 행에 씁니다.
- **`decoder`**는 행을 프롬프트와 다른 순서로 읽습니다. attention이 읽는 행이 먼저, mask된 행이 뒤에 옵니다. 순서는 `prefill()`이 호스트에서 프롬프트로 계산합니다. 헤드의 cross-attention은 행 순서와 무관하므로 뒤에서 순서를 되돌릴 필요가 없습니다. RoPE는 원래 프롬프트 위치를 씁니다.
- **`stepTable`**([`CyclicTableReader`](../06-nodes.md#cyclictablereader))은 Euler step과 헤드 블록마다 norm2의 scale, 그리고 shift에 time embedding 행 `int(i / steps * 999)`를 더한 값을 담습니다. 로더가 만들어 두므로 time embedding에 노드가 들지 않습니다.
- **`actionHead`**의 마지막 `Linear`는 chunk를 residual로 받고 `scalarScale = 1 / steps`를 적용하므로, Euler 갱신이 velocity projection 안에서 끝납니다. pad된 액션 17차원에 해당하는 행은 0입니다(공식 action mask).

### NodeGroup

| 그룹 | 파일 | 내용 |
|---|---|---|
| `VisionEncoder` | [`groups/vision-encoder.h`](../../../models/experimental/evo1/groups/vision-encoder.h) | `PatchEmbedding`(패치를 2 x 2 타일 순서로) + class token, `TransformerBlock<Classic>` 24개(LayerScale은 가중치에 fold), `Reshape` 하나로 된 pixel shuffle, mlp1(LayerNorm + GELU MLP) |
| `DecoderBlock` / `Decoder` | [`groups/decoder.h`](../../../models/experimental/evo1/groups/decoder.h) | Qwen2 블록. `Slice`가 attention을 받는 행(RMSNorm, causal GQA attention, 세 section이 같은 MRoPE)과 attention을 건너뛰는 mask 행을 나누고, `Concat`이 SwiGLU FFN 앞에서 합칩니다 |
| `ActionEncoder`, `HeadBlock`, `ActionHead` | [`groups/action-head.h`](../../../models/experimental/evo1/groups/action-head.h) | position 테이블을 residual로 받는 `Linear` 3개. LayerNorm, cross-attention(gr00t17의 `CrossAttention`, `KvProjection`), step별 계수를 받는 LayerNorm, GELU FFN. norm_out, seq_pool, MLP head |

### 사용 노드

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

## 체크포인트

```
data/
├── ckpts/evo1/mint/LIBERO/
│   ├── model.safetensors         mp_rank_00_model_states.pt를 변환한 파일 (BF16, 1.45 GiB)
│   ├── config.json
│   └── norm_stats.json           로봇 상태와 액션의 min/max
├── tokenizers/internvl3/
│   └── tokenizer.json            InternVL3-1B의 토크나이저
└── images/
    ├── cam_high.jpg              데모 입력
    └── cam_left_wrist.jpg
```

공식 체크포인트는 DeepSpeed `mp_rank_00_model_states.pt`입니다. [`prepare-assets.py`](../../../models/experimental/evo1/prepare-assets.py)가 이 파일과 토크나이저를 Hugging Face에서 내려받고,
[`mint-weights-convertor.py`](../../../models/experimental/evo1/mint-weights-convertor.py)로 변환합니다. 변환기는 pickle을 `torch.load(weights_only=True)`로 열고, module의 텐서를 이름과 BF16 값 그대로 저장합니다.
두 스크립트 모두 심링크가 아닌 실제 파일을 쓰므로 Windows에서도 같은 명령이 동작합니다. 두 저장소는 포트를 검증한 커밋으로 고정되어 있습니다.

```bash
pip install torch safetensors huggingface_hub
python models/experimental/evo1/prepare-assets.py
```

| 옵션 | 설명 |
|---|---|
| `--data DIR` | 다른 data 폴더(기본값: 저장소의 `data/`). 데모에는 `--ckpt`, `--tokenizer`로 알려 줍니다 |
| `--revision`, `--tokenizer-revision` | 두 저장소의 다른 커밋(최신은 `main`) |
| `--skip-weights` | 토크나이저만 받음 |
| `--force` | 기존 `model.safetensors`가 있어도 다시 변환 |

내려받은 파일은 Hugging Face 캐시(`HF_HOME`)를 거칩니다. `HF_HUB_OFFLINE=1`이면 네트워크 없이 캐시를 다시 씁니다.

### 가중치 로드

```cpp
#include "net.h"
#include "mint-weights.h"

loadWeights<"mint">(net);   // data/ckpts/evo1/mint/<variant>/
```

로더는 InternViT의 LayerScale을 projection에 fold하고, position embedding을 patch projection의 bias에 더하고, `nn.MultiheadAttention`의 `in_proj`를 Q, K, V로 나누고, step 테이블을 만듭니다.

## 실행

데모가 기본 에셋을 읽는 `VAI_DATA_DIR`는 저장소의 `data/` 절대 경로이며, CMake configure 때 정해집니다.
그래서 데모는 어느 작업 디렉터리에서 실행해도 되고, `--ckpt`와 `--tokenizer`로 바꿀 수 있습니다.

### Linux

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target demo-evo1 test-evo1-blocks
./build/bin/demo-evo1
```

NVIDIA 드라이버는 자체 Vulkan ICD를 설치합니다. glslc는 CI처럼 Vulkan SDK의 것을 쓰세요. Ubuntu 24.04가 패키징한 shaderc 2023.8은 `vai/shaders/linear-cm-amd.comp`의 최적화에 실패해("Cooperative matrix type must be B Type") 빌드가 멈춥니다.

### Windows (PowerShell)

```powershell
python models\experimental\evo1\prepare-assets.py
cmake -S . -B build -G "Ninja Multi-Config"     # VS 2022 개발자 셸에서. 또는 -G "Visual Studio 17 2022"
cmake --build build --config Release --target demo-evo1 test-evo1-blocks
.\build\bin\Release\demo-evo1.exe
```

Release 빌드를 쓰세요. 데모는 peak working set을 peak 메모리로 출력합니다.

### macOS

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target demo-evo1 test-evo1-blocks
VK_ICD_FILENAMES=/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json ./build-release/bin/demo-evo1
```

macOS에서는 Release 빌드만 실행해 보았습니다. `VK_ICD_FILENAMES`는 Mesa의 KosmicKrisp 드라이버(Homebrew `mesa`)를 고릅니다. 경로는 설치 위치에 맞게 바꾸세요.

### demo-evo1

카메라 뷰 두 장, 작업 지시문, 임의의 로봇 상태로 액션 chunk 하나를 만들고, prefill / denoise 시간, peak 메모리, 5번째마다의 액션을 출력합니다.

```
demo-evo1 [--fp32] [--steps n] [--repeats n] [--task text] [--ckpt dir] [--tokenizer file]
          [--verify dir] [--perturb layerscale|timerow|noise|rope] [image image2]
```

| 인자 | 기본값 | 설명 |
|---|---|---|
| `--fp32` | 꺼짐 (FP16) | 가중치와 활성값을 FP32로 |
| `--steps` | `50` | Euler step 수 |
| `--repeats` | `5` | warm-up 뒤 시간을 재는 실행 횟수 |
| `--task` | `"pick up the black bowl and place it on the plate"` | 작업 지시문 |
| `--ckpt` | `data/ckpts/evo1/mint/LIBERO` | `model.safetensors`와 `norm_stats.json`이 있는 폴더 |
| `--tokenizer` | `data/tokenizers/internvl3/tokenizer.json` | InternVL3 토크나이저 |
| `--verify <dir>` | 꺼짐 | 모든 단계를 기준 출력과 비교, [검증](#검증) 참조 |
| `--perturb` | 꺼짐 | `--verify`가 잡는지 보려고 일부러 넣는 결함 |
| `image image2` | `data/images/cam_high.jpg`, `cam_left_wrist.jpg` | 카메라 뷰(1~3장) |

### NVIDIA RTX 2070 (Turing, 8 GB)

아직 측정하지 않았습니다. 아래는 추정입니다.

- FP16(기본값)을 쓰세요. Turing은 BF16을 지원하지 않지만 필요하지도 않습니다. 로더가 BF16 체크포인트를 변환하며, FP16 경로는 아래와 같이 검증되었습니다.
- 메모리: FP16 가중치는 1.45 GiB입니다. 활성값과 작업 공간을 더해 VRAM 약 2 GB가 필요할 것으로 봅니다. FP32(`--fp32`, 가중치 약 2.9 GiB)도 들어갈 것입니다.
- Apple M3 Pro(KosmicKrisp)에서 chunk 하나는 약 6.6초(FP16, 32 step)이고 대부분 prefill(약 2.6 TFLOP. 대부분 InternViT이며 그중 1/3이 검은 세 번째 뷰 몫)입니다.
  RTX 2070에서는 데모가 출력하는 시간을 측정값으로 모으면 됩니다.

## 검증

[`mint-reference.py`](../../../models/experimental/evo1/mint-reference.py)는 공식 Evo-1 코드(`evo1-flash` 브랜치, transformers 4.39, InternVL3-1B remote code)를 CPU에서 FP32로 실행합니다. flash-attn의 masking을 재현하고 BF16은 끕니다.
각 단계의 출력을 입력과 함께 폴더에 저장합니다. `--verify`는 이미지, 지시문, 상태, 노이즈, step 수를 그 폴더에서 읽어 단계별로 비교하며, 하나라도 어긋나면 종료 코드가 1입니다.

```bash
git clone https://github.com/MINT-SJTU/Evo-1
pip install torch==2.5.1 torchvision==0.20.1 transformers==4.39.0 "accelerate<1" timm einops safetensors pillow
python models/experimental/evo1/mint-reference.py --evo1 Evo-1 --out evo1-reference
./build/bin/demo-evo1 --verify evo1-reference            # FP16
./build/bin/demo-evo1 --verify evo1-reference --fp32
```

블록 테스트는 InternViT 블록 하나, flash-attn varlen 의미론의 Qwen2 블록 하나, 헤드 블록 하나를 seed를 고정한 랜덤 가중치로 공식 PyTorch 모듈(float64)과 비교합니다.

```bash
python models/experimental/evo1/tests/blocks.py --evo1 Evo-1 --out evo1-blocks
./build/bin/test-evo1-blocks evo1-blocks
```

[`tests/golden.py`](../../../models/experimental/evo1/tests/golden.py)는 뷰 1~3개와 자체 flash-attn 에뮬레이션으로 처음 보는 입력의 기준 출력을 만듭니다. [`tests/mutate.py`](../../../models/experimental/evo1/tests/mutate.py)는 그럴듯한 이식 버그 12개를 하나씩 넣어 테스트가 잡는지 확인합니다(12개 모두 잡힘).

허용 오차와 그 근거는 [`verify.h`](../../../models/experimental/evo1/verify.h)에 있습니다. Apple M3 Pro(Mesa KosmicKrisp), 뷰 2개, 50 step에서 측정한 값입니다.

| 검사 | 허용 오차 FP32 / FP16 | FP32 | FP16 |
|---|---|---|---|
| 프롬프트 id, attention 배치, time row | 일치 | 일치 | 일치 |
| 픽셀, 최대 차이 | 3e-4 | 4.6e-5 | 4.6e-5 |
| InternViT 출력, relative L2 | 1e-3 / 1e-2 | 2.3e-6 | 2.0e-3 |
| 컨텍스트(final norm), relative L2 | 2e-3 / 1e-2 | 7.8e-4 | 2.2e-3 |
| 가장 나쁜 Euler step, relative L2 | 1e-3 / 1e-2 | 4.7e-4 | 1.2e-3 |
| 로봇 액션, 최대 차이 | 5e-3 / 2e-2 | 6.5e-4 | 1.5e-3 |
| 같은 입력 두 번 | 비트 동일 | 동일 | 동일 |

뷰 1개, 3개, 448 x 448 입력, 32 / 50 step, FP16 / FP32의 처음 보는 기준 출력도 통과합니다. 블록 테스트는 KosmicKrisp(FP32 4~6e-7, FP16 3.3~4.1e-4 relative L2)와
두 번째 드라이버인 Mesa lavapipe(llvmpipe, Linux arm64. FP32 4.2~5.7e-7, FP16 3.3~4.1e-4)에서 통과합니다.
