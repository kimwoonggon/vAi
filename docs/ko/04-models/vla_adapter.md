# VLA-Adapter

VLA-Adapter(OpenHelix, AAAI 2026)는 소형 비전-언어-행동(VLA) 모델입니다. 두 비전 타워, 레지스터가 있는 DINOv2 ViT-L/14와 SigLIP So400m/14가 카메라 뷰를 하나씩 읽고, fused-GELU MLP가 두 특징을 이어 붙여 Qwen2.5-0.5B로 투영합니다. Qwen2.5는 이미지 토큰, 작업 지시, 학습된 행동 쿼리 64개를 읽습니다. 그다음 24블록 "Pro" 행동 헤드가 LLM의 모든 레이어를 참조해(bridge attention) 7차원 행동 8개로 된 청크를 forward 한 번에 회귀합니다. 디노이징 루프는 없습니다.

지원 체크포인트는 LIBERO-Spatial-Pro(전체 1.4B 파라미터)입니다. 구현은 실험 단계입니다(`models/experimental/vla_adapter/`).

**참고**: [논문](https://arxiv.org/abs/2509.09372), [프로젝트 페이지](https://vla-adapter.github.io/), [저장소](https://github.com/OpenHelix-Team/VLA-Adapter), [체크포인트(HuggingFace)](https://huggingface.co/VLA-Adapter/LIBERO-Spatial-Pro)

**라이선스**: 코드와 체크포인트는 MIT이고, 바탕이 된 백본(DINOv2, SigLIP, Qwen2.5-0.5B)은 Apache-2.0입니다.

## 입력과 출력

정책 한 스텝의 입력은 다음과 같습니다.

| 입력 | 형태 | 설명 |
|---|---|---|
| 3인칭 뷰 | 224 x 224 RGB | LIBERO의 `agentview` 카메라 |
| 손목 뷰 | 224 x 224 RGB | LIBERO의 손목 카메라 |
| 작업 | 텍스트 | 예: `"pick up the black bowl between the plate and the ramekin and place it on the plate"` |
| 상태 | float 8개 | 엔드이펙터 위치(3), axis-angle(3), 그리퍼 관절(2), 로봇 단위 |

출력은 행동 청크 `[8, 7]`입니다. 엔드이펙터의 위치 변화(3), 회전 변화(3), 그리퍼입니다. 데모는 이를 로봇 단위로 출력하고, LIBERO 환경이 받는 형태(그리퍼 -1 열림 / +1 닫힘)도 함께 출력합니다.

## 구성

```cpp
namespace va = model::experimental::vla_adapter;

constexpr auto modelCfg = va::ModelConfig::liberoSpatial();

va::Net net({
    .wDefaultDtype = Dtype::Fp16,
    .oDefaultDtype = Dtype::Fp16,
}, modelCfg);
```

### NeuralNetConfig

가중치와 활성값은 `wDefaultDtype`, `oDefaultDtype`을 따릅니다. FP16과 FP32 모두 검증했습니다. norm 계수, 위치 bias, 행동 헤드의 RoPE 테이블은 FP32로 유지하고, FP16에서도 행동 청크는 헤드에서 FP32로 나옵니다.
자세한 내용은 [NeuralNet](../03-usage/neural-net.md)을 참조하세요.

### ModelConfig

팩토리는 `ModelConfig::liberoSpatial()` 하나입니다. `variant`는 `"LIBERO-Spatial-Pro"`(체크포인트 폴더), `suiteKey`는 `"libero_spatial_no_noops"`(`dataset_statistics.json`의 항목)입니다.

| 필드 | 값 | 설명 |
|---|---|---|
| `views` | 2 | 3인칭 뷰와 손목 뷰 |
| `imageSize` / `patchSize` | 224 / 14 | 뷰와 타워마다 패치 256개, 합계 512개(`NUM_PATCHES`) |
| `vocabSize` | 151,936 | Qwen2.5의 임베딩 행 수. 행동 쿼리 64개는 그 뒤에 붙음 |
| `actionQueries` | 64 | 헤드가 읽는 학습된 쿼리 토큰 |
| `taskRows` | 512 | 헤드가 작업으로 읽는 각 hidden state의 행 `[0, 512)` |
| `chunk` / `actionDim` | 8 / 7 | 청크당 행동 수, 행동당 차원 |
| `proprioDim` | 8 | 로봇 상태 차원 |

| 멤버 | `nBlocks`(실행) | `embedDim` | `headDim` | Q / KV 헤드 | `ffnHiddenDim` | 활성화 |
|---|---|---|---|---|---|---|
| `dino` (DINOv2 ViT-L/14 reg4) | 24 중 23 | 1024 | 64 | 16 / 16 | 4096 | exact GELU |
| `siglip` (SigLIP So400m/14) | 27 중 26 | 1152 | 72 | 16 / 16 | 4304 | exact GELU |
| `language` (Qwen2.5-0.5B) | 24 | 896 | 64 | 14 / 2 | 4864 | SwiGLU |

Prismatic은 각 타워를 끝에서 두 번째 블록에서 읽으므로, 그 블록까지만 만들고 로드합니다.

## vAi 그래프

vAi에서 모델은 노드를 `-`로 연결해 만든 DAG입니다. 자세한 내용은 [노드](../03-usage/node.md)와 [노드그룹](../03-usage/node-group.md)을 참조하세요.

*`V`: 뷰 수(2), `P`: 프롬프트 토큰 수, `N = P + 577`: 시퀀스 행 수, `D`: LLM 폭(896).*

### 모델 구조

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
input("inChunk") - head - output("outActions");                           // [8, 7 D] 0 -> [8, 7]

// 헤드 블록 i는 hidden_states[i + 1]을 읽음
decoder.blocks[i] - taskRows[i] -                  ("task" + n)/head;     // 행 [0, 512)
decoder.blocks[i] - actionRows[i] - "in0"/catAdapter[i];                  // 행 [512 + P - 1, + 64)
proprioProjector -                  "in1"/catAdapter[i] - ("adapter" + n)/head;
```

- **비전**: 호스트가 뷰마다 정규화된 6채널을 나눕니다. 앞 3채널(DINOv2 정규화)은 `dino`로, 뒤 3채널(SigLIP 정규화)은 `siglip`으로 갑니다. 두 타워는 `VisionTower` 그룹입니다. `PatchEmbedding`, DINOv2의 prefix 5행(class 토큰과 레지스터 4개, `TokenEmbedding`), 읽는 블록까지의 `Transformer<Classic>` 블록, prefix 행을 버리는 `Slice`로 구성됩니다. DINOv2의 LayerScale은 로더가 `attn.proj`와 `mlp.fc2`에 접어 넣고, conv bias와 위치 테이블은 패치 투영의 `[256, D]` bias 하나로 합칩니다.
- **시퀀스**: 행 배치는 Prismatic과 같은 `[프롬프트 토큰 0, 패치 512개, 프롬프트 토큰 1 .. P-1, 행동 쿼리 64개, stop]`입니다. `embedding`은 Qwen의 테이블 뒤에 행동 쿼리 64개를 `vocabSize + q` 행으로 붙여 두므로, 쿼리도 일반 토큰 id입니다. `patchCopy`([`IndexCopy`](../06-nodes.md#indexcopy))가 투영된 패치를 1 .. 512행에 씁니다.
- **LLM**: `decoder`는 공용 `Transformer<Default>`(Qwen2.5: RMSNorm, RoPE base 1e6의 GQA, SwiGLU)이며 causal 마스크를 씁니다. `N`행 전체에 대해 한 번 실행하며 생성 단계는 없습니다.
- **행동 헤드**: `ActionHead`는 `LayerNorm -> fc1 -> ReLU -> HeadBlock 24개 -> LayerNorm -> fc2`이며, 입력은 전부 0인 `[8, 7 D]`입니다. 블록 `i`는 LLM의 `hidden_states[i + 1]`(마지막은 final RMSNorm 뒤)을 읽습니다. 앞 512행은 작업(task)으로, 64행과 proprio 토큰은 adapter로 씁니다.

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

공식 블록은 세 묶음의 점수 `[q k_self | q k_adapter | tanh(g) q k_task] / sqrt(Dh)`에 softmax를 한 번 적용합니다. `tanh(g)`는 `k_task`에 곱해지고 RoPE는 선형이므로, 로더가 이를 `k_task`의 가중치와 bias에 접어 넣습니다. 그러면 8 + 65 + 512개 key를 이어 붙인 [`Attention`](../06-nodes.md#attention) 하나(마스크 없음, 자체 RoPE 없음)가 세 묶음 softmax와 정확히 같아집니다.

#### 비표준 RoPE를 Linear + Mul로 표현

헤드의 `apply_rope`는 일반적인 회전이 아닙니다. 테이블은 `cat(freqs, freqs)`의 cos / sin(half-split 배치: 헤드의 채널 `d`는 주파수 `d mod Dh/2`로 회전)인데, `rotate_half`는 이웃끼리 interleaved로 바꿉니다.

```
swap(y)[2j] = -y[2j + 1],   swap(y)[2j + 1] = y[2j]
out = cos[l] * y + sin[l] * swap(y)
```

그래서 한 쌍 `(2j, 2j + 1)`이 서로 다른 두 각도로 섞이고, 채널을 어떻게 permutation해도 [`Rope`](../06-nodes.md#rope) 노드의 half-split 회전이 되지 않습니다. 풀어 쓰면 행별 테이블을 가진 `y`의 선형식이고 `swap`은 부호 있는 permutation `P`이므로 `swap(W x + b) = (P W) x + P b`입니다. `RopedLinear`는 이를 기본 노드만으로 표현합니다.

```cpp
input - lin -  cosTerm - "shift"/sinTerm;   // cosTerm = C * (W x + b)
input - swap -           sinTerm;           // out = S * ((P W) x + P b) + cosTerm
```

로더가 `lin`에 `(W, b)`, `swap`에 `(P W, P b)`, 두 [`EleAffine`](../06-nodes.md#eleaffine)의 scale에 FP32 테이블 `C`, `S` `[L, D]`를 넣습니다. RoPE를 거치는 입력마다 `[D, D]` 투영이 하나씩 더 들어갑니다(값 77M개, FP16으로 약 150 MB).

### 사용하는 노드

모델 전용 노드와 셰이더는 없습니다. [`Linear`](../06-nodes.md#linear), [`TokenEmbedding`](../06-nodes.md#tokenembedding), [`IndexCopy`](../06-nodes.md#indexcopy), [`Concat`](../06-nodes.md#concat), [`Slice`](../06-nodes.md#slice), [`Reshape`](../06-nodes.md#reshape), [`Permute`](../06-nodes.md#permute), [`EleAffine`](../06-nodes.md#eleaffine), [`LayerNorm`](../06-nodes.md#layernorm), [`RmsNorm`](../06-nodes.md#rmsnorm), [`Attention`](../06-nodes.md#attention)과 공용 그룹 `PatchEmbedding`, `Transformer`, `FeedForward`를 씁니다.

### 재현한 공식 코드의 특이점

다음을 그대로 재현했고, 검증에서 각각 확인합니다.

- **행동 행의 off-by-one**: 헤드의 행동 행은 `NUM_PATCHES + NUM_PROMPT_TOKENS = 512 + P - 1`에서 시작합니다. 그래서 쿼리 64개가 아니라 마지막 프롬프트 토큰과 앞쪽 쿼리 63개를 읽습니다. 이 행은 프롬프트 길이에 따라 움직이므로, `P`가 바뀌면 `Net::setPromptLength()`가 그래프를 다시 녹화합니다(forward가 호출합니다).
- **BF16으로 반올림된 DINOv2 통계**: 체크포인트의 `preprocessor_config.json`에는 ImageNet 평균 / 표준편차가 BF16으로 반올림되어 저장되어 있고(`0.484375, 0.455078125, 0.40625` / `0.228515625, 0.2236328125, 0.224609375`), 프로세서는 정확한 ImageNet 값이 아니라 이 값을 씁니다.
- **SigLIP의 exact GELU**: timm 0.9.10의 `vit_so400m_patch14_siglip_224`는 `act_layer`를 지정하지 않고 Prismatic은 `act_layer = None`을 넘기므로, SigLIP의 tanh GELU가 아니라 `nn.GELU`(erf)가 실행됩니다. tanh 형태를 쓰면 SigLIP이 rel L2 7.7e-3만큼 어긋납니다.
- Qwen2.5에는 **BOS가 없고**, 작업 문장은 소문자로 바꿔 Qwen의 chat template 안에 넣습니다. LLM 시퀀스는 placeholder 64개(id 1)와 stop id 2로 끝납니다.

## 전처리

[`processing.h`](../../../models/experimental/vla_adapter/processing.h)는 `get_vla_action`과 `run_libero_eval.process_action`을 옮긴 것입니다.

- **뷰**: `center_crop_image`(가운데 0.9 면적을 TF `crop_and_resize`로 다시 224로, bilinear, float 연산 순서는 TF와 같고 floating-point contraction은 끔), 그다음 to_tensor와 두 정규화를 6채널로 쌓습니다. 픽셀은 공식 코드와 비트 단위로 같습니다.
- **프롬프트**: Qwen chat template 안의 `"What action should the robot take to {task.lower()}?"`.
- **상태**: q01 / q99로 `[-1, 1]` 정규화 후 clip. **행동**: 그 역변환(그리퍼는 그대로 통과), 이어서 환경의 그리퍼 변환.

!!! warning "224 x 224 뷰만 검증됨"
    공식 클라이언트는 정책에 넣기 전에 JPEG 왕복과 TF lanczos3로 뷰를 224로 리사이즈합니다(`resize_image_for_policy`). 이 구현은 그 과정을 재현하지 않습니다. 224 x 224 뷰(LIBERO의 뷰가 그렇습니다)는 그대로 들어가고, 다른 크기의 뷰는 Pillow 방식의 Lanczos로 리사이즈합니다. 이는 클라이언트의 리사이즈와 비슷하지만 같지 않습니다(held-out 256 x 256 입력에서 정규화 픽셀은 최대 0.33, 청크는 1.9e-2 차이). 공식 정책과 같은 결과가 필요하면 224 x 224 뷰를 넣으세요.

## 체크포인트

```
data/
├── ckpts/vla_adapter/openhelix/LIBERO-Spatial-Pro/
│   ├── model.safetensors               Prismatic VLM, 공개된 그대로(BF16)
│   ├── action_head.safetensors         action_head--checkpoint.pt에서 변환
│   ├── proprio_projector.safetensors   proprio_projector--checkpoint.pt에서 변환
│   ├── config.json
│   └── dataset_statistics.json         suite의 q01 / q99
├── tokenizers/vla_adapter/
│   └── tokenizer.json                  같은 저장소의 Qwen2.5 토크나이저
└── images/
    ├── cam_high.jpg                    데모 입력(3인칭)
    └── cam_left_wrist.jpg              데모 입력(손목)
```

[`prepare-assets.py`](../../../models/experimental/vla_adapter/prepare-assets.py)는 저장소의 파일(약 2.9 GB)을 심링크 없이 실제 파일로 내려받고 [`openhelix-weights-convertor.py`](../../../models/experimental/vla_adapter/openhelix-weights-convertor.py)를 실행합니다. 변환기는 두 `.pt` 헤드(DDP pickle, `weights_only=True`로 엶)를 BF16 값 그대로 safetensors로 바꿉니다. Linux, Windows, macOS에서 똑같이 동작합니다. `data/`는 git이 무시하므로 가중치가 커밋될 일은 없습니다.

```bash
pip install torch safetensors "huggingface_hub>=0.23"   # torch는 CPU 빌드로 충분
python models/experimental/vla_adapter/prepare-assets.py
# 다른 위치: --data <dir>, 그리고 데모도 --data <dir>로 실행
```

### 가중치 로드

```cpp
#include "net.h"
#include "openhelix-weights.h"

loadWeights<"openhelix">(net);   // data/ckpts/vla_adapter/openhelix/<variant>/
// 임의의 폴더에서:
va::openhelix::loadWeights(net, vai::Checkpoint(dir));
```

## 실행

### 빌드와 실행

Release로 빌드합니다(Windows에서는 `--config Release`). 데모는 Release 빌드에서만 검증했습니다.

**Linux** (GCC 14 이상):

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target demo-vla_adapter
./build/bin/demo-vla_adapter
```

**Windows** (Visual Studio 2022, PowerShell. Ninja와 MSVC가 경로에 있도록 Developer PowerShell에서 실행):

```powershell
cmake -S . -B build -G "Ninja Multi-Config"
cmake --build build --config Release --target demo-vla_adapter
.\build\bin\Release\demo-vla_adapter.exe
```

**macOS** (아래 검증을 실행한 Mesa KosmicKrisp):

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target demo-vla_adapter
# KosmicKrisp: Vulkan 로더가 그 ICD를 쓰게 지정(Homebrew 설치 경로)
VK_ICD_FILENAMES=/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json ./build-release/bin/demo-vla_adapter
```

### demo-vla_adapter

두 뷰로 정책 한 스텝을 실행하고, 스텝(뷰에서 청크까지)의 평균 시간, 최대 상주 메모리, 8 x 7 행동 청크를 출력합니다.

```
demo-vla_adapter [--fp32] [--verify dir] [--repeats n] [--data dir]
                 [--perturb rope|gate|layer|layerscale|encoder] [--task text] [image wrist_image]
```

| 인자 | 기본값 | 설명 |
|---|---|---|
| `--fp32` | 꺼짐 (FP16) | 가중치와 활성값을 FP32로 |
| `--verify <dir>` | 꺼짐 | 모든 단계를 `<dir>`의 기준 출력과 비교, [검증](#검증) 참조 |
| `--repeats <n>` | 5 | 워밍업 1회 뒤 시간을 재는 실행 횟수 |
| `--data <dir>` | 저장소의 `data/` | `ckpts/`, `tokenizers/`, `images/`가 있는 데이터 루트 |
| `--perturb <fault>` | 꺼짐 | `--verify`가 잡아내는지 보기 위한 의도적 결함 |
| `--task <text>` | LIBERO-Spatial 샘플 작업 | 작업 지시 |
| `image wrist_image` | `data/images/cam_high.jpg`, `cam_left_wrist.jpg` | 두 뷰. 정확한 결과에는 224 x 224 |

상태는 공식 샘플 관측의 값입니다. `--verify`를 쓰면 뷰, 작업, 상태를 기준 출력 폴더에서 읽습니다.

### NVIDIA RTX 2070 (Turing, 8 GB)

Turing은 FP16은 지원하지만 BF16은 지원하지 않으므로 FP16(기본값)으로 실행합니다. BF16 체크포인트는 로드할 때 FP16으로 바뀌고, FP16은 FP32 기준 출력과 비교해 검증했습니다(아래). FP16의 GPU 상주 메모리 추정치는 약 3 GB입니다. 가중치 2.7 GiB(사용하는 파라미터 1.39B와 RoPE swap 사본), FP32 RoPE 테이블 97 MiB, 활성값 수십 MB입니다. FP32는 약 두 배가 필요하며 검증용입니다. 이 수치는 계산값이며 실제 카드에서 측정하지 않았고, NVIDIA에서의 스텝 지연도 아직 측정하지 않았습니다.

## 검증

[`openhelix-reference.py`](../../../models/experimental/vla_adapter/openhelix-reference.py)는 공식 코드(`prismatic/extern/hf`, `get_vla_action` 그대로)를 CPU에서 FP32로, 정책의 BF16 cast를 끈 채 실행하고 모든 단계를 폴더에 저장합니다. `--verify`는 이 출력과 단계별로, forward 순서대로 비교하므로 처음 red가 되는 단계가 틀린 부분을 가리킵니다. 하나라도 실패하면 종료 코드가 1입니다. 두 정밀도 모두 실행하세요. FP32는 수식이 같다는 것을, FP16은 배포 정밀도가 한도 안에 있다는 것을 보여 줍니다.

```bash
git clone https://github.com/OpenHelix-Team/VLA-Adapter
pip install torch==2.2.0 torchvision==0.17.0 timm==0.9.10 transformers==4.40.1 tokenizers==0.19.1 \
            numpy==1.26.4 tensorflow==2.15.0 safetensors pillow json-numpy requests msgpack msgpack-numpy
python models/experimental/vla_adapter/openhelix-reference.py --vla-adapter VLA-Adapter --out data/verify/vla_adapter
python models/experimental/vla_adapter/openhelix-reference.py --vla-adapter VLA-Adapter --out data/verify/vla_adapter --block-test

./build/bin/demo-vla_adapter --verify data/verify/vla_adapter          # FP16
./build/bin/demo-vla_adapter --verify data/verify/vla_adapter --fp32   # FP32
```

`--images A B --state ... --task ...`로 다른 입력의 기준 출력을 만들 수 있습니다. `test-vla_adapter [--fp32] DIR`는 무작위 가중치([`random-net-reference.py`](../../../models/experimental/vla_adapter/random-net-reference.py)가 생성)로 네트워크 전체를 세 가지 프롬프트 길이에서 공식 클래스와 비교합니다. 학습된 값과 동떨어진 LayerScale, 레지스터, 헤드 게이트까지 확인합니다.

비교 항목과 한도는 [`verify.h`](../../../models/experimental/vla_adapter/verify.h)에 있습니다. Apple M3 Pro(Mesa KosmicKrisp)에서 공식 LIBERO-Spatial 샘플 관측(P = 56, N = 633)으로 잰 결과입니다.

| 항목 | 한도 FP32 / FP16 | FP32 | FP16 |
|---|---|---|---|
| 프롬프트 id, LLM id, 헤드 행 배치 | 일치 | 일치 | 일치 |
| 픽셀(6채널 x 뷰 2개), 최대 차이 | 1e-5 | 0 | 0 |
| 정규화 상태, 역정규화 행동과 환경 행동, 최대 차이 | 1e-6 | 1.2e-7 | 1.2e-7 |
| 헤드 블록 단독, 무작위 가중치, rel L2 | 3e-6 / 2.5e-3 | 5.7e-7 | 4.6e-4 |
| DINOv2 블록 22 / SigLIP 블록 25, rel L2 | 5e-5 / 2e-2 | 1.0e-5 / 5.8e-6 | 3.2e-3 / 3.4e-3 |
| projector, rel L2 | 3e-5 / 1.5e-2 | 5.1e-6 | 2.5e-3 |
| LLM 입력과 hidden state 1 / 12 / 23 / 24, rel L2 | 3e-5 / 1.5e-2 | ≤ 6.5e-6 | ≤ 2.7e-3 |
| 헤드 x0, 블록 0 / 1 / 22, rel L2 | 1e-5 / 2.5e-3 | ≤ 1.9e-6 | ≤ 4.6e-4 |
| 헤드 블록 11, rel L2 | 2e-5 / 2e-2 | 3.8e-6 | 3.4e-3 |
| 정규화 청크 `[8, 7]`, 최대 차이 | 5e-5 / 2e-2 | 2.0e-6 | 6.7e-4 |
| 반복 실행 | 비트 동일 | 예 | 예 |

224 x 224 held-out 입력 3개(분포 밖 뷰와 clip되는 상태, 대문자가 섞인 작업, 좌우 반전하고 뒤바꾼 뷰)도 통과하며, 청크 차이는 FP32 1.4e-5, FP16 1.05e-2 이내입니다. 참고로 공식 BF16 배포 경로 자체가 샘플에서 FP32 기준과 최대 2.5e-2 다릅니다. `--perturb`의 각 결함은 그 결함이 있는 단계에서 실패합니다. 같은 FP16 검증은 Linux(GCC 14 빌드, CPU에서 도는 Mesa lavapipe, 청크 5.4e-4)에서도 통과해, 다른 드라이버에서도 확인했습니다.
