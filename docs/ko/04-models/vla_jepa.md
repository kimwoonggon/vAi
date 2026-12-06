# VLA-JEPA

VLA-JEPA는 비전-언어-행동(VLA) 모델입니다. Qwen3-VL-2B가 카메라 뷰 두 장과 작업 지시문을 읽고, 마지막 디코더 블록이 `<|embodied_action|>` 토큰 32개 위치에서 낸 출력이 GR00T 계열 flow-matching DiT-B 액션 헤드의 조건이 됩니다.
액션 헤드는 노이즈에서 시작해 속도장을 Euler 4스텝으로 적분하고, 7차원(xyz, rpy, 그리퍼) 액션 7개로 된 청크 하나를 돌려줍니다.
학습 때는 V-JEPA 2 월드 모델이 액션 토큰으로 미래 비디오 잠재값을 예측하지만, 추론에는 쓰이지 않습니다.

지원 체크포인트는 LeRobot의 LIBERO 정책입니다. 구현은 실험 단계입니다(`models/experimental/vla_jepa/`).

**참고**: [체크포인트(`lerobot/VLA-JEPA-LIBERO`)](https://huggingface.co/lerobot/VLA-JEPA-LIBERO), [원본 저장소](https://github.com/ginwind/VLA-JEPA), [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)(토크나이저).
체크포인트와 토크나이저의 라이선스는 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)입니다.

## 입력과 출력

| | 형태 | 설명 |
|---|---|---|
| 카메라 뷰 | 이미지 2장, 크기 무관 | `observation.images.image`, `observation.images.image2`. 224 x 224로 줄인 뒤 Qwen3-VL 프로세서처럼 256 x 256으로 바꿈 |
| 작업 | 텍스트 | LeRobot 프롬프트 템플릿에 들어감, [전처리](#전처리) 참조 |
| 상태 | `[8]` | 로봇 상태. 체크포인트의 평균/표준편차로 정규화 |
| 노이즈 | `[7, 7]` | flow의 시작점. 데모는 시드로 샘플링 |
| 액션 청크 | `[7, 7]` | 정규화된 값을 후처리해 로봇 액션으로 바꿈: clip, min/max 역정규화, 그리퍼는 -1(닫힘) / +1(열림) |

## 설정

```cpp
namespace jepa = model::experimental::vla_jepa;

constexpr auto modelCfg = jepa::ModelConfig::libero();

jepa::Net net({
    .wDefaultDtype = Dtype::Fp16,
    .oDefaultDtype = Dtype::Fp16,
}, modelCfg);
```

### NeuralNetConfig

기본은 FP16 가중치와 활성값입니다. 정규화 계수, step table, 속도 출력(`velocityHead`)은 FP32로 유지합니다.
전부 FP32(데모의 `--fp32`)는 레퍼런스 정확도 모드입니다. BF16은 쓰지 않으므로 BF16을 지원하지 않는 GPU(예: NVIDIA Turing)에서도 돌아갑니다.
자세한 내용은 [vAi 사용하기 > NeuralNet](../03-usage/neural-net.md)을 참조하세요.

### ModelConfig

프리셋은 `ModelConfig::libero()` 하나입니다. `variant`(`"LIBERO"`)가 체크포인트 폴더 이름이기도 합니다.

| 필드 | 값 | 설명 |
|---|---|---|
| `vision` | 24블록, 폭 1024, 헤드 16 | Qwen3-VL-2B의 ViT, 2D RoPE, 패치 16, 2 x 2 병합 |
| `language` | 28블록, 폭 2048, Q 16 / KV 8 헤드, 헤드 128 | Qwen3-VL-2B의 디코더, QK norm, SwiGLU, interleaved MRoPE |
| `action` | 16블록, 폭 768, 헤드 12 | DiT-B. 짝수 블록은 조건에 cross-attention, 홀수 블록은 self-attention |
| `deepstack` | `{5, 11, 17}` | 디코더 블록 0, 1, 2에 더해지는 탭을 내는 비전 블록 |
| `cameras` | 2 | 관측 하나의 뷰 수 |
| `imageSize` / `visionSize` | 224 / 256 | LeRobot의 리사이즈, 그다음 Qwen3-VL의 `smart_resize` |
| `condTokens` | 32 | DiT의 조건이 되는 `<|embodied_action|>` 행 |
| `stateDim` / `actionDim` / `actionChunk` | 8 / 7 / 7 | 상태 크기, 액션 크기, 청크당 액션 수 |

`tokensPerImage()`는 `(256 / 32)^2 = 64`이므로 두 뷰가 프롬프트 토큰 128개를 차지합니다.

### RuntimeConfig

| 필드 | 기본값 | 설명 |
|---|---|---|
| `maxTokens` | 512 | 버퍼가 담는 프롬프트 토큰 수(이미지와 텍스트) |
| `denoiseSteps` | 4 | Euler 스텝 수(`num_inference_timesteps`) |

## vAi 그래프

*`D`: 디코더 폭(2048), `Da`: DiT 폭(768), `T`: 프롬프트 토큰 수.*

### 모델 아키텍처

```cpp
// prefill
input("inTokenIds") - embedding -     "in0"/imageCopy;   // [T] -> [T, D]
input("inImages")   - visionEncoder - "in1"/imageCopy;   // [2, 3, 256, 256] -> [128, D], deep0..2 포함
imageCopy - decoder - condRows;                          // [T, D] -> [32, D]
condRows - crossKv[j];                                   // cross 블록 j의 K, V. denoise 스텝들이 재사용
input("inState") - stateEncoder - "in0"/catPrefix;       // [1, 8] -> [1, Da]
input("inFutureIds") - futureTokens - "in1"/catPrefix;   // DiT의 학습된 쿼리 32개 -> [33, Da]

// denoise 한 스텝
input("inPrefix") -                  "in0"/catSequence;
input("inActions") - actionEncoder - "in1"/catSequence;  // [7, 7] -> [7, Da]
catSequence - actionDiT - actionRows - actionDecoder - velocityHead - output("outActions");
input("inActions") - "residual"/velocityHead;            // x + v / 4
stepTable - ditCond / timeBias / positions;              // 호스트가 만든 표에서 이번 스텝의 행
```

- **`visionEncoder`**: GR00T N1.7의 Qwen3-VL 비전 타워(`models/experimental/gr00t17/groups/vision-encoder.h`)를 DeepStack 머저, `InterpPosEmbed` 노드와 함께 그대로 씁니다.
- **`imageCopy`**([`IndexCopy`](../06-nodes.md#indexcopy))가 토큰 임베딩의 `<|image_pad|>` 행에 이미지 토큰을 덮어씁니다.
- **`decoder`**([`groups/decoder.h`](../../../models/experimental/vla_jepa/groups/decoder.h)): causal `TransformerBlock` 28개이고, MRoPE 위치는 호스트가 토큰마다 씁니다. 블록 0, 1, 2 뒤에서 `IndexCopy`(accumulate)가 이미지 행에 DeepStack 탭을 더합니다. VLA-JEPA는 마지막 블록의 출력을 최종 RMSNorm 전에 읽으므로 그 norm은 실행하지 않습니다.
- **`condRows`**([`Slice`](../06-nodes.md#slice))가 `<|embodied_action|>` 32행을 잘라냅니다. 템플릿상 이 행들은 끝에서 6토큰 앞에 있으므로 시작은 `-38`입니다. `prefill()`이 프롬프트를 확인하고 어긋나면 예외를 던집니다.
- **`actionDiT`**, **`actionEncoder`**, **`crossKv`**: GR00T N1.7의 DiT 그룹(`models/experimental/gr00t17/groups/`)입니다. AdaLayerNorm은 블록마다 `(1 + scale, shift)`를 step table에서 받습니다.
- **`stepTable`**([`CyclicTableReader`](../06-nodes.md#cyclictablereader)): 스텝마다 t가 고정(1000 버킷 중 0, 250, 500, 750)이므로 t에만 의존하는 계산(타임스텝 MLP, AdaLN 변조, 액션 인코더의 시간 절반, 위치 행)은 로드할 때 호스트에서 한 번 계산합니다.

`prefill(images, promptTokenIds, state)`는 관측마다 한 번 뷰와 프롬프트를 처리합니다. `decode(&actions)`는 노이즈 위에서 Euler 4스텝을 제자리로 실행합니다. `rewind()`와 `denoise()`로 한 스텝씩 실행할 수도 있습니다.

### 모델 전용 노드

없습니다. 제공 노드와 GR00T N1.7의 그룹, `InterpPosEmbed` 노드를 쓰므로 데모는 `experimental-gr00t17-shaders`에 의존합니다. 선택적 Vulkan 확장은 필요하지 않습니다.

### 사용 노드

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

## 전처리

[`processing.h`](../../../models/experimental/vla_jepa/processing.h)는 LeRobot의 전처리기와 후처리기를 옮긴 것입니다.

1. **뷰**: 픽셀을 `[0, 1]`로, area 리사이즈로 224 x 224(`F.interpolate(mode="area")`), Qwen3-VL의 `smart_resize`로 256 x 256(torchvision처럼 antialias bicubic), 그다음 `(x - 0.5) / 0.5`.
2. **프롬프트**: Qwen3-VL 채팅 템플릿의 user 턴 하나. 이미지가 먼저 오고 답변이 열린 상태로 끝납니다.
   `Your task is {task}. Infer the temporal dynamics from frames {3 x 8 <|action_k|>} and produce the corresponding policy actions {32 x <|embodied_action|>}.`
   추가 토큰은 id(151669부터)로 직접 넣으므로 Qwen3-VL 원본 `tokenizer.json`으로 충분합니다. `<|image_pad|>`는 각각 64개로 늘립니다.
3. **상태**: `(x - mean) / (std + 1e-8)`.
4. **액션**: `[-1, 1]`로 clip, 그리퍼를 0.5 기준으로 스냅, min/max 역정규화, 그리퍼를 `1 - 2 * (a > 0.5)`로.

## 에셋

```
data/
├── ckpts/vla_jepa/lerobot/LIBERO/        ModelConfig::variant
│   ├── model.safetensors                  6.2 GB, BF16
│   └── policy_preprocessor_step_3_normalizer_processor.safetensors
├── tokenizers/qwen3vl/
│   └── tokenizer.json
└── images/
    ├── cam_high.jpg                       데모 입력(저장소에 포함)
    └── cam_left_wrist.jpg
```

[`prepare-assets.py`](../../../models/experimental/vla_jepa/prepare-assets.py)가 Hugging Face(공개, 로그인 불필요)에서 이 구조로 파일을 받습니다. 심볼릭 링크가 아닌 실제 파일로 받고, 리비전은 포트를 검증한 것으로 고정되어 있습니다. Linux, Windows, macOS에서 똑같이 동작합니다.

```bash
pip install "huggingface_hub>=0.23"
python models/experimental/vla_jepa/prepare-assets.py                       # 저장소의 data/로
python models/experimental/vla_jepa/prepare-assets.py --data D:/vai-data    # 다른 곳으로. 데모에도 같은 --data를 줍니다
```

체크포인트는 변환 없이 그대로 씁니다. 월드 모델과 Qwen의 LM 헤드도 들어 있지만 로더는 읽지 않습니다.
`data/`는 이름을 지정한 작은 파일 몇 개를 빼고 git에서 무시되므로 체크포인트와 토크나이저가 커밋될 일은 없습니다.

### 가중치 로딩

[`lerobot-weights.h`](../../../models/experimental/vla_jepa/lerobot-weights.h)가 체크포인트를 그래프에 매핑합니다. 폴더의 `*.safetensors`를 모두 열기 때문에 정규화 통계도 함께 찾습니다. 다른 `.safetensors` 파일은 두지 마세요.

```cpp
loadWeights<"lerobot">(net);   // VAI_DATA_DIR "/ckpts/vla_jepa/lerobot/LIBERO"

// 다른 폴더에서
const vai::Checkpoint ckpt(dir);
jepa::lerobot::loadWeights(net, ckpt);
const jepa::Normalizer normalizer = jepa::Normalizer::load(ckpt);
```

## 실행

`Release`로 빌드하세요. Debug 빌드에서는 호스트 전처리와 가중치 변환이 느립니다.

### Linux

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target demo-vla_jepa test-vla_jepa-blocks
./build/bin/demo-vla_jepa
```

GCC 14(CI와 같음), Vulkan 로더와 헤더(`libvulkan-dev`), 최신 `glslc`(Vulkan SDK의 것)가 필요합니다. 배포판에 들어 있는 오래된 `glslc`는 vAi의 cooperative-matrix 셰이더 일부를 최적화하다 실패할 수 있습니다.

### Windows (PowerShell, Visual Studio 2022)

Vulkan SDK를 설치하고(`VULKAN_SDK` 설정) *Developer PowerShell for VS 2022*에서 실행합니다.

```powershell
cmake -S . -B build -G "Ninja Multi-Config"
cmake --build build --config Release --target demo-vla_jepa test-vla_jepa-blocks
.\build\bin\Release\demo-vla_jepa.exe
python models\experimental\vla_jepa\prepare-assets.py   # 처음 실행하기 전에
```

### macOS

```bash
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --target demo-vla_jepa test-vla_jepa-blocks
VK_ICD_FILENAMES=/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json ./build-release/bin/demo-vla_jepa
```

`VK_ICD_FILENAMES`는 Mesa의 KosmicKrisp 드라이버(Homebrew `mesa`)를 고릅니다. 경로는 Homebrew 설치 위치에 따라 다릅니다. 빼면 기본 ICD를 씁니다.

### demo-vla_jepa

관측 하나(뷰 두 장, 작업, 고정된 예시 상태, 시드 0의 노이즈)를 실행해 prefill과 denoise 4스텝 시간을 재고, 정규화된 액션 청크와 로봇 액션 청크를 출력합니다.

```
demo-vla_jepa [--fp32] [--verify dir] [--profile] [--repeats n] [--task text] [--data dir] [--dump file] [image image2]
```

| 인자 | 기본값 | 설명 |
|---|---|---|
| `--fp32` | 꺼짐 (FP16) | 가중치와 활성값을 FP32로 실행 |
| `--verify <dir>` | 꺼짐 | 모든 단계를 레퍼런스 폴더와 비교, [검증](#검증) 참조. 이미지, 작업, 상태, 노이즈는 폴더에서 읽음 |
| `--profile` | 꺼짐 | prefill 한 번과 decode 한 번의 커널별 GPU 시간 |
| `--repeats <n>` | 5 | 시간을 재는 실행 횟수 |
| `--task <text>` | `put the bowl on the plate` | 지시문 |
| `--data <dir>` | 저장소의 `data/` | 체크포인트, 토크나이저, 기본 이미지를 읽을 데이터 루트 |
| `--dump <file>` | 꺼짐 | 정규화된 청크를 FP32 바이트로 저장(재실행 비교용) |
| `image image2` | `data/images/cam_high.jpg`, `cam_left_wrist.jpg` | 두 뷰 |

기본 데이터 루트는 configure 때 절대 경로로 고정되는 저장소의 `data/`(`VAI_DATA_DIR`)이므로 어느 작업 폴더에서 실행해도 됩니다. 실행 파일이나 에셋을 옮기면 `--data`를 쓰세요.

### NVIDIA RTX 2070 (Turing, 8 GB)

기본 FP16 모드를 쓰세요. Turing에는 BF16이 없고, 여기서는 필요하지도 않습니다.
그래프가 읽는 가중치는 22.8억 파라미터, FP16으로 4.25 GiB입니다. 230토큰 안팎 프롬프트의 활성값과 작업 공간을 더하면 VRAM 약 5 GB로 추정되며 8 GB에 들어갑니다. FP32(`--fp32`, 가중치 약 8.5 GiB)는 들어가지 않습니다.
로더는 BF16 체크포인트를 텐서 단위로 호스트에서 변환하므로 호스트 RAM은 체크포인트 크기보다 훨씬 적게 듭니다.
**이 수치는 추정이며 RTX 2070에서는 아직 측정하지 않았습니다.** 이 GPU에서 `--verify`는 FP16으로 실행하고, FP32 확인은 랜덤 가중치의 작은 블록으로 도는 블록 테스트를 쓰세요.

## 검증

[`lerobot-reference.py`](../../../models/experimental/vla_jepa/lerobot-reference.py)는 LeRobot의 정책, 전처리기, 후처리기, 샘플러를 그대로 CPU에서 FP32로(BF16 autocast 끔) 실행하고, 입력과 단계별 출력을 폴더에 저장합니다. `--verify`가 vAi를 이 출력과 비교하며, 어긋나면 종료 코드가 1입니다.
[`block-test-reference.py`](../../../models/experimental/vla_jepa/block-test-reference.py)와 `test-vla_jepa-blocks`는 cross-attention DiT 블록, self-attention DiT 블록, Qwen3-VL 디코더 블록 하나씩(FP32와 FP16), 그리고 호스트 step table을 랜덤 가중치의 PyTorch와 비교합니다.

```bash
pip install "lerobot[vla_jepa]"   # LeRobot >= 0.7.1
python models/experimental/vla_jepa/lerobot-reference.py --out vla_jepa-reference
python models/experimental/vla_jepa/block-test-reference.py --out vla_jepa-blocks

./build/bin/demo-vla_jepa --verify vla_jepa-reference           # FP16
./build/bin/demo-vla_jepa --verify vla_jepa-reference --fp32    # FP32
./build/bin/test-vla_jepa-blocks vla_jepa-blocks
```

비교 항목과 허용 오차는 [`verify.h`](../../../models/experimental/vla_jepa/verify.h)에 있습니다.
Apple M3 Pro(Mesa KosmicKrisp 26.3.1)에서 측정했습니다. 세트 A: `cam_high.jpg` + `cam_left_wrist.jpg`, 221토큰. 세트 B: 다른 뷰 쌍과 더 긴 작업, 234토큰. Held-out: 추가 세트 4개(특이한 이미지 크기, 흑백, 긴 작업)의 최댓값.

| 항목 | 허용 오차 FP32 / FP16 | FP32 A / B | FP16 A / B | FP16 held-out(최대) |
|---|---|---|---|---|
| 픽셀, 최대 차이 | 1e-5 / 1e-5 | 4.8e-7 / 4.8e-7 | 4.8e-7 / 4.8e-7 | |
| 프롬프트 id | 일치 | 일치 | 일치 | 일치 |
| 이미지 토큰, 상대 L2 | 1e-4 / 2e-2 | 4.2e-6 / 4.3e-6 | 1.9e-3 / 2.0e-3 | |
| 디코더 블록 13, 상대 L2 | 1e-4 / 5e-2 | 3.5e-7 / 3.8e-7 | 1.1e-3 / 1.1e-3 | |
| 조건 토큰, 상대 L2 | 1e-4 / 5e-2 | 5.2e-6 / 5.0e-6 | 2.4e-2 / 2.3e-2 | 2.5e-2 |
| 4스텝 후 액션, 상대 L2 | 1e-4 / 5e-2 | ≤ 3.0e-6 | ≤ 4.3e-3 | 1.3e-2 |
| 정규화 액션, 최대 차이 | 5e-4 / 5e-2 | 1.6e-6 / 5.6e-7 | 1.7e-3 / 1.3e-3 | |
| 로봇 액션, 최대 차이 | 5e-4 / 5e-2 | 1.0e-6 / 4.0e-7 | 8.8e-4 / 1.2e-3 | 2.2e-3 |
| 그리퍼(열림 / 닫힘) | 일치 | 일치 | 일치 | 일치 |

블록 테스트(랜덤 가중치): step table 상대 오차 4.5e-8, DiT cross / self 블록과 디코더 블록의 상대 L2는 FP32에서 1.3e-6 이하, FP16에서 1.1e-3 이하입니다. 반복 실행 결과는 비트 단위로 같습니다.

FP16의 가장 큰 오차는 디코더 28블록에 걸쳐 쌓인 조건 토큰에서 나오고, 액션에는 1e-3 정도로만 전해집니다. 비교하자면 LeRobot 자체의 BF16 배포 경로가 vAi의 FP16보다 FP32 계산에서 더 멀리 있습니다(조건 토큰 5.9e-2).

M3 Pro와 KosmicKrisp에서 청크 하나에 FP16 기준 prefill 약 1.8초, denoise 약 0.2초가 걸립니다.
