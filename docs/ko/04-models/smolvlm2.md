# SmolVLM2

SmolVLM2(HuggingFace)는 소형 비전-언어 모델입니다. SigLIP 비전 타워가 이미지의 512 x 512 뷰를 하나씩 읽고,
커넥터가 4 x 4 패치를 이미지 토큰 하나로 묶어(pixel shuffle) 뷰마다 64개를 만들며, Llama 디코더가 이미지 토큰이 들어간 프롬프트로 텍스트를 생성합니다.

지원 크기는 256M, 500M입니다. 구현은 실험 단계입니다(`models/experimental/smolvlm2/`).
이미지 입력만 지원합니다. 체크포인트는 비디오도 받지만, 비디오 입력은 구현되어 있지 않습니다.

**참고**: [논문](https://arxiv.org/abs/2504.05299), 모델 카드와 체크포인트:
[256M](https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct),
[500M](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)

## 구성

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

기본값에서 가중치는 `wDefaultDtype`(FP16), norm 계수는 FP32, 활성값은 `oDefaultDtype`(FP16)입니다.
데모의 기본 설정처럼 FP32로 실행하려면 `wDefaultDtype`, `oDefaultDtype`, `RuntimeConfig::kvCacheDtype`을 `Dtype::Fp32`로 지정합니다.
자세한 내용은 [vAi 사용법 > NeuralNet](../03-usage/neural-net.md)을 참조하세요.

### ModelConfig

`ModelConfig::get(variant)`가 크기별 구성을 반환합니다. `variant`는 체크포인트 폴더 이름이기도 합니다.

| `variant` | 디코더 블록 | `embedDim` | Q 헤드 | K/V 헤드 | `ffnHiddenDim` |
|---|---:|---:|---:|---:|---:|
| `256M` | 30 | 576 | 9 | 3 | 1536 |
| `500M` | 32 | 960 | 15 | 5 | 2560 |

나머지는 두 크기가 같습니다.

| 필드 | 값 | 설명 |
|---|---|---|
| `visionTrf` | SigLIP base/16, 입력 512 | 12블록, 폭 768, 뷰마다 32 x 32 패치 |
| `downsample` | 4 | 이미지 토큰 하나가 덮는 한 변의 패치 수 |
| `vocabSize` | 49280 | 어휘 크기 |
| `maxTrainedContext` | 8192 | 학습 컨텍스트 길이 |
| `imageTokenId` | 49190 | `<image>`, 프롬프트의 이미지 토큰마다 하나 |

`tokensPerView()`는 뷰 하나가 만드는 이미지 토큰 수입니다(`32 * 32 / (4 * 4) = 64`).

### RuntimeConfig

| 필드 | 기본값 | 설명 |
|---|---|---|
| `kvCacheDtype` | `Fp16` | KV 캐시 dtype |
| `maxRuntimeContext` | `uint32_t(-1)` | KV 캐시 토큰 수, 학습 컨텍스트로 제한 |

## vAi 그래프

vAi에서 모델은 노드를 `-`로 연결한 DAG입니다. 자세한 내용은 [vAi 사용법 > Node](../03-usage/node.md)와 [NodeGroup](../03-usage/node-group.md)을 참조하세요.

*`Dv`: 비전 폭(768), `D`: 디코더 폭(`embedDim`), `T_text`: forward 하나의 텍스트 토큰 수.*

### 모델 구조

```cpp
input("inImage")  - patchEmbed - encoder - connector - "in0"/catTokens;   // [3, 512, 512] -> [1024, Dv] -> [1024, Dv] -> [64, D]
input("inTokenIds")                      - embedding - "in1"/catTokens;   // [T_text] -> [T_text, D]
catTokens - decoder - lmHead - topkSampling - output("nextTokenId");
```

`catTokens`([`Concat`](../06-nodes.md#concat))는 뷰의 이미지 토큰을 텍스트 앞에 둡니다. `allowPartialInputs`가 켜져 있어, 뷰가 없는 forward에서는 `in1`만 받고 비전 쪽 노드는 실행하지 않습니다.
`lmHead`는 `embedding`과 가중치를 공유하지 않고 자체 가중치를 씁니다.

`encoder`와 `decoder`는 공통 그룹 [`Transformer`](../../../vai/groups/transformer.h)입니다.

- **`encoder`**: `Transformer<Classic>`입니다. `LayerNorm`과 GELU(tanh 근사) `FeedForward`를 쓰고, KV 캐시와 마스크 없이 뷰 하나의 패치끼리만 어텐션합니다.
- **`decoder`**: Llama 스택인 `Transformer<Default>`입니다. `RmsNorm`, RoPE(base 100,000)를 쓰는 GQA 어텐션, SwiGLU `GatedFeedForward`로 이루어지며, KV 캐시와 causal mask를 둡니다.

### Prefill과 decode

`prefill(views, promptTokenIds, &nextTokenId)`는 `[3, 512, 512]` 텐서인 뷰들과 프롬프트 전체를 받습니다. 프롬프트에는 뷰가 들어갈 자리마다 `imageTokenId`가 64개씩 이어져 있습니다.
이 구간은 자리만 표시하며, 커넥터가 만든 이미지 토큰이 그 자리에 들어갑니다. 디코더는 전체가 causal이므로, 프롬프트를 다음 조각으로 나눠 조각마다 forward를 한 번씩 실행합니다.

1. 첫 뷰 앞의 텍스트
2. 각 뷰와 다음 뷰 전까지의 텍스트. 마지막 뷰에는 프롬프트의 나머지가 모두 붙습니다.

토큰은 마지막 forward만 냅니다. 나머지 forward는 디코더의 게이트를 닫아 마지막 블록의 FFN, 최종 norm, LM head, 샘플링을 건너뜁니다.
뷰가 없으면 프롬프트 전체를 forward 한 번으로 처리합니다.

`prefill()`은 이미지 토큰 구간을 찾기 위해 호스트에서 토큰 ID를 읽으므로, 뷰가 있으면 `promptTokenIds`에 호스트 데이터가 있어야 합니다.
프롬프트가 비었거나 이미지로 끝나거나, 구간 수가 뷰 수와 다르거나, 구간 길이가 64토큰이 아니면 `std::invalid_argument`를 던집니다.
캐시에 이미 있는 토큰까지 합쳐 `maxRuntimeContext`를 넘으면 `prefill()`과 `decode()` 모두 실행 전에 `std::length_error`를 던집니다.

`decode(&nextTokenId)`는 직전 토큰을 넣고 그 값을 다음 토큰으로 바꿉니다. 새 프롬프트를 시작하기 전에는 `resetCache()`를 호출합니다.

### NodeGroup

#### PatchEmbedding

공통 그룹 [`PatchEmbedding`](../../../vai/groups/patch-embedding.h)입니다. 뷰를 16 x 16 패치로 잘라, 패치마다 한 행으로 편 뒤 `Linear` 하나로 투영합니다.

```cpp
splitRows - splitCols - perPatches - mergePatches - project;   // [3, 512, 512] -> [1024, 768] -> [1024, Dv]
```

뷰는 항상 512 x 512이므로, 로더가 위치 임베딩을 `project`의 bias에 더해 `[1024, Dv]` 행렬로 넣습니다. 위치를 더하는 노드는 따로 없습니다.

#### Connector

HF의 `pixel_shuffle`과 그 뒤의 투영을 묶은 그룹으로, [`net.h`](../../../models/experimental/smolvlm2/net.h)에 있습니다. 나누기, 축 교환, 합치기만으로 shuffle이 끝나며, `project`에는 bias가 없습니다.

```cpp
splitGrid - perToken - mergePatches - project;
// [1024, Dv] -> [8, 4, 8, 4, Dv] -> [8, 8, 4, 4, Dv] -> [64, 16 * Dv] -> [64, D]
```

### 모델 전용 노드

없습니다. SmolVLM2는 제공 노드만 사용하며 전용 셰이더가 없습니다.

### 사용 노드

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

## 전처리

[`processing.h`](../../../models/experimental/smolvlm2/processing.h)는 HF의 `SmolVLMImageProcessorPil`과, `SmolVLMProcessor`가 이미지 자리에 넣는 프롬프트 형식을 포팅한 코드입니다.
`processImage(path, cfg)`가 이미지 파일을 뷰로 바꿉니다. 각 뷰는 값 범위가 `[-1, 1]`인 `[3, 512, 512]`입니다. `ProcessorConfig::splitImage`로 두 방식 중 하나를 고릅니다.

| `splitImage` | 뷰 | 이미지 토큰 |
|---|---|---|
| `false` (단일 뷰) | 이미지 전체 | 64 |
| `true` (타일) | 읽는 순서대로 512 x 512 타일, 그 뒤에 이미지 전체 | 뷰마다 64 |

두 방식 모두 먼저 이미지의 긴 변을 `longestEdge`(2048)로 리사이즈합니다. 작은 이미지는 확대합니다.

- **단일 뷰**: 그 이미지를 512 x 512로 리사이즈합니다. 종횡비는 유지하지 않습니다.
- **타일**: 두 변을 먼저 512의 배수로 올려 맞춘 뒤 타일로 자릅니다. 긴 변은 항상 타일 4개, 짧은 변은 1~4개이므로, 512 x 512로 줄인 이미지 전체까지 합쳐 뷰가 5~17개 나옵니다. 세부를 더 잘 보존하는 대신 프롬프트가 길어집니다.

리사이즈는 모두 Lanczos이며, HF와 같이 앞 단계의 uint8 결과에서 이어서 계산합니다.
`splitImage`의 기본값은 체크포인트 `preprocessor_config.json`의 `do_image_splitting`과 같은 `true`입니다. 데모는 `--split`을 주지 않으면 이를 끕니다.

`imagePrompt(views, tokensPerView)`는 프롬프트에서 이미지 자리에 들어갈 텍스트를 반환합니다. `<image>`는 뷰마다 64번 반복됩니다.

```
단일 뷰:
<fake_token_around_image><global-img><image>...<image><fake_token_around_image>

타일 (타일 행마다 한 줄, 그 뒤에 빈 줄과 이미지 전체):
<fake_token_around_image><row_1_col_1><image>...<image><fake_token_around_image><row_1_col_2><image>...<image>...
<fake_token_around_image><row_2_col_1><image>...<image>...

<fake_token_around_image><global-img><image>...<image><fake_token_around_image>
```

데모는 이 텍스트를 채팅 템플릿의 `User:` 바로 뒤에 넣습니다.

```cpp
"<|im_start|>User:" + smolvlm2::imagePrompt(image, modelCfg.tokensPerView()) + question + "<end_of_utterance>\nAssistant:"
```

## 체크포인트

체크포인트는 `data/ckpts/smolvlm2/huggingface/` 아래 사이즈별 폴더(`ModelConfig::variant`)에, 토크나이저는 `data/tokenizers/smolvlm2/`에 둡니다.
`tokenizer.json`은 두 크기가 함께 씁니다. 데모 입력 이미지는 `data/images/`에 있습니다.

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
    └── dog.jpg                   데모 입력
```

크기별 저장소(`HuggingFaceTB/SmolVLM2-<크기>-Video-Instruct`)에서 받아 별도 변환 없이 그대로 씁니다(FP32). 가중치는 [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)을 따릅니다.

```bash
mkdir -p data/ckpts/smolvlm2/huggingface/500M data/tokenizers/smolvlm2
curl -L -o data/tokenizers/smolvlm2/tokenizer.json https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/resolve/main/tokenizer.json
curl -L -o data/ckpts/smolvlm2/huggingface/500M/model.safetensors \
  https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/resolve/main/model.safetensors
```

HuggingFace 저장소의 **Files and versions** 탭에서 `model.safetensors`와 `tokenizer.json`을 직접 내려받거나 위 명령으로 받으면 됩니다. 256M은 명령의 `500M`을 `256M`으로 바꿔 받습니다.

### 가중치 로드

```cpp
#include "net.h"
#include "huggingface-weights.h"

loadWeights<"huggingface">(net);   // data/ckpts/smolvlm2/huggingface/<variant>/
```

## 실행

### 빌드와 실행

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target demo-smolvlm2
./build/bin/demo-smolvlm2
# Windows (Visual Studio): build\bin\Release\demo-smolvlm2.exe
```

### demo-smolvlm2

이미지 한 장에 대한 질문 하나에 답하고, prefill / decode 시간을 답과 함께 출력합니다. 샘플링은 greedy(`k = 1`)라서 다시 실행해도 같은 답이 나옵니다.

```
demo-smolvlm2 [--size 256M|500M] [--fp16] [--split] [--verify <dir>] [image] [question]
```

| 인자 | 기본값 | 설명 |
|---|---|---|
| `--size` | `500M` | 모델 크기 |
| `--fp16` | 꺼짐 (FP32) | 가중치, 활성값, KV 캐시를 FP16으로 실행 |
| `--split` | 꺼짐 (단일 뷰) | 이미지를 타일로 나눔, [전처리](#전처리) 참조 |
| `--verify <dir>` | 꺼짐 | 출력을 `<dir>`의 기준 출력과 비교, [검증](#검증) 참조 |
| `image` | `data/images/dog.jpg` | 입력 이미지 |
| `question` | `"Describe this image."` | 이미지에 대한 질문 |

```bash
./build/bin/demo-smolvlm2 --size 256M --split data/images/dog.jpg "What animal is this?"
```

## 검증

[`huggingface-reference.py`](../../../models/experimental/smolvlm2/huggingface-reference.py)는 같은 `model.safetensors`로 HuggingFace 구현(PyTorch, FP32, CPU, greedy)을 실행해, 기준 출력을 입력 이미지, 질문과 함께 폴더에 저장합니다.
`--verify`는 vAi의 출력을 이 기준 출력과 비교합니다. 두 명령의 `--size`는 똑같이 지정합니다. 이미지, 질문, 타일 여부는 폴더에서 읽습니다. 하나라도 기준을 벗어나면 종료 코드가 1입니다.

```bash
pip install torch torchvision transformers "pillow<13" num2words safetensors
python models/experimental/smolvlm2/huggingface-reference.py --out smolvlm2-reference --size 500M
./build/bin/demo-smolvlm2 --size 500M --verify smolvlm2-reference
```

비교 항목과 허용 오차는 [`verify.h`](../../../models/experimental/smolvlm2/verify.h)에 있습니다. 로짓은 생성 단계마다 어휘 전체를 비교합니다.

Apple M3 Pro(Mesa KosmicKrisp 26.3.1)에서 잰 결과입니다. 단일 뷰 4개와 타일 1개(뷰 17개) 입력 중 가장 큰 오차를 적었습니다.

| 항목 | 허용 오차 FP32 / FP16 | 500M FP32 | 500M FP16 | 256M FP32 | 256M FP16 |
|---|---|---|---|---|---|
| 입력 | | 5개 | 5개 | 1개 | 1개 |
| 픽셀, 최대 차이 | 1e-6 / 1e-6 | 5.9e-8 | 5.9e-8 | 5.9e-8 | 5.9e-8 |
| 프롬프트 토큰 | 일치 | 일치 | 일치 | 일치 | 일치 |
| 이미지 특징, 상대 L2 | 1e-4 / 2e-2 | 3.7e-6 | 2.0e-3 | 2.6e-6 | 9.4e-4 |
| 로짓, 상대 L2 | 1e-4 / 2e-2 | 6.2e-6 | 4.5e-3 | 7.5e-6 | 4.8e-3 |
| 생성 토큰 | 일치 / 참고용 | 모두 일치 | 모두 일치 | 201개 모두 일치 | 앞 115개 일치 |
