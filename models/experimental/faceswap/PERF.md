# Face swap speed log

Every speed-up gets an entry here: what was slow, what changed, and the numbers before
and after. Entries 1 and 2 were measured in FP16; since 2026-12-12 the face swap runs in
FP32 everywhere (the official weights as they are: on a camera photo FP16 drifted visibly). The reference case is the conformance golden `e2e-team`:
`src.png`'s face swapped into the nine faces of `team.jpg` (1920 x 1280). Timings come
from `demo-faceswap --photo ... --bench n` or from the app's `FaceSwapNativeTest`.

Budget: the tab is a photo tool, not live video; a swap should feel like one tap
(well under 2 s on the phone), and adding a reference should not stall the tab.

## 1. Build the GPU pipelines at load time (examples/vai-app/native/src/faceswap_engine.cpp)

**Bottleneck.** In the app the first reference took 10.6 s and the first swap 1.7 s,
while the warm demo needs ~0.25 s and ~0.65 s for the same work. The first run of each
net compiles its GPU pipelines (SCRFD, netArc, the generator at the swap's batch).

**Change.** `createFaceSwapEngine` runs each net once on blank inputs after loading the
weights (SCRFD on a black 640 blob, netArc on a grey crop, the generator at batch 4 and
batch 1), announced as the load's "warmup" step, like Vision's warm-up encode. The
pipeline cache file keeps the compiled pipelines for the next launch.

| e2e-team, Mac M3 Pro (KosmicKrisp), FP16, FaceSwapNativeTest | before | after |
|---|---|---|
| first reference (detect + netArc) | 10589 ms | 256 ms |
| first swap, 9 faces (generator) | 1723 ms | 638 ms |
| first swap, 9 faces (total) | 1736 ms | 651 ms |

**Check.** The same result: PSNR 52.9 dB against faceswap-reference.py over the swapped
region, before and after (the warm-up writes nothing the swap reads).

## 2. A 4 x 256 tile for convolutions with few output channels (vai/nodes/convolution.h)

**Bottleneck.** `demo-faceswap --profile` on the test phone (generator at batch 4, the
swap's batch): 828.7 ms a forward, of which the last conv, 7x7 64 -> 3, took 142.5 ms
(17 %) for 2.3 % of the FLOPs, about 28 GFLOPS against ~600 for the AdaIN 512-channel
convs. A 7x7 conv takes the general scalar implicit GEMM, where M is the output channels;
its default tile is 64 rows, so 61 of every 64 rows computed nothing.

**Change.** `selectGeneralFallbackPlan` picks `gFewOutputChannelsPlan` (4 rows x 256
output pixels, 64 threads, each thread 4 x 4) for a convolution with at most 4 output
channels on the general path (3x3 stride 1 keeps its own implicit GEMM, so SCRFD's
80 -> 2 head is untouched). The same work, laid along the pixels instead of the channels.
A common-node change: every model's few-channel general conv gets it (SimSwap's last
layer here; 7x7 / 5x5 heads elsewhere).

| the test phone, FP16, thermal status 0, 2 interleaved rounds | before | after |
|---|---|---|
| last conv k7 64 -> 3, batch 4 (profile, 5 forwards) | 142.5 ms | 76.0 ms |
| generator forward, batch 4 (profile) | 828.7 ms | 761.3 ms |
| e2e-team swap, 9 faces (bench, 3 runs x 2) | 1966 ms | 1828 ms |
| SCRFD forward (profile) | 62.5 ms | 62.4 ms |

**Check.** e2e-team on the phone: PSNR 49.7 dB over the swapped region, 0.000 % of the
rest changed, before and after. `python/tests/nodes/test_convolution.py` gains three
cases on this plan (7x7 64 -> 3 with tanh across several tiles, 5x5 -> 1, 7x7 -> 4 with
relu) against PyTorch.
