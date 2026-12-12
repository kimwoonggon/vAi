# CAM++ speed log

What was changed to make CAM++ faster, and why it helped. Measured on the phone
(Samsung Xclipse 960, FP16, `demo-campplus --fp16 --repeat 3`) unless noted.
Diarization embeds each finished segment once, so the cost that matters is a
segment of a length the net has not seen yet.

## 1. Bucketed head: a new length 0.7 s -> 60-80 ms

**Symptom.** Steady state was fine (5 s of audio: 34 ms), but every clip of a
new length took 700-900 ms. A clip of a length seen before was fast again, so
it was not command recording. `simpleperf` put 94 % of that time in
`vkCreateComputePipelines`; a pipeline log showed the same 6 pipelines,
`conv-k3s1-implicit-gemm`, ~120 ms each, made again for every new length.

**Why.** vAi's 2-D convolution bakes the spatial size into the shader's
specialization constants (`withShape`). FCM, CAM++'s front, runs 2-D convolutions
over [32, bins, T], so every new T is a new pipeline. In the app every segment
has its own length, so each one would have blocked the GPU thread (and the ASR
behind it) for ~0.7 s.

**Change.** The net is split in two (net.h). `HeadNet` runs FCM on a bucketed
length Tb (200, 400, then steps of 400 frames) with the frames >= T set to zero
before every 3x3 convolution (an `EleAffine` by a 0/1 mask input), which is
exactly each convolution's own zero padding at T, so frames < T do not change
(the conformance numbers are identical, and `--perturb no-mask` must fail).
The host keeps the first T frames, and `XvectorNet` runs the rest at the exact
length (its pipelines do not depend on T). A bucket pays its 6 pipelines once.

| clip | before: first / steady | after: first / steady |
|------|------------------------|-----------------------|
| 1st clip of a bucket | 690-770 ms / 34 ms | ~710 ms / 50 ms |
| later new lengths in the bucket | 690-770 ms | 57-82 ms |

The steady cost went up (34 -> 50 ms for 5 s: the head runs up to 800 frames for
~500 and the head's output makes a host round trip). Finer buckets would cut
that and cost more first-time pipelines; the app also keeps the driver's
pipeline cache on disk, so later launches build a bucket faster.

## 2. Sparse mel filterbank: 5 s of filterbank 45 -> 25 ms (phone CPU)

**Why.** The filterbank (processing.h, CPU, double) multiplied every frame's
256-bin power spectrum by all 80 triangles, though each triangle covers only a
few bins: 20 k multiply-adds per frame, mostly by zero.

**Change.** Each mel bin keeps the range of its nonzero weights, and the sum runs
over that range only (the same sum: the skipped terms were zero). Filterbank
error unchanged (heldout-ko-short 6.84e-6, as before).
