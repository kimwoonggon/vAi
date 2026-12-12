# Qwen3-ASR speed log

Every speed-up gets an entry here: what was slow, what changed, and the numbers before
and after. The phone is a Samsung Xclipse 960 (no cooperative matrix), FP16. The
reference clip is `heldout-ko-12s` (12.9 s of Korean). Timings come from
`demo-qwen3asr --fp16 --language Korean` with `--bench`, `--stream 500` or `--profile`.

Budget: a streaming update is due every 0.5 s of audio, so one update must cost under
500 ms or the text falls behind the speaker.

## 1. Small GEMM tile on Xclipse (vai/nodes/linear.h)

**Bottleneck.** `--profile` showed the decoder's prefill growing far faster than its
rows: 31 rows took 49 ms of GPU time, 83 rows 1050 ms, and 174 rows 2105 ms. Almost all
of it was in the Linear nodes (the FFN gate+up projection, 1024 -> 6144, the largest).

**Cause.** Without cooperative matrix the Linear node uses its scalar tiles and picks one
by ggml's rule: small at M <= 32, medium at M <= 64, large above that. On Xclipse the
large tile is 10-27x slower than the small one at these shapes. The cliff in the
profile lines up with M = 64.

**Change.** `ggmlGuessTier` gives the Samsung proprietary driver the small tile at every
M when the device has no coopmat (as KosmicKrisp already had it). A/B with
`VAI_LINEAR_TIER`: the small tile won at every length. The medium tile came close at
5 s but lost the encoder at 12 s.

| heldout-ko-12s, Xclipse 960 FP16 | before | after |
|---|---|---|
| prefill, 5 s of audio | 1062 ms | 88 ms |
| prefill, 12 s of audio | 4215 ms | 155-204 ms |
| encoder, 12 s of audio | 325 ms | 147-180 ms |
| streaming update, mean (worst) | 1822 (3909) ms | 411 (1877) ms |
| streaming final pass | 2441 ms | 344 ms |
| re-transcribe every 0.5 s, mean | 1902 ms | 1289 ms |

**Check.** On the phone, `--verify` FP16 passed for all eight goldens, both offline and
streamed. Only the accumulation order changes, and only on Samsung.

**Next.** Decode drops from 45 tok/s at 5 s to 22 tok/s at 12 s of context. Re-recording
the command buffer costs about 57 ms each time on the phone, and a streaming update
re-records several times.

## 2. Streaming decode reuses its token on the GPU (asr.h)

**Bottleneck.** On the phone, at the end of a sentence the app took 1.2-2.3 s to settle
the final line: the final pass re-decoded 27-58 tokens at about 32 ms each. Measured in
the demo, a streaming decode step took 27.5 ms, but the decode forward alone, with its
GPU timestamps, takes 21-22 ms whatever the context (48 or 202 cached tokens). That is
1.19 GB of weights per token at about 57 GB/s, at the phone's memory bandwidth. Text
handling and the callbacks took about 0.1 ms in all. So the decode kernels were not the
problem; the loop around them was.

**Cause.** `StreamingSession` built a new one-element tensor for every decode step from
the id it had just read back. Each step uploaded it again, and a new input buffer made
the net record its commands again. `transcribe()` already avoided this: it decodes in
place on the last step's output.

**Change.** After the first step, the streaming loop decodes in place on the last step's
output tensor, as `transcribe()` does. It reads back the same id, so the output is the
same.

| heldout-ko-12s, language detected, --stream 500, Xclipse 960 FP16 | before | after |
|---|---|---|
| streaming decode step | 27.5 ms | 23.0 ms |
| command recordings over the run | 380 | 246 |
| streaming update, mean | 311 ms | 308 ms |

Updates gain little because they decode only 2-5 tokens each. A final pass that
re-decodes 58 tokens gains about 260 ms.

**Check.** On the phone, streamed `--verify` FP16 passed for all eight goldens; the
locked-final perturbation still fails as it must.

**Next.** About 30-57 ms goes to each recording, and a streaming update still records
about three times: the encoder window, the checked prefill and the first decode step.
That is roughly a third of an update.
