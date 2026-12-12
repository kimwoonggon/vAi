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
