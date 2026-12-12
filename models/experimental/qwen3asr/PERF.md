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

**Correction.** The 30-57 ms per recording quoted here before was wrong. It came from
recording time summed over a run divided by the recordings, and that sum included every
pipeline's first compile at start-up. In a simpleperf profile of a streamed run, those
compiles (48 pipelines, all before the first update) were 60% of the CPU time. Once
they are done, a recording costs about 1.6 ms. Recording is not a bottleneck.

## 3. Draft ids from the text so far, checked in one forward (asr.h)

**Bottleneck.** The app's log on the phone, for a 10.7 s sentence's final pass: mel
74 ms, encoder 45 ms, prefill 130 ms, decode **1860 ms for 58 ids**. When the final
check changes an early id (1st or 5th), every id after it was decoded again one forward
at a time, about 23-32 ms each, while the next sentence waited.

**Cause.** After an early change the rest of the old text is usually still right,
shifted by an id or two at most. Token-by-token decoding paid a full forward to
rediscover each of those ids.

**Change.** Prompt-lookup drafting inside `StreamingSession::update`. After each new id
it looks in the text so far for the same last 3 (else 2, else 1) ids, near the same
place, and takes the up to 16 ids that followed them as a draft. One `prefillPicks`
forward feeds the last id and the draft and gives a greedy pick after each row. The
draft is kept up to its first miss, the pick at the miss is the next id, and the cache
forgets the rest. The forward is always padded to 17 rows: the tile kernel and one
recording serve every draft. A short draft would otherwise run the slab kernel, which
compiles one pipeline per row count on first use; one such compile cost 600 ms on the
phone. Padding rows come after the draft and are dropped from the cache, so no pick
that is used can see them.

Only picks greedy decoding makes are kept, so the ids match token-by-token decoding.
Where a near tie could round differently between a 17-row forward and a 1-row forward,
the goldens are the check, as for the existing checked prefill.

| final pass, Xclipse 960 FP16, --stream 500 | decode before | decode after | drafts (ids kept) |
|---|---|---|---|
| en-long (35 ids re-decoded) | 760 ms | 281-364 ms | 3 (29) |
| ko-long (38 ids) | 814 ms | 293-299 ms | 3 (34) |
| ko-short (18 ids) | 392 ms | 247-275 ms | 1 (12) |
| heldout-jfk (10 ids) | 218 ms | 127-136 ms | 1 (8) |

**Check.** Streamed `--verify` FP16 passed for all eight goldens on the phone and on the
Mac. A new must-fail case, `--perturb trust-drafts` (draft ids kept unchecked, added to
conformance.py), fails as it must: 5 of 39 ids match. locked-final still fails.

**Next.** Mel is recomputed over the whole segment on every update, about 7 ms per
second of audio on the phone (86 ms at 12 s). It could compute only the new frames.

## 4. Mel of the new frames only (processing.h, asr.h)

**Bottleneck.** Every streaming update computed the log-mel of the whole segment from
the start: about 7 ms per second of audio on the phone (25 ms at 3 s, 74-86 ms at
11-12 s). In the simpleperf profile of a streamed run, `logMel` and its FFT were 24% of
all CPU time.

**Cause.** A mel frame depends only on its own 400-sample window. Once its window lies
in samples already received, it stays clear of the end's reflection and of the 0.5 s
zero padding, and more audio never changes it. Only the clamp at 8 decades below the
clip's peak looks at every frame.

**Change.** `GrowingMel` keeps the frames that can no longer change, before the clamp,
and computes only the ones after them. It then applies the peak clamp over all frames,
as `logMel` does. `logMel` and `GrowingMel` share one frame routine, so a frame is
computed by the same code from the same samples either way. `StreamingSession` uses
`GrowingMel` and resets it with the session.

| --stream 500, mel per update at 12 s of audio | before | after |
|---|---|---|
| Mac (M-series, KosmicKrisp) | 30.1 ms | 4-7 ms |
| Xclipse 960 | 74-86 ms | 5-15 ms |

**Check.** Bit-exact. The streamed `--verify` check "features = offline" (limit 0)
passed with max |diff| 0 on all eight goldens, on the Mac and on the phone, and the
offline `--verify` still passes. trust-drafts and locked-final still fail on the phone.

## Note: sustained load lowers the phone's speed

What looked like decode slowing down at long contexts is the phone lowering its clocks
under sustained GPU load. Decode steps profiled one at a time, with a sync after each,
take 22 ms with 48 or 202 cached tokens alike. In `--bench`, the 12 s row runs last and
slows everywhere at once: encoder, prefill and decode (45 -> 19-22 tok/s). After a
long session of runs, streamed updates measured 800 ms mean against 308-411 ms on a
cool phone, with thermal status 0, and the offline re-transcribe path, untouched by
entries 2-4, slowed as much.

Two consequences:
- Compare before and after on the phone back to back, under the same conditions.
  Prefer per-step or per-stage numbers to whole-run means.
- For continuous speech this is a real limit. Less GPU work per second of audio,
  for example a longer step when updates fall behind, keeps the clocks up longer.

## 5. The app no longer cuts ASR forwards into one-at-a-time pieces (vai-app asr_engine.cpp)

**Bottleneck.** In the app, the same work ran several times slower than in the demo.
Driving the voice tab with a 21 s Korean clip (the debug `asrWav` intent), a final
pass's 77 ids took 1.3-2.1 s of decode against 0.44 s in the demo on the same phone.
Updates averaged 400-460 ms against about 300 ms.

**Cause.** At start-up the app sets `VAI_SUBMIT_SLICING=16,1` for every net: each
forward is cut into 16-node submissions, at most one in flight. It exists so that SAM
3.1's ~4 s forwards don't hold the GPU away from the compositor. For Qwen3-ASR, whose
forwards (20-400 ms) come back to back, a decode step of ~600 nodes became ~38
submissions, and the CPU waited on each one before sending the next.

**Change.** The ASR engine sets its own net's slicing after loading: 64 nodes with 2 in
flight. Each submission stays short and the GPU never waits on the CPU. The
`debug.vai.asr.slice` property overrides it, for A/B runs. Results are bit-identical:
slicing changes only how the same commands are submitted.

| voice tab, 21 s clip, Xclipse 960, thermal status 0 | updates, mean | final decode (77 ids) |
|---|---|---|
| 16,1 (the app's default, before) | 340-345 ms | 871-911 ms |
| 64,2 (after) | 296-301 ms | 639-758 ms |
| 0,0 (whole forwards) | 295 ms | 618 ms |

Whole forwards were only slightly faster than 64,2, and they would give up the
compositor's turns, so 64,2 is the default.

**Also.** The app's debug line for each final now carries `drafts` and `draftKept`.
In the voice tab, drafts kept 53-56 of the 77 ids.

**Seen while measuring.**
- The worst updates (0.9-3.3 s) come when a louder frame raises mel's peak clamp. The
  finished windows' input then changes, and all of them are encoded and prefilled
  again. That is exact behaviour, and it is rare.
- In the earlier mic test, the final passes were long mostly because the partials had
  fallen behind, which entries 2-5 address. Text never decoded during the segment has
  no draft to come from.

## 6. The voice tab's segment cap: 20 s -> 12 s by default (vai-app AsrViewModel.kt)

**Bottleneck.** Within a segment, every update re-prefills all the segment's text, which
comes after its audio in the prompt. The final pass re-checks all of it as well. So
both costs grow with the segment's length, and the voice tab let a segment run to 20 s.

**Change.** The soft cap defaults to 12 s, one of the three settings already offered
(12/20/30 s). A segment is still cut only at a breath: from its last 3 s at the cap on,
at the quietest frame, else at the first dip after the cap, else at the 30 s hard cap.

| voice tab, 21 s clip (two sentences), Xclipse 960, 2 runs each | cap 20 s | cap 12 s |
|---|---|---|
| segments | 1 (21.8 s) | 2 (15.2 s + 6.7 s), cut between the sentences |
| updates, mean | 295-297 ms | 267-270 ms |
| final pass of the first segment | 1053-1059 ms | 702-814 ms |

Both caps give the same text, except "12 초" against "십이 초", the model's choice of
numeral in context.

**Check.** `AsrPipelineTest` (15 tests) passes. Its long-speech case now sets 20 s
itself, since it needs speech that runs past the cap.

## 7. Xclipse's own medium tile for linears over 32 rows (vai/nodes/linear.h)

**Bottleneck.** In a 12 s prefill (171 rows), the decoder's linears ran at 1.0-1.5 TFLOPS
on the small tile (32 x 32, fix 1). The one exception was Down (K 3072), which reached
1.86. The small tile does little arithmetic per value it stages through shared memory.

**Search.** `VAI_LINEAR_WARPTILE` (new, for tile searches like this one) replaces the
scalar warptile. The decoder's linear time is from `demo-qwen3asr --profile`, 12 s
prefill, Xclipse 960, FP16:

| tile (threads, outputs per thread) | linears, 12 s prefill |
|---|---|
| 32 x 32 (64, 16): the S tile, the default until now | 133 ms (157 in one run) |
| 32 x 32, k block 16 / 64 | 148 / 114 ms |
| 32 x 64 / 64 x 32 (64, 32) | 108 / 97 ms |
| ggml's M: 64 x 64 (128, 32) | 86 ms |
| 128 x 64 / 64 x 128 (128, 64) | 72 / 69 ms |
| **64 x 64 (64, 64)** | **61-64 ms** |
| 64 x 64, k block 64 / 16 | 84 / 104 ms |

At 28 rows (1 s), the small tile stays as fast as or faster than the others.

**Change.** On Samsung's driver, ggmlGuessTier keeps the small tile up to 32 rows (or
N up to 32). Above that it uses the M tier, which on Xclipse with 64-wide subgroups is
the 64 x 64 tile on one subgroup.

| Xclipse 960, FP16 | before | after |
|---|---|---|
| linears, 12 s prefill (171 rows, profile) | 133 ms | 61-66 ms |
| decoder forward, 12 s prefill (wall) | 154 ms | 95-101 ms |
| JFK 11 s, prefill through the first token | 127-130 ms | 96-97 ms |
| JFK 11 s, encoder | 132-134 ms | 132-135 ms (its time is not in these linears) |

**Check.** On the phone, FP16 `--verify` passes on all 9 goldens offline and all 6
streamed, with their stage limits unchanged. The corrupted golden still fails. Only
the accumulation order changes.

**Note.** The first forward of 32 rows or fewer now compiles the small tile's
pipelines. In a stream, that first happens at the final (the 17-row draft feed). It
is a one-time cost per process, and the app keeps its pipeline cache on disk. End-to-end
streaming runs were too noisy to show the gain: the phone was charging at a battery
temperature of 39 C, and runs of the same build differed by 30%.
