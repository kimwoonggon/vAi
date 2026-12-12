/*=============================================================================
  Written by   (contributor)
  Test         The voice tab without engines: the segmenter's start / end
               hysteresis, pre-roll, partial interval, silence end, 12 s cap
               and click rejection on scripted probabilities; the WAV reader;
               the view-model end to end with the stub (partials replaced,
               one final line with timings, language passed through); and that
               a user build without the engines shows "not installed".
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.ASR_SAMPLE_RATE
import ai.vai.app.asr.AsrUnavailable
import ai.vai.app.asr.AsrViewModel
import ai.vai.app.asr.NoAudioInput
import ai.vai.app.asr.CatalogAsrProvider
import ai.vai.app.asr.Segmenter
import ai.vai.app.asr.StubAsr
import ai.vai.app.asr.StubStreamingAsr
import ai.vai.app.asr.AsrLine
import ai.vai.app.asr.StubAsrProvider
import ai.vai.app.asr.VAD_FRAME
import ai.vai.app.asr.Wav
import ai.vai.app.asr.VadBackend
import ai.vai.app.asr.StubVad
import ai.vai.app.model.ModelCatalog
import ai.vai.app.ui.asrTimingLine
import ai.vai.app.ui.clockTime
import ai.vai.app.i18n.Lang
import ai.vai.app.asr.AsrStats
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class AsrPipelineTest {
    private val frame = FloatArray(VAD_FRAME)
    private fun framesMs(n: Int) = n * VAD_FRAME * 1000.0 / ASR_SAMPLE_RATE

    private fun run(seg: Segmenter, probs: List<Float>) = probs.mapNotNull { seg.push(frame, it) }

    @Test
    fun speechThenSilenceGivesPartialsThenOneFinal() {
        val seg = Segmenter(silenceMs = 800, intervalMs = 1000)
        val probs = List(10) { 0.1f } + List(50) { 0.9f } + List(30) { 0.1f }
        val jobs = run(seg, probs)
        val finals = jobs.filter { it.final }
        assertEquals(1, finals.size)
        assertEquals("silence", finals[0].reason)
        // 7 frames of pre-roll, 50 of speech, then 25 quiet frames (800 ms) end it.
        assertEquals((7 + 50 + 25) * VAD_FRAME, finals[0].audio.size)
        assertEquals(3 * VAD_FRAME.toDouble() / ASR_SAMPLE_RATE, finals[0].startS, 1e-9)
        val partials = jobs.filter { !it.final }
        assertEquals(2, partials.size, "one per second of segment: ${partials.map { it.audio.size }}")
        assertTrue(partials.all { it.audio.size >= ASR_SAMPLE_RATE && it.reason == "interval" })
        assertFalse(seg.speaking)
    }

    @Test
    fun hoveringBetweenThresholdsDoesNotEndTheSegment() {
        val seg = Segmenter(silenceMs = 400, intervalMs = 60_000)
        // 0.4 is under the start (0.5) but over the end (0.35): it neither starts nor ends speech.
        val jobs = run(seg, List(10) { 0.9f } + List(40) { 0.4f } + List(5) { 0.9f })
        assertTrue(jobs.isEmpty())
        assertTrue(seg.speaking)
        val f = seg.flush()!!
        assertEquals("stop", f.reason)
    }

    @Test
    fun aClickIsDroppedAndTwelveSecondsCapASegment() {
        val click = Segmenter(silenceMs = 400)
        assertTrue(run(click, List(2) { 0.9f } + List(20) { 0.1f }).isEmpty(), "64 ms of speech is a click")
        val long = Segmenter(intervalMs = 60_000, maxMs = 12_000, hardMaxMs = 12_000)
        val jobs = run(long, List(400) { 0.9f })
        val f = jobs.single { it.final }
        assertEquals("hardmax", f.reason)   // a hard cap of 12 s: cut there even without a breath
        assertTrue(f.audio.size >= 12 * ASR_SAMPLE_RATE && f.audio.size < 12 * ASR_SAMPLE_RATE + VAD_FRAME)
        assertTrue(framesMs(400) > 12_000)
    }

    /** 32 ms frames: frame i covers [i*512, (i+1)*512). */
    private fun framesFor(ms: Int) = ms * ASR_SAMPLE_RATE / 1000 / VAD_FRAME

    @Test
    fun theSoftCapCutsAtTheQuietestFrameOfItsLastThreeSeconds() {
        val seg = Segmenter(intervalMs = 60_000, maxMs = 20_000, hardMaxMs = 30_000)
        // Speech at 0.9 throughout; a breath (0.2) at 18.5 s and a shallower dip (0.4) at 17.6 s, both in the window.
        val n = framesFor(20_000) + 1
        val breath = framesFor(18_500); val dip = framesFor(17_600)
        val probs = List(n) { when (it) { breath -> 0.2f; dip -> 0.4f; else -> 0.9f } }
        val jobs = run(seg, probs)
        val f = jobs.single { it.final }
        assertEquals("max", f.reason)
        assertEquals((breath + 1) * VAD_FRAME, f.audio.size, "cut right after the breath")
        // The next segment is open, starting 200 ms before the cut (the overlap).
        assertTrue(seg.speaking)
        assertEquals(2, seg.segment)
        assertEquals(((breath + 1) * VAD_FRAME - 200 * 16).toLong(), seg.activeStartSample)
        assertEquals(n * VAD_FRAME - ((breath + 1) * VAD_FRAME - 200 * 16), seg.activeSince(0)!!.size)
    }

    @Test
    fun aDipBeforeTheWindowIsNotACutAndNoDipWaitsForTheHardCap() {
        // The only breath is at 10 s, outside the last 3 s: no cut at 20 s; on until 30 s.
        val seg = Segmenter(intervalMs = 60_000, maxMs = 20_000, hardMaxMs = 30_000)
        val breath = framesFor(10_000)
        val n = framesFor(31_000)
        val jobs = run(seg, List(n) { if (it == breath) 0.1f else 0.9f })
        val f = jobs.single { it.final }
        assertEquals("hardmax", f.reason)
        assertTrue(f.audio.size >= 30 * ASR_SAMPLE_RATE - 3 * ASR_SAMPLE_RATE && f.audio.size <= 30 * ASR_SAMPLE_RATE + VAD_FRAME, "${f.audio.size}")
        // A breath that comes after the soft cap (21 s) cuts there.
        val late = Segmenter(intervalMs = 60_000, maxMs = 20_000, hardMaxMs = 30_000)
        val b2 = framesFor(21_000)
        val f2 = run(late, List(framesFor(22_000)) { if (it == b2) 0.2f else 0.9f }).single { it.final }
        assertEquals((b2 + 1) * VAD_FRAME, f2.audio.size)
        // The choice itself: lowest wins, the latest of equals, nothing below the dip -> -1.
        val ends = List(10) { (it + 1) * VAD_FRAME }
        assertEquals(3, seg.cutFrame(listOf(.9f, .9f, .9f, .1f, .5f, .9f, .9f, .9f, .9f, .9f), ends, 1000, .5f, needDip = true))
        assertEquals(9, seg.cutFrame(List(10) { .9f }, ends, 1000, .5f, needDip = false))
        assertEquals(-1, seg.cutFrame(List(10) { .9f }, ends, 1000, .5f, needDip = true))
        assertEquals(-1, seg.cutFrame(listOf(.1f) + List(9) { .9f }, ends, 200, .5f, needDip = true), "outside the window")
    }

    @Test
    fun wavRoundTripAndStereo48kDownToMono16k() {
        val tone = FloatArray(1600) { (0.5 * sin(2 * PI * 440 * it / 16000)).toFloat() }
        val back = Wav.decode(Wav.encode16(tone)).samples
        assertEquals(tone.size, back.size)
        assertTrue(tone.indices.all { kotlin.math.abs(tone[it] - back[it]) < 1e-3 })
        // A 48 kHz stereo file: 4800 frames -> 1600 samples at 16 kHz, channels averaged.
        val rate = 48_000; val frames = 4800
        val pcm = ByteArray(44 + frames * 4)
        val header = Wav.encode16(FloatArray(0), rate).copyOf(44)
        header.copyInto(pcm)
        fun put16(o: Int, v: Int) { pcm[o] = v.toByte(); pcm[o + 1] = (v shr 8).toByte() }
        put16(22, 2); put16(32, 4)
        pcm[28] = 0; put16(28, (rate * 4) and 0xFFFF); put16(30, (rate * 4) ushr 16)
        put16(40, (frames * 4) and 0xFFFF); put16(42, (frames * 4) ushr 16)
        for (i in 0 until frames) { put16(44 + i * 4, 16384); put16(46 + i * 4, 0) }
        val a = Wav.decode(pcm)
        assertEquals(2, a.channels); assertEquals(48_000, a.sourceRate)
        assertEquals(1600, a.samples.size)
        assertEquals(0.25f, a.samples[800], 1e-3f)
    }

    @Test
    fun captionAndClock() {
        val s = AsrStats(audioMs = 3200.0, encoderMs = 120.0, firstTokenMs = 300.0, totalMs = 384.0, newTokens = 26, decodeMs = 1000.0)
        assertEquals("오디오 3.2 s · 인코더 0.12 s · 첫 토큰 0.30 s · 25.0 tok/s · RTF 0.12", asrTimingLine(Lang.KO, s))
        assertEquals("0:03.2", clockTime(3.25))
        assertEquals("1:05.0", clockTime(65.0))
    }

    @Test
    fun fileThroughTheStubGivesOneFinalLine() = runTest {
        val engine = StubAsr()
        // 0.5 s silence, 2 s of a loud tone (speech to the energy VAD), 1.5 s silence.
        val audio = FloatArray(ASR_SAMPLE_RATE / 2) + FloatArray(2 * ASR_SAMPLE_RATE) { (0.3 * sin(2 * PI * 300 * it / 16000)).toFloat() } +
            FloatArray(3 * ASR_SAMPLE_RATE / 2)
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(StubAsrProvider(asr = { engine }), NoAudioInput, this, d, d, readAudio = { audio })
        vm.language = "ko"
        vm.transcribeFile("x.wav", paced = true)   // real-time pace on virtual time: partials get their turn
        advanceUntilIdle()
        assertFalse(vm.recording, "still recording: error=${vm.error} t=${vm.elapsedS} lines=${vm.lines.toList()} partial=${vm.partial}")
        assertNull(vm.partial)
        val line = vm.lines.single()
        assertTrue(line.final && line.text.startsWith("[stub]"), line.text)
        assertTrue(line.stats != null && line.startS < 0.5 && line.endS > 2.4, "$line")
        assertTrue(engine.calls >= 2, "partials before the final: ${engine.calls}")
        assertTrue(engine.requests.all { it.second == "ko" })
        assertEquals(line.text, vm.transcriptText())
        vm.clear()
        assertTrue(vm.lines.isEmpty())
        coroutineContext.cancelChildren()   // the idle engine worker
    }

    @Test
    fun aStreamingEngineGetsTheAudioAsItComesAndItsFinalReplacesTheLine() = runTest {
        val engine = StubStreamingAsr()
        // 0.5 s silence, 3 s of a loud tone (speech to the energy VAD), 1.5 s silence.
        val audio = FloatArray(ASR_SAMPLE_RATE / 2) + FloatArray(3 * ASR_SAMPLE_RATE) { (0.3 * sin(2 * PI * 300 * it / 16000)).toFloat() } +
            FloatArray(3 * ASR_SAMPLE_RATE / 2)
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(StubAsrProvider(asr = { engine }), NoAudioInput, this, d, d, readAudio = { audio })
        vm.language = "ko"
        val all = mutableListOf<AsrLine>()
        vm.partialSeen = { p -> p?.let { all += it } }
        vm.transcribeFile("x.wav", paced = true)
        val seen = mutableListOf<AsrLine>()
        repeat(200) { advanceTimeBy(50); runCurrent(); vm.partial?.let { if (seen.lastOrNull() != it) seen += it } }
        advanceUntilIdle()
        assertFalse(vm.recording)
        assertNull(vm.partial)
        // Partials grew while the tone lasted: stable text plus a tentative rest, never re-transcribed.
        val updates = seen.filter { !it.streaming && it.stats != null }
        assertTrue(updates.size >= 3, "updates: $updates")
        assertTrue(updates.all { it.stableChars >= 0 && it.tentativeText.isNotEmpty() }, "$updates")
        assertTrue(updates.zipWithNext().all { (a, b) -> b.stableText.startsWith(a.stableText) }, "stable only grows: $updates")
        assertTrue(updates.last().stableText.length > updates.first().stableText.length)
        assertTrue(updates.all { it.meanAgeMs != null })
        assertEquals(1, engine.begins)
        assertEquals(1, engine.finishes)
        assertTrue(engine.updates >= 3)
        assertEquals("ko", engine.language)
        // The final replaces the line; its re-check changed shown text (the full stop): marked.
        val line = vm.lines.single()
        assertTrue(line.final && line.text.startsWith("[stub] w1") && line.text.endsWith("."), line.text)
        assertEquals(updates.last().text, line.revisedFrom)
        // At the pause the last text stayed as shown, marked finalizing, until the final replaced it.
        val fin = all.filter { it.finalizing }
        assertTrue(fin.isNotEmpty() && fin.all { it.text == updates.last().text }, "finalizing: $fin")
        assertTrue(line.meanAgeMs != null && line.latencyMs != null && line.stats != null, "$line")
        assertTrue(line.startS < 0.5 && line.endS > 3.4, "$line")
        coroutineContext.cancelChildren()
    }

    @Test
    fun aStreamedSegmentPastTheCapIsCutAtTheBreathAndTheRestGoesOn() = runTest {
        val engine = StubStreamingAsr()
        val tone = { s: Double -> FloatArray((s * ASR_SAMPLE_RATE).toInt()) { (0.3 * sin(2 * PI * 300 * it / 16000)).toFloat() } }
        // 18.5 s of speech, a 100 ms breath, 3.5 s more speech, 1.5 s silence.
        val audio = tone(18.5) + FloatArray(ASR_SAMPLE_RATE / 10) + tone(3.5) + FloatArray(3 * ASR_SAMPLE_RATE / 2)
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(StubAsrProvider(asr = { engine }), NoAudioInput, this, d, d, readAudio = { audio })
        assertEquals(12_000, vm.capMs)   // the default
        vm.capMs = 20_000                // this case's speech runs past 12 s on purpose
        vm.transcribeFile("x.wav", paced = true)
        advanceUntilIdle()
        assertEquals(2, vm.lines.size, "${vm.lines.toList()}")
        val (a, b) = vm.lines.toList()
        assertTrue(a.endS in 18.45..18.65, "cut at the breath: $a")
        assertTrue(abs(b.startS - (a.endS - 0.2)) < 0.01, "200 ms overlap: $a / $b")
        assertTrue(a.revisedFrom == null, "a cut is not a revision")
        assertTrue(b.endS > 22.0)
        assertEquals(2, engine.begins, "two segments; nothing redone (the audio a cut can remove waited)")
        assertEquals(listOf(a.text.length, b.text.length).all { it > 0 }, true)
        assertEquals(2, engine.finishes)
        coroutineContext.cancelChildren()
    }

    @Test
    fun stopWhileAStreamedSegmentFinishesKeepsTheTextShown() = runTest {
        val engine = StubStreamingAsr()
        val audio = FloatArray(ASR_SAMPLE_RATE / 2) + FloatArray(2 * ASR_SAMPLE_RATE) { (0.3 * sin(2 * PI * 300 * it / 16000)).toFloat() }
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(StubAsrProvider(asr = { engine }), NoAudioInput, this, d, d, readAudio = { audio })
        vm.transcribeFile("x.wav", paced = true)
        advanceTimeBy(2_000); runCurrent()
        assertTrue(vm.transcribing && vm.partial != null, "partial=${vm.partial}")
        vm.stop()                  // input over: the open segment is finished
        vm.cancelTranscription()   // and the user stops that too
        advanceUntilIdle()
        val line = vm.lines.single()
        assertTrue(line.stats!!.cancelled && line.text.startsWith("[stub]") && !line.text.endsWith("."), "$line")
        assertEquals(0, engine.finishes)
        assertFalse(vm.transcribing)
        coroutineContext.cancelChildren()
    }

    @Test
    fun withoutTheEnginesTheTabSaysNotInstalledAndNeverRecords() = runTest {
        val store = FakeStore()
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(CatalogAsrProvider(store), NoAudioInput, this, d, d)
        val u = vm.unavailable
        assertIs<AsrUnavailable.ModelsMissing>(u)
        assertEquals(listOf(ModelCatalog.sileroVad.id), u.ids)
        assertEquals(AsrUnavailable.ModelsMissing(listOf(ModelCatalog.qwen3asr_06b.id)), vm.asrMissing)
        vm.startMic(); vm.transcribeFile("x.wav")
        advanceUntilIdle()
        assertFalse(vm.recording)
        assertTrue(vm.lines.isEmpty() && vm.partial == null)
    }

    @Test
    fun withTheVadButNoAsrSegmentsComeWithoutText() = runTest {
        val store = FakeStore().apply { bytes[ModelCatalog.sileroVad.id] = ModelCatalog.sileroVad.downloadBytes }
        val opened = mutableListOf<VadBackend>()
        val provider = CatalogAsrProvider(store, vad = { _, b -> opened += b; StubVad() })
        val audio = FloatArray(ASR_SAMPLE_RATE / 2) + FloatArray(2 * ASR_SAMPLE_RATE) { (0.3 * sin(2 * PI * 300 * it / 16000)).toFloat() } +
            FloatArray(3 * ASR_SAMPLE_RATE / 2)
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(provider, NoAudioInput, this, d, d, readAudio = { audio })
        assertNull(vm.unavailable)
        assertEquals(AsrUnavailable.ModelsMissing(listOf(ModelCatalog.qwen3asr_06b.id)), vm.asrMissing)
        vm.vadChoice = VadBackend.CPU
        vm.transcribeFile("x.wav", paced = true)
        advanceUntilIdle()
        val line = vm.lines.single()
        assertTrue(line.vadOnly && line.text.isEmpty() && line.stats == null, "$line")
        assertTrue(line.startS < 0.5 && line.endS > 2.4)
        assertEquals(listOf(VadBackend.CPU), opened)
        assertEquals("", vm.transcriptText())
        // Another backend: the VAD is reopened at the next start.
        vm.vadChoice = VadBackend.GPU
        vm.transcribeFile("x.wav", paced = false)
        advanceUntilIdle()
        assertEquals(listOf(VadBackend.CPU, VadBackend.GPU), opened)
        assertEquals(2, vm.lines.size)
        coroutineContext.cancelChildren()
    }

    @Test
    fun partialsNeverComeFasterThanAPassTakes() {
        val seg = Segmenter(silenceMs = 800, intervalMs = 500)
        seg.minIntervalMs = 1500   // the last pass took 1.25 s
        val partials = run(seg, List(200) { 0.9f }).filter { !it.final }
        val gaps = partials.zipWithNext { a, b -> (b.audio.size - a.audio.size) * 1000 / ASR_SAMPLE_RATE }
        assertTrue(gaps.isNotEmpty() && gaps.all { it >= 1500 }, "$gaps")
    }

    @Test
    fun theVadRunsOnTheCpuWithOrWithoutTheAsr() = runTest {
        val d = StandardTestDispatcher(testScheduler)
        val withAsr = AsrViewModel(StubAsrProvider(), NoAudioInput, this, d, d)
        assertEquals(VadBackend.CPU, withAsr.vadBackend)
        val store = FakeStore().apply { bytes[ModelCatalog.sileroVad.id] = ModelCatalog.sileroVad.downloadBytes }
        val vadOnly = AsrViewModel(CatalogAsrProvider(store, vad = { _, _ -> StubVad() }), NoAudioInput, this, d, d)
        assertEquals(VadBackend.CPU, vadOnly.vadBackend)
        // vAi GPU only through the debug option (comparisons).
        withAsr.vadChoice = VadBackend.GPU
        assertEquals(VadBackend.GPU, withAsr.vadBackend)
    }
}
