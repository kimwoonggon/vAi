/*=============================================================================
  Written by   (contributor)
  Test         Diarization without CAM++: SpeakerTracker on made-up
               embeddings (a match, a new speaker, a short segment's
               inheritance, no update from a doubtful match, the speaker
               cap), and the voice tab end to end with a stub speaker model
               (tones of two pitches as two voices): labels come only from
               the segment after the option is checked, each onto its line.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.ASR_SAMPLE_RATE
import ai.vai.app.asr.AsrViewModel
import ai.vai.app.asr.NoAudioInput
import ai.vai.app.asr.SpeakerEngine
import ai.vai.app.asr.SpeakerTracker
import ai.vai.app.asr.StubAsrProvider
import ai.vai.app.asr.StubStreamingAsr
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** A unit vector at [deg] degrees in the plane of the first two of 4 dimensions. */
private fun at(deg: Double) = floatArrayOf(cos(deg * PI / 180).toFloat(), sin(deg * PI / 180).toFloat(), 0f, 0f)

/** Two voices as two pitches: the embedding is the zero-crossing rate as an angle. */
class StubSpeaker : SpeakerEngine {
    var calls = 0
    var closed = 0
    override fun close() { closed++ }
    override fun embed(samples: FloatArray): FloatArray {
        calls++
        var crossings = 0; var loud = 0
        var prev = 0f
        for (x in samples) {
            if (abs(x) < 1e-3f) continue
            if (loud > 0 && (x > 0) != (prev > 0)) crossings++
            prev = x; loud++
        }
        val zcr = crossings.toDouble() / maxOf(loud, 1)
        return at(zcr * 4 * 360)
    }
}

@OptIn(ExperimentalCoroutinesApi::class)
class SpeakerTrackerTest {
    @Test
    fun matchesNewSpeakersAndInheritance() {
        val t = SpeakerTracker(threshold = 0.5f)
        assertEquals(1, t.assign(at(0.0), 3.0).also { assertTrue(it.newSpeaker) }.speaker)
        assertEquals(1, t.assign(at(20.0), 3.0).speaker, "cos 20 deg = 0.94")
        assertEquals(2, t.assign(at(90.0), 3.0).also { assertTrue(it.newSpeaker) }.speaker)
        // A short segment is not scored: it is the previous segment's speaker, whatever it sounds like.
        val short = t.assign(at(0.0), 0.6)
        assertEquals(2, short.speaker); assertTrue(short.inherited)
        assertEquals(1, t.assign(at(-10.0), 2.5).speaker)
        assertEquals(2, t.speakerCount)
        // The first segment of a session, short and unembeddable: speaker 1 all the same.
        val u = SpeakerTracker()
        assertEquals(1, u.assign(null, 0.3).speaker)
    }

    @Test
    fun aDoubtfulMatchDoesNotMoveTheSpeaker() {
        // 55 deg: cos 0.57, over the threshold (0.5) but under threshold + margin (0.6): named, not learned.
        val t = SpeakerTracker(threshold = 0.5f, updateMargin = 0.1f)
        t.assign(at(0.0), 3.0)
        repeat(5) { assertEquals(1, t.assign(at(55.0), 3.0).speaker) }
        // Had those been learned, 70 deg (cos 0.34 to the first, 0.97 to them) would match; it is a new speaker.
        assertEquals(2, t.assign(at(70.0), 3.0).speaker)
        // A confident match shorter than updateMinS is not learned either.
        val u = SpeakerTracker(threshold = 0.5f, updateMinS = 2.0)
        u.assign(at(0.0), 3.0)
        repeat(5) { u.assign(at(30.0), 1.5) }
        assertEquals(2, u.assign(at(80.0), 3.0).speaker)
    }

    @Test
    fun recentEmbeddingsFollowADriftingVoice() {
        // A voice drifting 20 deg per segment stays one speaker: each step is close to the last ones.
        val t = SpeakerTracker(threshold = 0.7f, updateMargin = 0.1f)
        for (i in 0..6) assertEquals(1, t.assign(at(i * 20.0), 3.0).speaker, "step $i")
        assertEquals(1, t.speakerCount)
    }

    @Test
    fun theSpeakerCapNamesTheNearest() {
        val t = SpeakerTracker(threshold = 0.99f, maxSpeakers = 3)
        assertEquals(listOf(1, 2, 3), listOf(0.0, 90.0, 180.0).map { t.assign(at(it), 3.0).speaker })
        assertEquals(2, t.assign(at(80.0), 3.0).speaker)
        assertEquals(3, t.speakerCount)
    }

    @Test
    fun theVoiceTabLabelsSpeakersFromTheSegmentAfterTheOptionIsChecked() = runTest {
        val tone = { hz: Int, s: Double -> FloatArray((s * ASR_SAMPLE_RATE).toInt()) { (0.3 * sin(2 * PI * hz * it / 16000)).toFloat() } }
        val gap = { s: Double -> FloatArray((s * ASR_SAMPLE_RATE).toInt()) }
        // Three sentences: low voice, high voice, low voice again.
        val audio = gap(0.5) + tone(300, 2.5) + gap(1.5) + tone(1200, 2.5) + gap(1.5) + tone(300, 2.5) + gap(1.5) +
            tone(1200, 2.5) + gap(1.5)
        val d = StandardTestDispatcher(testScheduler)
        val speaker = StubSpeaker()
        val vm = AsrViewModel(StubAsrProvider(asr = { StubStreamingAsr() }, speaker = { speaker }), NoAudioInput, this, d, d,
            readAudio = { audio })
        assertNull(vm.speakerMissing)
        vm.transcribeFile("x.wav", paced = true)
        // Checked once the first sentence's line is there: it keeps no label, the next ones get one.
        repeat(400) {
            advanceTimeBy(50); runCurrent()
            if (vm.lines.size == 1 && !vm.diarization) vm.diarization = true
        }
        advanceUntilIdle()
        assertFalse(vm.recording)
        assertEquals(4, vm.lines.size, "${vm.lines}")
        assertNull(vm.lines[0].speaker)
        assertFalse(vm.lines[0].speakerPending)
        // (The label goes onto a line already shown: had it come first, there would be no line to label.)
        assertEquals(listOf(1, 2, 1), vm.lines.drop(1).map { it.speaker })
        assertTrue(vm.lines.none { it.speakerPending })
        assertEquals(3, speaker.calls)
        assertEquals(2, vm.speakerCount)
        assertEquals(listOf("S1", "S2", "S1"), vm.transcriptText().lines().drop(1).map { it.substringBefore(":") })
        // Diarization off: copy/share carry no speaker (the screen hides the chips the same way).
        assertTrue(vm.transcriptText(null).lines().none { it.startsWith("S1:") || it.startsWith("S2:") })
        // Names: speaker 1 named (past lines too), speaker 2 left blank keeps its number.
        assertEquals(listOf(1, 2), vm.knownSpeakers)
        vm.nameSpeaker(1, "  Alice ")
        vm.nameSpeaker(2, "")
        assertEquals(listOf("Alice", "S2", "Alice"), vm.transcriptText().lines().drop(1).map { it.substringBefore(":") })
        vm.nameSpeaker(1, "")
        assertEquals(listOf("S1", "S2", "S1"), vm.transcriptText().lines().drop(1).map { it.substringBefore(":") })
        vm.nameSpeaker(2, "Bob")
        // A new session numbers from 1 again: the old lines keep "Bob", the new session has no names.
        vm.transcribeFile("x.wav", paced = false)
        advanceUntilIdle()
        assertTrue(vm.speakerNames.isEmpty())
        assertEquals("Bob", vm.lines[2].speakerName)
        assertEquals(listOf("S1", "Bob", "S1"), vm.transcriptText().lines().drop(1).take(3).map { it.substringBefore(":") })
        coroutineContext.cancelChildren()
    }

    @Test
    fun uncheckingDiarizationUnloadsCamppAndCheckingLoadsItAgain() = runTest {
        val tone = { hz: Int, s: Double -> FloatArray((s * ASR_SAMPLE_RATE).toInt()) { (0.3 * sin(2 * PI * hz * it / 16000)).toFloat() } }
        val gap = { s: Double -> FloatArray((s * ASR_SAMPLE_RATE).toInt()) }
        val audio = gap(0.5) + tone(300, 2.5) + gap(1.5) + tone(1200, 2.5) + gap(1.5)
        val d = StandardTestDispatcher(testScheduler)
        val made = mutableListOf<StubSpeaker>()
        val vm = AsrViewModel(StubAsrProvider(asr = { StubStreamingAsr() }, speaker = { StubSpeaker().also { made += it } }),
            NoAudioInput, this, d, d, readAudio = { audio })
        vm.diarization = true
        vm.transcribeFile("x.wav", paced = false)
        advanceUntilIdle()
        assertEquals(1, made.size)
        assertEquals(2, made[0].calls)
        vm.diarization = false
        advanceUntilIdle()
        assertEquals(1, made[0].closed, "unloaded when unchecked")
        // Off: a new file runs no CAM++ and loads none.
        vm.transcribeFile("x.wav", paced = false)
        advanceUntilIdle()
        assertEquals(1, made.size)
        assertTrue(vm.lines.takeLast(2).all { it.speaker == null && !it.speakerPending })
        // On again: loaded again.
        vm.diarization = true
        vm.transcribeFile("x.wav", paced = false)
        advanceUntilIdle()
        assertEquals(2, made.size)
        assertEquals(2, made[1].calls)
        coroutineContext.cancelChildren()
    }

    @Test
    fun whenVaiCannotLoadTheSpeakerModelTheCpuFallbackRuns() = runTest {
        val speaker = StubSpeaker()
        val opened = mutableListOf<Boolean>()
        val base = StubAsrProvider(asr = { StubStreamingAsr() })
        val provider = object : ai.vai.app.asr.AsrEngineProvider by base {
            override fun speakerUnavailable(): ai.vai.app.asr.AsrUnavailable? = null
            override fun openSpeaker(gpu: Boolean, fp16: Boolean): SpeakerEngine {
                opened += gpu
                if (gpu) error("no Vulkan device")
                return speaker
            }
        }
        val tone = FloatArray(ASR_SAMPLE_RATE / 2) + FloatArray(5 * ASR_SAMPLE_RATE / 2) { (0.3 * sin(2 * PI * 300 * it / 16000)).toFloat() } +
            FloatArray(3 * ASR_SAMPLE_RATE / 2)
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(provider, NoAudioInput, this, d, d, readAudio = { tone })
        vm.diarization = true
        vm.transcribeFile("x.wav", paced = false)
        advanceUntilIdle()
        assertEquals(listOf(true, false), opened)
        assertTrue(vm.speakerOnCpu)
        assertNull(vm.error)
        assertEquals(listOf(1), vm.lines.map { it.speaker })
        coroutineContext.cancelChildren()
    }

    @Test
    fun withoutASpeakerModelTheOptionStaysOff() = runTest {
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(StubAsrProvider(asr = { StubStreamingAsr() }), NoAudioInput, this, d, d)
        assertTrue(vm.speakerMissing != null)
        coroutineContext.cancelChildren()
    }
}
