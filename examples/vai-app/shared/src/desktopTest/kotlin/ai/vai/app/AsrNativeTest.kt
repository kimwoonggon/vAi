/*=============================================================================
  Written by   (contributor)
  Test         The voice tab end to end on the real engines (libvai_app:
               Silero VAD and Qwen3-ASR 0.6B FP16) at real-time pace: WAVs
               through the app's frames, segmenter and job queue, with the
               VAD on vAi and on the CPU. Prints every final line (text,
               language, timings, end-of-speech latency) to compare the two
               VAD backends while the ASR runs (streamed: StreamingSession),
               and a streamed clip's finish() against the offline pass. Needs -Pvai.sileroDir,
               -Pvai.qwenDir (model.safetensors + tokenizer.json) and
               -Pvai.asrWavs; skipped otherwise.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.ASR_SAMPLE_RATE
import ai.vai.app.asr.AsrViewModel
import ai.vai.app.asr.CatalogAsrProvider
import ai.vai.app.asr.NativeAsr
import ai.vai.app.asr.NativeVad
import ai.vai.app.asr.NoAudioInput
import ai.vai.app.asr.VadBackend
import ai.vai.app.asr.readAudioFileDesktop
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.ModelStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class AsrNativeTest {
    @Test
    fun realEnginesAtRealTimePace() {
        val vadDir = System.getProperty("vai.sileroDir") ?: return println("-Pvai.sileroDir not set: skipped")
        val qwenDir = System.getProperty("vai.qwenDir") ?: return println("-Pvai.qwenDir not set: skipped")
        val wavs = System.getProperty("vai.asrWavs")?.split(",") ?: return println("-Pvai.asrWavs not set: skipped")
        assertTrue(VaiNative.available, VaiNative.loadError ?: "")
        val store = FakeStore().apply {
            bytes[ModelCatalog.sileroVad.id] = ModelCatalog.sileroVad.downloadBytes
            bytes[ModelCatalog.qwen3asr_06b.id] = ModelCatalog.qwen3asr_06b.downloadBytes
        }
        val uiThread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val engine = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val vadThread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val scope = CoroutineScope(SupervisorJob() + uiThread)
        val vm = AsrViewModel(CatalogAsrProvider(store, vad = { _, b -> NativeVad(vadDir, b) }, asr = { _, f -> NativeAsr(qwenDir, f) }),
            NoAudioInput, scope, engine, vadThread, readAudio = { readAudioFileDesktop(it) })
        runBlocking {
            for (wav in wavs) for (b in listOf(VadBackend.GPU, VadBackend.CPU)) {
                withContext(uiThread) { vm.vadChoice = b; vm.clear(); vm.transcribeFile(wav, paced = true) }
                delay(500)
                while (withContext(uiThread) { vm.recording || vm.transcribing || vm.partial != null || vm.loading }) delay(100)
                withContext(uiThread) {
                    vm.error?.let { error(it) }
                    for (l in vm.lines) {
                        val s = l.stats!!
                        println("%s %s %.3f-%.3f [%s] latency %s ms mean age %s ms | audio %.0f enc %.0f ttft %.0f %.1f tok/s rtf %.3f | %s".format(
                            wav.substringAfterLast('/'), b, l.startS, l.endS, l.language, l.latencyMs?.let { "%.0f".format(it) }, l.meanAgeMs?.let { "%.0f".format(it) },
                            s.audioMs, s.encoderMs, s.firstTokenMs, s.tokensPerSecond, s.rtf, l.text))
                    }
                    println("  vad %.3f ms/frame, last pass %.0f ms".format(vm.vadFrameMs, vm.lastPassMs))
                    assertTrue(vm.lines.isNotEmpty() && vm.lines.all { it.text.isNotBlank() })
                }
            }
            withContext(uiThread) { vm.releaseModel() }
        }
        scope.cancel(); uiThread.close(); engine.close(); vadThread.close()
    }

    /** The clips back to back as one 30 s segment, streamed: an update's cost by segment length stays flat. */
    @Test
    fun streamedUpdateCostStaysFlatUpToThirtySeconds() {
        val qwenDir = System.getProperty("vai.qwenDir") ?: return println("-Pvai.qwenDir not set: skipped")
        val wavs = System.getProperty("vai.asrWavs")?.split(",") ?: return println("-Pvai.asrWavs not set: skipped")
        val clips = wavs.map { readAudioFileDesktop(it) }
        var audio = FloatArray(0)
        while (audio.size < 30 * ASR_SAMPLE_RATE) for (c in clips) audio += c
        audio = audio.copyOf(30 * ASR_SAMPLE_RATE)
        val asr = NativeAsr(qwenDir, true)
        try {
            asr.streamBegin("Korean")
            val cost = mutableListOf<Pair<Double, Double>>()   // segment s, update ms
            var i = 0
            while (i < audio.size) {
                val n = minOf(ASR_SAMPLE_RATE / 10, audio.size - i)
                asr.streamPush(audio.copyOfRange(i, i + n)); i += n
                val u = asr.streamPoll { _, _ -> }
                if (u.updated) cost += u.segmentS to u.stats.totalMs
            }
            val f = asr.streamFinish { _, _ -> }
            fun mean(a: Double, b: Double) = cost.filter { it.first >= a && it.first < b }.map { it.second }.average()
            val buckets = listOf(0.0 to 5.0, 5.0 to 10.0, 10.0 to 15.0, 15.0 to 20.0, 20.0 to 25.0, 25.0 to 30.1)
            for ((a, b) in buckets) println("update cost %4.0f-%2.0f s: mean %.0f ms, worst %.0f ms".format(a, b, mean(a, b),
                cost.filter { it.first >= a && it.first < b }.maxOf { it.second }))
            println("final over 30 s: %.0f ms; %d updates".format(f.stats.totalMs, cost.size))
            assertTrue(mean(20.0, 30.1) < 2.0 * mean(5.0, 10.0), "update cost grows with the segment")
        } finally {
            asr.close()
        }
    }

    /** A clip streamed in 0.1 s pieces, polled after each: stable text only grows; finish() = transcribe(). */
    @Test
    fun streamedFinishIsTheOfflineText() {
        val qwenDir = System.getProperty("vai.qwenDir") ?: return println("-Pvai.qwenDir not set: skipped")
        val wavs = System.getProperty("vai.asrWavs")?.split(",") ?: return println("-Pvai.asrWavs not set: skipped")
        assertTrue(VaiNative.available, VaiNative.loadError ?: "")
        val asr = NativeAsr(qwenDir, true)
        try {
            for (wav in wavs) {
                val audio = readAudioFileDesktop(wav)
                val offline = asr.transcribe(audio, null) {}
                asr.streamBegin(null)
                var stable = ""
                var updates = 0
                var i = 0
                while (i < audio.size) {
                    val n = minOf(ASR_SAMPLE_RATE / 10, audio.size - i)
                    asr.streamPush(audio.copyOfRange(i, i + n)); i += n
                    val u = asr.streamPoll { _, _ -> }
                    if (!u.updated) continue
                    updates++
                    assertTrue(u.stableText.startsWith(stable), "stable text taken back: '$stable' -> '${u.stableText}'")
                    stable = u.stableText
                }
                var tokens = 0
                val f = asr.streamFinish { _, _ -> tokens++ }
                println("%s: %d updates, final %.0f ms, revisions %d | %s".format(wav.substringAfterLast('/'), updates,
                    f.stats.totalMs, f.revisions, f.text))
                assertTrue(updates >= 2)
                assertEquals(offline.text, f.text)
                assertEquals("", f.tentativeText)
            }
        } finally {
            asr.close()
        }
    }
}
