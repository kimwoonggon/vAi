/*=============================================================================
  Written by   (contributor)
  Test         The voice tab on the real Silero VAD (libvai_app, the port in
               models/experimental/silerovad): WAVs through the app's own
               frames and segmenter on vAi and on the CPU fallback; both give
               the same segments, printed as the port's demo prints them, to
               compare with demo-silerovad. Needs -Pvai.sileroDir (a folder
               with model.safetensors) and -Pvai.vadWavs (comma separated);
               skipped otherwise.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.AsrViewModel
import ai.vai.app.asr.NativeVad
import ai.vai.app.asr.NoAudioInput
import ai.vai.app.asr.CatalogAsrProvider
import ai.vai.app.asr.VadBackend
import ai.vai.app.asr.readAudioFileDesktop
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.ModelCatalog
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class SileroNativeTest {
    @Test
    fun segmentsOnVaiAndCpuMatch() = runTest(timeout = kotlin.time.Duration.parse("5m")) {
        val dir = System.getProperty("vai.sileroDir") ?: return@runTest println("-Pvai.sileroDir not set: skipped")
        val wavs = System.getProperty("vai.vadWavs")?.split(",") ?: return@runTest println("-Pvai.vadWavs not set: skipped")
        assertTrue(VaiNative.available, VaiNative.loadError ?: "")
        val store = FakeStore().apply { bytes[ModelCatalog.sileroVad.id] = ModelCatalog.sileroVad.downloadBytes }
        val d = StandardTestDispatcher(testScheduler)
        val vm = AsrViewModel(CatalogAsrProvider(store, vad = { _, b -> NativeVad(dir, b) }), NoAudioInput, this, d, d,
            readAudio = { readAudioFileDesktop(it) })
        for (wav in wavs) {
            val seen = VadBackend.entries.associateWith { b ->
                vm.vadChoice = b
                vm.clear()
                vm.transcribeFile(wav, paced = false)
                advanceUntilIdle()
                val segs = vm.lines.map { "%.3f - %.3f s".format(it.startS, it.endS) }
                println("$wav ${b.name}: ${segs.joinToString("; ")}  (${"%.3f".format(vm.vadFrameMs)} ms/frame, load ${vm.vadLoadMs?.let { "%.1f".format(it) }} ms)")
                segs
            }
            assertEquals(seen[VadBackend.GPU], seen[VadBackend.CPU], wav)
        }
        vm.releaseModel()
        coroutineContext.cancelChildren()
    }
}
