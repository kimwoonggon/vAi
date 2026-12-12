/*=============================================================================
  Written by   (contributor)
  Test         Diarization's speaker model off the device: the on-device
               conversion of the official CAM++ checkpoint (-Pvai.campplusPt,
               the .pt; skipped without it, the file is never in the repo)
               gives the catalog's model.safetensors byte for byte, the
               SHA-256 of the port's campplus-weights-convertor.py output, and
               a damaged file is refused; and CAM++ on vAi through libvai_app
               (-Pvai.campplusDir, a folder with model.safetensors, and
               -Pvai.speakerWavs: <speaker>_<anything>.wav, comma separated)
               scores the same speaker over the others, on vAi in FP32 and
               FP16 and on the CPU fallback.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.CampplusPt
import ai.vai.app.asr.NativeSpeaker
import ai.vai.app.asr.SpeakerTracker
import ai.vai.app.asr.readAudioFileDesktop
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.ModelCatalog
import java.io.File
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFails
import kotlin.test.assertTrue

class CampplusTest {
    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }

    @Test
    fun officialCheckpointGivesTheConvertersBytes() {
        val path = System.getProperty("vai.campplusPt") ?: return println("-Pvai.campplusPt not set: skipped")
        val pt = File(path)
        val spec = ModelCatalog.campplus
        assertEquals(spec.files[0].sha256, sha(pt.readBytes()))
        val out = CampplusPt.toSafetensors(pt, CampplusPt.ZH_EN)
        assertEquals(spec.converted!!.size, out.size.toLong())
        assertEquals(spec.converted!!.sha256, sha(out))
        // A truncated file fails rather than giving wrong weights.
        val cut = File.createTempFile("campplus", ".pt").apply { deleteOnExit(); writeBytes(pt.readBytes().copyOf(pt.length().toInt() / 2)) }
        assertFails { CampplusPt.toSafetensors(cut, CampplusPt.ZH_EN) }
    }

    @Test
    fun sameSpeakerScoresOverOthersOnVai() {
        val dir = System.getProperty("vai.campplusDir") ?: return println("-Pvai.campplusDir not set: skipped")
        val wavs = System.getProperty("vai.speakerWavs")?.split(",") ?: return println("-Pvai.speakerWavs not set: skipped")
        assertTrue(VaiNative.available, VaiNative.loadError ?: "")
        // vAi FP32, vAi FP16, the CPU fallback
        for ((gpu, fp16) in listOf(true to false, true to true, false to false)) {
            val engine = NativeSpeaker(dir, gpu, fp16)
            try {
                val emb = wavs.associate { w -> File(w).name.substringBefore("_") + "/" + File(w).name to
                    SpeakerTracker.normalized(engine.embed(readAudioFileDesktop(w))) }
                val same = ArrayList<Float>(); val diff = ArrayList<Float>()
                val keys = emb.keys.toList()
                for (i in keys.indices) for (j in i + 1 until keys.size) {
                    val s = SpeakerTracker.dot(emb.getValue(keys[i]), emb.getValue(keys[j]))
                    (if (keys[i].substringBefore("/") == keys[j].substringBefore("/")) same else diff) += s
                }
                println("CAM++ ${if (!gpu) "CPU" else if (fp16) "FP16" else "FP32"}: same ${same.map { "%.3f".format(it) }}, other ${diff.map { "%.3f".format(it) }}, last ${"%.1f".format(engine.lastMs)} ms")
                assertTrue(same.isNotEmpty() && diff.isNotEmpty())
                assertTrue(same.min() > diff.max() + 0.2f, "same $same, other $diff")
            } finally {
                engine.close()
            }
        }
    }
}
