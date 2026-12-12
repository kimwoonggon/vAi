/*=============================================================================
  Written by   (contributor)
  Test         The on-device Silero VAD conversion: the official ONNX (path in
               -Pvai.sileroOnnx; skipped without it, the file is never in the
               repo) gives the catalog's model.safetensors byte for byte, the
               SHA-256 of the port's silero-weights-convertor.py output; a
               damaged file is refused.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.SileroOnnx
import ai.vai.app.model.ModelCatalog
import java.io.File
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFails

class SileroOnnxTest {
    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }

    @Test
    fun officialOnnxGivesTheConvertersBytes() {
        val path = System.getProperty("vai.sileroOnnx") ?: return println("-Pvai.sileroOnnx not set: skipped")
        val onnx = File(path).readBytes()
        val spec = ModelCatalog.sileroVad
        assertEquals(spec.files[0].sha256, sha(onnx))
        val out = SileroOnnx.toSafetensors(onnx)
        assertEquals(spec.converted!!.size, out.size.toLong())
        assertEquals(spec.converted!!.sha256, sha(out))
        // A truncated file fails to parse rather than giving wrong weights.
        assertFails { SileroOnnx.toSafetensors(onnx.copyOf(onnx.size / 2)) }
    }
}
