/*=============================================================================
  Written by   (contributor)
  Test         readAiff on AIFF-C as macOS writes it ("twos", big-endian PCM16,
               22.05 kHz), built here: 1 s of a 440 Hz tone comes back as 1 s
               at 16 kHz with its peak; non-AIFF bytes give null.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.readAiff
import java.io.ByteArrayOutputStream
import java.io.DataOutputStream
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class AiffReadTest {
    private fun aifc(rate: Int, samples: ShortArray): ByteArray {
        val comm = ByteArrayOutputStream().also { DataOutputStream(it).apply {
            writeShort(1); writeInt(samples.size); writeShort(16)
            // 80-bit extended: exponent and the integer-bit mantissa.
            val e = 31 - Integer.numberOfLeadingZeros(rate)   // rate = 1.xxx * 2^e
            writeShort(16383 + e); writeLong(rate.toLong() shl (63 - e))
            writeBytes("twos"); writeByte(0); writeByte(0)
        } }.toByteArray()
        val ssnd = ByteArrayOutputStream().also { DataOutputStream(it).apply { writeInt(0); writeInt(0); samples.forEach { s -> writeShort(s.toInt()) } } }.toByteArray()
        val body = ByteArrayOutputStream().also { DataOutputStream(it).apply {
            writeBytes("AIFC")
            writeBytes("COMM"); writeInt(comm.size); write(comm); if (comm.size % 2 == 1) writeByte(0)
            writeBytes("SSND"); writeInt(ssnd.size); write(ssnd)
        } }.toByteArray()
        return ByteArrayOutputStream().also { DataOutputStream(it).apply { writeBytes("FORM"); writeInt(body.size); write(body) } }.toByteArray()
    }

    @Test
    fun aifcTwos() {
        val tone = ShortArray(22050) { (sin(2 * PI * 440 * it / 22050.0) * 16000).toInt().toShort() }
        val out = readAiff(aifc(22050, tone))!!
        assertTrue(abs(out.size - 16000) <= 2, "1 s at 16 kHz: ${out.size}")
        val peak = out.maxOf { abs(it) }
        assertTrue(peak in 0.45f..0.52f, "peak $peak")
        assertNull(readAiff("RIFF....WAVE".toByteArray()))
        assertEquals(null, readAiff(ByteArray(3)))
    }
}
