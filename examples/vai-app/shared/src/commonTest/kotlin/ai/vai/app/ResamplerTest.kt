/*=============================================================================
  Written by   (contributor)
  Test         The windowed-sinc resampler: a speech-band tone keeps its shape
               (48 and 44.1 kHz down, 8 kHz up, against the exact sine), a
               tone above the new Nyquist is removed instead of folding into
               the speech band (where the linear interpolator leaves it), DC
               passes exactly, and the output length is the rate ratio.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.Resampler
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ResamplerTest {
    private fun tone(hz: Double, rate: Int, seconds: Double, amp: Double = 0.5) =
        FloatArray((rate * seconds).toInt()) { (amp * sin(2 * PI * hz * it / rate)).toFloat() }

    /** Largest error against the exact sine, away from the edges (where the window is cut). */
    private fun maxError(y: FloatArray, hz: Double, rate: Int, amp: Double = 0.5): Double {
        var e = 0.0
        for (i in 400 until y.size - 400) e = maxOf(e, abs(y[i] - amp * sin(2 * PI * hz * i / rate)))
        return e
    }

    private fun rms(y: FloatArray): Double = sqrt(y.drop(400).dropLast(400).sumOf { it.toDouble() * it } / (y.size - 800))

    @Test
    fun speechBandTonesKeepTheirShape() {
        for (from in listOf(48_000, 44_100, 22_050)) {
            for (hz in listOf(200.0, 1000.0, 3400.0, 6000.0)) {
                val y = Resampler.resample(tone(hz, from, 1.0), from, 16_000)
                assertEquals((from * 1.0).toLong() * 16_000 / from, y.size.toLong())
                val e = maxError(y, hz, 16_000)
                assertTrue(e < 2e-3, "$from Hz -> 16 kHz, $hz Hz tone: max error $e")
            }
        }
        val up = Resampler.resample(tone(500.0, 8_000, 1.0), 8_000, 16_000)
        assertTrue(maxError(up, 500.0, 16_000) < 2e-3)
    }

    @Test
    fun aboveTheNewNyquistIsRemovedNotFolded() {
        // 10 kHz at 48 kHz would fold to 6 kHz at 16 kHz: the linear interpolator keeps a lot of it.
        val x = tone(10_000.0, 48_000, 1.0)
        val sinc = rms(Resampler.resample(x, 48_000, 16_000))
        val linear = rms(FloatArray(16_000) { i ->
            val t = i * 3.0; val j = t.toInt(); x[j]   // what point sampling (linear at a whole step) gives
        })
        assertTrue(sinc < 0.5 / sqrt(2.0) * 1e-3, "sinc leaves rms $sinc (> -60 dB)")
        assertTrue(linear > 0.1, "the naive path keeps the alias: $linear")
    }

    @Test
    fun dcPassesExactly() {
        val y = Resampler.resample(FloatArray(4800) { 0.25f }, 48_000, 16_000)
        assertTrue(y.all { abs(it - 0.25f) < 1e-6 })
    }
}
