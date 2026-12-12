/*=============================================================================
  Written by   (contributor)
  ASR          Sample-rate conversion for picked audio files (44.1 / 48 kHz
               and others to 16 kHz): a Blackman-windowed sinc low-pass
               evaluated at every output instant (band-limited interpolation),
               cut off just under the lower Nyquist, 24 zero crossings each
               side, each output normalised by its taps' sum so DC passes
               exactly. A linear interpolator aliases what lies above 8 kHz
               into the speech band, which was enough to flip a near-tie
               token in the port's checks; this keeps it out (> 60 dB).
=============================================================================*/

package ai.vai.app.asr

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.min
import kotlin.math.sin

object Resampler {
    private const val ZEROS = 24
    private const val ROLLOFF = 0.94   // of the lower Nyquist: the transition band ends at it

    fun resample(x: FloatArray, from: Int, to: Int): FloatArray {
        require(from > 0 && to > 0)
        if (from == to || x.isEmpty()) return x
        val ratio = to.toDouble() / from
        val fc = 0.5 * min(1.0, ratio) * ROLLOFF      // cycles per input sample
        val half = ZEROS / (2 * fc)                   // filter half-width, input samples
        val n = (x.size.toLong() * to / from).toInt()
        val out = FloatArray(n)
        for (i in 0 until n) {
            val t = i / ratio
            val k0 = maxOf(0, floor(t - half).toInt() + 1)
            val k1 = minOf(x.size - 1, floor(t + half).toInt())
            var acc = 0.0
            var wsum = 0.0
            for (k in k0..k1) {
                val u = t - k
                val a = 2 * PI * fc * u
                val sinc = if (kotlin.math.abs(a) < 1e-9) 1.0 else sin(a) / a
                val wx = u / half
                val w = 0.42 + 0.5 * cos(PI * wx) + 0.08 * cos(2 * PI * wx)
                val h = sinc * w
                acc += x[k] * h
                wsum += h
            }
            out[i] = if (wsum != 0.0) (acc / wsum).toFloat() else 0f
        }
        return out
    }
}
