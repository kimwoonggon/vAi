/*=============================================================================
  Written by   (contributor)
  ASR          Reads a WAV file (PCM 8/16/24/32-bit or 32-bit float, any rate,
               any channel count) into 16 kHz mono floats: channels averaged,
               rate converted by linear interpolation (enough for speech into
               an ASR front end that low-passes again).
=============================================================================*/

package ai.vai.app.asr

object Wav {
    class Audio(val samples: FloatArray, val sourceRate: Int, val channels: Int) {
        val seconds: Double get() = samples.size.toDouble() / ASR_SAMPLE_RATE
    }

    fun decode(bytes: ByteArray): Audio {
        fun u16(o: Int) = (bytes[o].toInt() and 0xFF) or ((bytes[o + 1].toInt() and 0xFF) shl 8)
        fun u32(o: Int) = u16(o) or (u16(o + 2) shl 16)
        fun tag(o: Int) = bytes.decodeToString(o, o + 4)
        require(bytes.size >= 12 && tag(0) == "RIFF" && tag(8) == "WAVE") { "not a WAV file (RIFF/WAVE)" }
        var o = 12
        var format = 0; var channels = 0; var rate = 0; var bits = 0
        var dataOff = -1; var dataLen = 0
        while (o + 8 <= bytes.size) {
            val id = tag(o); val len = u32(o + 4); val body = o + 8
            when (id) {
                "fmt " -> {
                    format = u16(body); channels = u16(body + 2); rate = u32(body + 4); bits = u16(body + 14)
                    if (format == 0xFFFE && len >= 26) format = u16(body + 24)   // WAVE_FORMAT_EXTENSIBLE: the sub-format
                }
                "data" -> { dataOff = body; dataLen = minOf(len, bytes.size - body); break }
            }
            o = body + len + (len and 1)
        }
        require(dataOff >= 0 && channels > 0 && rate > 0) { "WAV without fmt/data" }
        require(format == 1 || format == 3) { "WAV format $format is not PCM or float" }
        val bps = bits / 8
        val frames = dataLen / (bps * channels)
        val mono = FloatArray(frames)
        for (f in 0 until frames) {
            var acc = 0f
            for (c in 0 until channels) {
                val p = dataOff + (f * channels + c) * bps
                acc += when {
                    format == 3 && bits == 32 -> Float.fromBits(u32(p))
                    bits == 8 -> ((bytes[p].toInt() and 0xFF) - 128) / 128f
                    bits == 16 -> (u16(p).toShort()) / 32768f
                    bits == 24 -> (((bytes[p].toInt() and 0xFF) or ((bytes[p + 1].toInt() and 0xFF) shl 8) or
                        (bytes[p + 2].toInt() shl 16))) / 8_388_608f
                    bits == 32 -> u32(p) / 2_147_483_648f
                    else -> throw IllegalArgumentException("WAV with $bits-bit samples")
                }
            }
            mono[f] = acc / channels
        }
        return Audio(resample(mono, rate, ASR_SAMPLE_RATE), rate, channels)
    }

    fun resample(x: FloatArray, from: Int, to: Int): FloatArray = Resampler.resample(x, from, to)

    /** 16-bit PCM mono WAV bytes (tests and the stub). */
    fun encode16(samples: FloatArray, rate: Int = ASR_SAMPLE_RATE): ByteArray {
        val data = samples.size * 2
        val b = ByteArray(44 + data)
        fun put16(o: Int, v: Int) { b[o] = v.toByte(); b[o + 1] = (v shr 8).toByte() }
        fun put32(o: Int, v: Int) { put16(o, v and 0xFFFF); put16(o + 2, v ushr 16) }
        fun putTag(o: Int, s: String) { s.encodeToByteArray().copyInto(b, o) }
        putTag(0, "RIFF"); put32(4, 36 + data); putTag(8, "WAVE")
        putTag(12, "fmt "); put32(16, 16); put16(20, 1); put16(22, 1); put32(24, rate); put32(28, rate * 2); put16(32, 2); put16(34, 16)
        putTag(36, "data"); put32(40, data)
        for (i in samples.indices) put16(44 + i * 2, (samples[i].coerceIn(-1f, 1f) * 32767).toInt())
        return b
    }
}
