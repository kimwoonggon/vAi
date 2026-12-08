/*=============================================================================
  Written by   (contributor)
  ASR          Desktop audio: the default microphone through Java Sound at
               16 kHz mono PCM16 (macOS asks for the microphone the first
               time), read 512 samples at a time on its own thread; audio
               files through AudioSystem (WAV, AIFF, AU), else the common WAV
               reader, into 16 kHz mono floats.
=============================================================================*/

package ai.vai.app.asr

import java.io.File
import javax.sound.sampled.AudioFormat
import javax.sound.sampled.AudioSystem
import javax.sound.sampled.TargetDataLine

class DesktopAudioInput : AudioInput {
    @Volatile private var line: TargetDataLine? = null
    private var thread: Thread? = null

    @Volatile private var opening = false

    override fun start(onPcm: (ShortArray, Int) -> Unit, onError: (String) -> Unit): String? {
        val format = AudioFormat(ASR_SAMPLE_RATE.toFloat(), 16, 1, true, false)
        // Opened on the reader's own thread: the first open waits for macOS's microphone
        // question (TCC), and must not hold the UI thread meanwhile.
        opening = true
        thread = Thread({
            val l = try {
                AudioSystem.getTargetDataLine(format).also { it.open(format, VAD_FRAME * 2 * 8); it.start() }
            } catch (e: Exception) {
                opening = false
                onError("microphone: ${e.message ?: e}")
                return@Thread
            }
            if (!opening) { runCatching { l.stop(); l.close() }; return@Thread }   // stopped while it opened
            opening = false
            line = l
            val bytes = ByteArray(VAD_FRAME * 2)
            val pcm = ShortArray(VAD_FRAME)
            try {
                while (line === l) {
                    val n = l.read(bytes, 0, bytes.size)
                    if (n <= 0) continue
                    val count = n / 2
                    for (i in 0 until count) pcm[i] = ((bytes[2 * i].toInt() and 0xFF) or (bytes[2 * i + 1].toInt() shl 8)).toShort()
                    onPcm(pcm, count)
                }
            } catch (e: Exception) {
                if (line === l) onError("microphone: ${e.message ?: e}")
            }
        }, "vai-mic").apply { isDaemon = true; start() }
        return null
    }

    override fun stop() {
        opening = false
        val l = line ?: return
        line = null
        runCatching { l.stop(); l.close() }
        thread?.join(500)
        thread = null
    }
}

/** An audio file as 16 kHz mono floats: Java Sound's readers first (WAV/AIFF/AU), then the WAV parser. */
fun readAudioFileDesktop(path: String): FloatArray {
    val f = File(path)
    return runCatching {
        AudioSystem.getAudioInputStream(f).use { src ->
            val target = AudioFormat(AudioFormat.Encoding.PCM_SIGNED, src.format.sampleRate, 16, src.format.channels,
                2 * src.format.channels, src.format.sampleRate, false)
            AudioSystem.getAudioInputStream(target, src).use { pcm ->
                val bytes = pcm.readAllBytes()
                val ch = target.channels
                val frames = bytes.size / (2 * ch)
                val mono = FloatArray(frames) { fr ->
                    var acc = 0f
                    for (c in 0 until ch) {
                        val o = (fr * ch + c) * 2
                        acc += ((bytes[o].toInt() and 0xFF) or (bytes[o + 1].toInt() shl 8)).toShort() / 32768f
                    }
                    acc / ch
                }
                Wav.resample(mono, target.sampleRate.toInt(), ASR_SAMPLE_RATE)
            }
        }
    }.getOrElse {
        val bytes = f.readBytes()
        readAiff(bytes) ?: Wav.decode(bytes).samples
    }
}

/**
 * AIFF and AIFF-C (what macOS's `say -o` writes; Java Sound reads neither AIFF-C nor its
 * "twos"/"sowt" PCM) into 16 kHz mono floats: 16-bit PCM, any rate and channel count. Null
 * when it is not one.
 */
fun readAiff(b: ByteArray): FloatArray? {
    fun u32(o: Int) = ((b[o].toInt() and 0xFF) shl 24) or ((b[o + 1].toInt() and 0xFF) shl 16) or
        ((b[o + 2].toInt() and 0xFF) shl 8) or (b[o + 3].toInt() and 0xFF)
    fun u16(o: Int) = ((b[o].toInt() and 0xFF) shl 8) or (b[o + 1].toInt() and 0xFF)
    fun tag(o: Int) = String(b, o, 4, Charsets.US_ASCII)
    if (b.size < 12 || tag(0) != "FORM" || (tag(8) != "AIFF" && tag(8) != "AIFC")) return null
    var channels = 0; var bits = 0; var rate = 0.0; var little = false
    var data = -1; var dataLen = 0
    var o = 12
    while (o + 8 <= b.size) {
        val id = tag(o); val len = u32(o + 4); val body = o + 8
        when (id) {
            "COMM" -> {
                channels = u16(body); bits = u16(body + 6)
                // 80-bit IEEE extended sample rate.
                val exp = (u16(body + 8) and 0x7FFF) - 16383
                var mant = 0L
                for (i in 0 until 8) mant = (mant shl 8) or (b[body + 10 + i].toLong() and 0xFF)
                rate = (mant ushr 11).toDouble() * Math.pow(2.0, (exp - 52).toDouble())
                if (tag(8) == "AIFC" && len >= 22) {
                    val comp = tag(body + 18)
                    if (comp == "sowt") little = true else if (comp != "NONE" && comp != "twos") return null
                }
            }
            "SSND" -> { val offset = u32(body); data = body + 8 + offset; dataLen = len - 8 - offset }
        }
        o = body + len + (len and 1)
    }
    if (data < 0 || bits != 16 || channels < 1 || rate <= 0) return null
    val frames = minOf(dataLen, b.size - data) / (2 * channels)
    val mono = FloatArray(frames) { fr ->
        var acc = 0f
        for (c in 0 until channels) {
            val p = data + (fr * channels + c) * 2
            val v = if (little) (b[p].toInt() and 0xFF) or (b[p + 1].toInt() shl 8) else (b[p].toInt() shl 8) or (b[p + 1].toInt() and 0xFF)
            acc += v.toShort() / 32768f
        }
        acc / channels
    }
    return Wav.resample(mono, Math.round(rate).toInt(), ASR_SAMPLE_RATE)
}
