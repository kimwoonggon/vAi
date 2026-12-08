/*=============================================================================
  Written by   (contributor)
  Android      The voice tab's audio: AudioRecord on the VOICE_RECOGNITION
               source (no AGC/noise suppression tuned for calls) at 16 kHz
               mono PCM16, read 512 samples at a time on its own thread, the
               RECORD_AUDIO permission asked when first needed, nothing
               written to storage. Picked audio files are decoded with
               MediaExtractor/MediaCodec (any format the phone plays; WAV
               through the common reader) into 16 kHz mono floats.
=============================================================================*/

package ai.vai.app.android

import ai.vai.app.asr.ASR_SAMPLE_RATE
import ai.vai.app.asr.AudioInput
import ai.vai.app.asr.VAD_FRAME
import ai.vai.app.asr.Wav
import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaRecorder
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import java.io.File
import java.nio.ByteOrder

/** Construct in onCreate (it registers the permission launcher). */
class AndroidAudioInput(private val activity: ComponentActivity) : AudioInput {
    private var onPermission: ((Boolean) -> Unit)? = null
    private val launcher = activity.registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        onPermission?.invoke(ok); onPermission = null
    }
    @Volatile private var record: AudioRecord? = null
    private var thread: Thread? = null

    override fun hasPermission() =
        ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    override fun requestPermission(onResult: (Boolean) -> Unit) {
        onPermission = onResult
        launcher.launch(Manifest.permission.RECORD_AUDIO)
    }

    @SuppressLint("MissingPermission")   // checked by the view-model before start
    override fun start(onPcm: (ShortArray, Int) -> Unit, onError: (String) -> Unit): String? {
        if (!hasPermission()) return "microphone permission not granted"
        val min = AudioRecord.getMinBufferSize(ASR_SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        if (min <= 0) return "16 kHz mono recording is not supported here"
        val r = try {
            AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, ASR_SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, maxOf(min, VAD_FRAME * 2 * 8))
        } catch (e: Exception) {
            return "microphone: ${e.message ?: e}"
        }
        if (r.state != AudioRecord.STATE_INITIALIZED) { r.release(); return "microphone could not be opened" }
        r.startRecording()
        record = r
        thread = Thread({
            val buf = ShortArray(VAD_FRAME)
            while (record === r) {
                val n = r.read(buf, 0, buf.size)
                if (n > 0) onPcm(buf, n)
                else if (n < 0) { if (record === r) onError("microphone read error $n"); break }
            }
        }, "vai-mic").apply { start() }
        return null
    }

    override fun stop() {
        val r = record ?: return
        record = null
        thread?.join(500)
        thread = null
        runCatching { r.stop() }
        r.release()
    }
}

/** A picked audio file as 16 kHz mono floats. */
fun readAudioFileAndroid(path: String): FloatArray {
    val f = File(path)
    val head = f.inputStream().use { s -> ByteArray(12).also { s.read(it) } }
    if (head.decodeToString(0, 4) == "RIFF" && head.decodeToString(8, 12) == "WAVE") return Wav.decode(f.readBytes()).samples
    val ex = MediaExtractor()
    try {
        ex.setDataSource(path)
        val track = (0 until ex.trackCount).firstOrNull { ex.getTrackFormat(it).getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true }
            ?: error("no audio track in ${f.name}")
        ex.selectTrack(track)
        val fmt = ex.getTrackFormat(track)
        val codec = MediaCodec.createDecoderByType(fmt.getString(MediaFormat.KEY_MIME)!!)
        codec.configure(fmt, null, null, 0)
        codec.start()
        var rate = fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
        var channels = fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
        val out = ArrayList<Float>(rate * 30)
        val info = MediaCodec.BufferInfo()
        var inputDone = false
        var outputDone = false
        while (!outputDone) {
            if (!inputDone) {
                val i = codec.dequeueInputBuffer(10_000)
                if (i >= 0) {
                    val n = ex.readSampleData(codec.getInputBuffer(i)!!, 0)
                    if (n < 0) { codec.queueInputBuffer(i, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); inputDone = true }
                    else { codec.queueInputBuffer(i, 0, n, ex.sampleTime, 0); ex.advance() }
                }
            }
            val o = codec.dequeueOutputBuffer(info, 10_000)
            if (o == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                rate = codec.outputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
                channels = codec.outputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            } else if (o >= 0) {
                val b = codec.getOutputBuffer(o)!!.order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
                val frames = b.remaining() / channels
                for (fr in 0 until frames) {
                    var acc = 0f
                    for (c in 0 until channels) acc += b.get() / 32768f
                    out += acc / channels
                }
                codec.releaseOutputBuffer(o, false)
                if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) outputDone = true
            }
        }
        codec.stop(); codec.release()
        return Wav.resample(out.toFloatArray(), rate, ASR_SAMPLE_RATE)
    } finally {
        ex.release()
    }
}
