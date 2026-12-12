/*=============================================================================
  Written by   (contributor)
  ASR          AsrEngine on libvai_app's Qwen3-ASR (native/src/asr_engine.h):
               the port in models/experimental/qwen3asr, FP16 by default (a
               load-time cast of the official BF16 weights). Called on the
               app's vAi thread; cancel() from any thread.
=============================================================================*/

package ai.vai.app.asr

import ai.vai.app.engine.NativeListener
import ai.vai.app.engine.VaiNative

class NativeAsr(dir: String, fp16: Boolean) : AsrEngine {
    @kotlin.concurrent.Volatile private var handle = VaiNative.asrLoad(dir, fp16)
    val loadMs: Double = VaiNative.asrLoadMs(handle)

    override fun transcribe(audio: FloatArray, language: String?, onText: (String) -> Unit): AsrResult {
        val out = VaiNative.asrTranscribe(handle, audio, languageName(language), object : NativeListener {
            override fun onToken(bytes: ByteArray) = onText(bytes.decodeToString())
        })
        return parse(out)
    }

    override val streams: Boolean get() = true

    override fun streamBegin(language: String?) = VaiNative.asrStreamBegin(handle, languageName(language))

    override fun streamPush(audio: FloatArray) = VaiNative.asrStreamPush(handle, audio)

    override fun streamPoll(onText: (String, String) -> Unit): AsrStreamUpdate =
        parseStream(VaiNative.asrStreamPoll(handle, listener(onText)))

    override fun streamFinish(onText: (String, String) -> Unit): AsrStreamUpdate =
        parseStream(VaiNative.asrStreamFinish(handle, listener(onText)))

    private fun listener(onText: (String, String) -> Unit) = object : NativeListener {
        override fun onToken(bytes: ByteArray) {
            val s = bytes.decodeToString()
            val cut = s.indexOf('\u0001')
            if (cut < 0) onText("", s) else onText(s.substring(0, cut), s.substring(cut + 1))
        }
    }

    override fun cancel() {
        val h = handle
        if (h != 0L) VaiNative.asrCancel(h)
    }

    override fun close() {
        if (handle != 0L) VaiNative.asrUnload(handle)
        handle = 0
    }

    companion object {
        /** "ko" -> "Korean", "en" -> "English" (the names the model's prompt takes), null -> detect. */
        fun languageName(code: String?) = when (code) { null -> ""; "ko" -> "Korean"; "en" -> "English"; else -> code }

        /** "language\nstats\ntext" from asrTranscribe. */
        fun parse(out: String): AsrResult {
            val parts = out.split('\n', limit = 3)
            val v = parts[1].split(',')
            fun d(i: Int) = v[i].toDouble()
            val stats = AsrStats(audioMs = d(0), encoderMs = d(1), firstTokenMs = d(2), totalMs = d(5),
                newTokens = v[6].toInt(), decodeMs = d(4), cancelled = v[7] == "1", language = parts[0])
            return AsrResult(parts.getOrElse(2) { "" }, stats)
        }

        /** "updated,revisions,segmentSec,<work>\nlanguage\nstats\nstable\u0001tentative" from asrStreamPoll/Finish. */
        fun parseStream(out: String): AsrStreamUpdate {
            val head = out.substringBefore('\n').split(',')
            val pass = parse(out.substringAfter('\n'))
            val cut = pass.text.indexOf('\u0001')
            val stable = if (cut < 0) pass.text else pass.text.substring(0, cut)
            val tentative = if (cut < 0) "" else pass.text.substring(cut + 1)
            fun i(k: Int) = head.getOrNull(k)?.toInt() ?: 0
            fun d(k: Int) = head.getOrNull(k)?.toDouble() ?: 0.0
            return AsrStreamUpdate(head[0] == "1", stable, tentative, pass.stats.language, head[1].toInt(),
                head[2].toDouble(), pass.stats, StreamWork(i(3), i(4), i(5), i(6), i(7), d(8), d(9), d(10), d(11), i(12), i(13)))
        }

        val opener: ((String, Boolean) -> AsrEngine)?
            get() = if (VaiNative.available) { dir, fp16 -> NativeAsr(dir, fp16) } else null
    }
}
