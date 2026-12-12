/*=============================================================================
  Written by   (contributor)
  Chat         The LLM / VLM tabs' view of a loaded model. The desktop (and
               later Android) implementation calls libvai_app over JNI; the
               tests use a scripted fake. Every call blocks: the view-model
               makes them on its single engine thread, never the UI thread.

               Sampling is what vAi's TopKSampling node offers: temperature
               and top-k (temperature 0 = greedy). It has no top-p; the UI
               says so rather than pretending.
=============================================================================*/

package ai.vai.app.chat

import ai.vai.app.model.ModelSpec

data class GenParams(
    val temperature: Float = 0.7f,
    val topK: Int = 40,
    val maxTokens: Int = 256,
)

data class GenStats(
    val promptTokens: Int = 0,
    val newTokens: Int = 0,
    val prefillMs: Double = 0.0,
    val decodeMs: Double = 0.0,
    val stopReason: String = "",      // eos | max_tokens | stopped | context_full
    val contextUsed: Int = 0,
    val contextMax: Int = 0,
    val tokenIds: List<Int> = emptyList(),
    val residentMiB: Double = 0.0,
    val peakMiB: Double = 0.0,
    /** From the turn's start (image preprocessing and prefill included) to its first token, as the UI saw it. */
    val firstTokenMs: Double = 0.0,
    /** The whole turn as the UI saw it: image preprocessing, prefill and decode. */
    val totalMs: Double = 0.0,
) {
    val decodeTokensPerSecond: Double get() = if (decodeMs > 0 && newTokens > 1) (newTokens - 1) * 1000.0 / decodeMs else 0.0
    /** Prompt tokens (image tokens included) per second of prefill. */
    val prefillTokensPerSecond: Double get() = if (prefillMs > 0) promptTokens * 1000.0 / prefillMs else 0.0
}

interface TextEngine {
    val spec: ModelSpec
    val fp16: Boolean
    val loadMillis: Double

    /** One user turn; [onToken] gets the reply's text as it arrives (whole characters only). */
    fun generate(text: String, imagePaths: List<String>, params: GenParams, onToken: (String) -> Unit): GenStats

    /** A new conversation: the KV cache emptied, sampling back at its seed. */
    fun reset()

    fun close()
}

interface TextEngineProvider {
    /** Why [spec] cannot load here (files missing, native library absent), or null. */
    fun unavailableReason(spec: ModelSpec): String?

    /** Loads the model; [onProgress] gets the phases. Throws on failure or cancel. */
    fun load(spec: ModelSpec, fp16: Boolean, maxContext: Int, onProgress: (String) -> Unit): TextEngine

    /** Asks a running load / generation to stop at its next token or phase (any thread). */
    fun requestStop()

    /** The model's files on disk; null: not tracked here (always loadable, e.g. a stub). */
    fun installState(spec: ModelSpec): ai.vai.app.model.InstallState? = null
}

/** Whether a model's files are there: the picker marks the rest and Load is off for them. */
enum class Installed { Yes, Missing, Partial }

/**
 * Bytes -> text for a token stream: a token may end in the middle of a UTF-8 character, so the
 * tail of an incomplete sequence is held back until the next piece completes it.
 */
class Utf8StreamDecoder {
    private var pending = ByteArray(0)

    fun feed(bytes: ByteArray): String {
        val all = if (pending.isEmpty()) bytes else pending + bytes
        val cut = completePrefix(all)
        pending = all.copyOfRange(cut, all.size)
        return all.copyOfRange(0, cut).decodeToString()
    }

    /** Whatever is still held (an invalid tail comes out as U+FFFD). */
    fun flush(): String {
        val out = pending.decodeToString()
        pending = ByteArray(0)
        return out
    }

    companion object {
        /** The length of the longest prefix that does not end inside a UTF-8 sequence. */
        fun completePrefix(b: ByteArray): Int {
            val n = b.size
            // Look back at most 3 bytes for the lead byte of the last sequence.
            var i = n - 1
            var back = 0
            while (i >= 0 && back < 4) {
                val c = b[i].toInt() and 0xFF
                if (c and 0xC0 != 0x80) {   // a lead byte or ASCII
                    val need = when {
                        c < 0x80 -> 1
                        c and 0xE0 == 0xC0 -> 2
                        c and 0xF0 == 0xE0 -> 3
                        c and 0xF8 == 0xF0 -> 4
                        else -> 1           // invalid lead: let the decoder replace it
                    }
                    return if (n - i >= need) n else i
                }
                i--
                back++
            }
            return n   // only continuation bytes: not ours to hold, the decoder replaces them
        }
    }
}
