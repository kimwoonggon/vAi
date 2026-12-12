/*=============================================================================
  Written by   (contributor)
  ASR          A stand-in for tests and the debug-only "--ez stubAsr true"
               intent: an energy VAD and a "transcriber" that only reports
               how much audio it got, in words that say it is a stub. Never
               used by a user build without that intent.
=============================================================================*/

package ai.vai.app.asr

class StubVad(private val onDb: Float = 0.25f) : VadEngine {
    override fun probability(frame: FloatArray): Float = if (levelOf(frame) >= onDb + 0.15f) 0.95f else if (levelOf(frame) >= onDb) 0.4f else 0.02f
    override fun reset() {}
}

class StubAsr(private val tokenDelayMs: Long = 0, private val sleep: (Long) -> Unit = {}) : AsrEngine {
    @kotlin.concurrent.Volatile private var stop = false
    var calls = 0
        private set
    val requests = mutableListOf<Pair<Int, String?>>()

    override fun transcribe(audio: FloatArray, language: String?, onText: (String) -> Unit): AsrResult {
        stop = false
        calls++
        requests += audio.size to language
        val seconds = audio.size.toDouble() / ASR_SAMPLE_RATE
        val words = listOf("[stub]", " ${((seconds * 10).toInt() / 10.0)}", " s", " of", " audio")
        var n = 0
        val text = StringBuilder()
        for (w in words) {
            if (stop) break
            if (tokenDelayMs > 0) sleep(tokenDelayMs)
            text.append(w); onText(text.toString()); n++
        }
        val ms = n * tokenDelayMs.toDouble()
        return AsrResult(text.toString(), AsrStats(seconds * 1000, 0.0, tokenDelayMs.toDouble(), ms, n,
            (ms - tokenDelayMs).coerceAtLeast(0.0), cancelled = stop, language = language?.let { if (it == "ko") "Korean" else "English" } ?: "English"))
    }

    override fun cancel() { stop = true }
}

/**
 * A streaming stand-in: one word per 0.5 s of audio ("[stub] w1 w2 ..."), the last two words
 * tentative; finish() adds a full stop (a change to text shown before, as the real re-check can).
 */
class StubStreamingAsr : AsrEngine by StubAsr() {
    @kotlin.concurrent.Volatile private var stop = false
    private var samples = 0
    private var updatedAt = 0
    var begins = 0
        private set
    var polls = 0
        private set
    var updates = 0
        private set
    var finishes = 0
        private set
    var language: String? = null
        private set

    override val streams: Boolean get() = true
    override fun cancel() { stop = true }
    override fun streamBegin(language: String?) { begins++; this.language = language; samples = 0; updatedAt = 0; stop = false }
    override fun streamPush(audio: FloatArray) { samples += audio.size }

    private fun words() = listOf("[stub]") + List(samples / (ASR_SAMPLE_RATE / 2)) { "w${it + 1}" }
    private fun update(final: Boolean): AsrStreamUpdate {
        val w = words()
        val keep = if (final) w.size else maxOf(0, w.size - 2)
        val stable = w.take(keep).joinToString(" ")
        val tentative = w.drop(keep).joinToString(" ").let { if (stable.isNotEmpty() && it.isNotEmpty()) " $it" else it }
        val text = stable + tentative
        val seconds = samples.toDouble() / ASR_SAMPLE_RATE
        return AsrStreamUpdate(true, if (final) "$text." else stable, if (final) "" else tentative, "English",
            if (final) 1 else 0, seconds, AsrStats(seconds * 1000, 1.0, 1.0, 2.0, w.size, 1.0, cancelled = stop, language = "English"))
    }

    override fun streamPoll(onText: (String, String) -> Unit): AsrStreamUpdate {
        polls++
        if (samples < updatedAt + ASR_SAMPLE_RATE / 2) return update(false).copy(updated = false)
        updatedAt = samples
        updates++
        return update(false).also { onText(it.stableText, it.tentativeText) }
    }

    override fun streamFinish(onText: (String, String) -> Unit): AsrStreamUpdate {
        finishes++
        return update(true).also { onText(it.stableText, ""); samples = 0; updatedAt = 0 }
    }
}

class StubAsrProvider(
    val vad: () -> VadEngine = { StubVad() },
    val asr: () -> AsrEngine = { StubAsr() },
    /** Diarization's speaker model, or null (then diarization is not available). */
    val speaker: (() -> SpeakerEngine)? = null,
) : AsrEngineProvider {
    override fun vadUnavailable(): AsrUnavailable? = null
    override fun asrUnavailable(): AsrUnavailable? = null
    override fun openVad(backend: VadBackend) = vad()
    override fun openAsr(fp16: Boolean) = asr()
    override fun speakerUnavailable(): AsrUnavailable? = if (speaker == null) AsrUnavailable.EngineMissing else null
    override fun openSpeaker(gpu: Boolean, fp16: Boolean) = (speaker ?: error("no stub speaker"))()
    override val isStub get() = true
}
