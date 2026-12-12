/*=============================================================================
  Written by   (contributor)
  ASR          What the voice tab needs from the engines, so the screen and
               the pipeline are built before the vAi ports land:
                 VadEngine  one 512-sample (32 ms, 16 kHz) frame in, the
                            speech probability out (Silero VAD)
                 AsrEngine  a segment of 16 kHz mono audio in, the text out
                            token by token, with its timings (Qwen3-ASR)
               A provider says whether both can run here; until the native
               engines are in this build it says why not and the screen shows
               "model not installed". Only tests (and a debug-only intent)
               use the stub.
=============================================================================*/

package ai.vai.app.asr

/** Audio the pipeline works with: 16 kHz, mono, float in [-1, 1]. */
const val ASR_SAMPLE_RATE = 16_000

/** One VAD frame: 512 samples, 32 ms at 16 kHz (Silero's 16 kHz window). */
const val VAD_FRAME = 512

/** Where Silero VAD runs: the plain C++ network on the CPU (the app's choice everywhere) or vAi (debug comparisons). */
enum class VadBackend { GPU, CPU }

interface VadEngine : AutoCloseable {
    /** True when its calls must run on the app's one vAi thread (the GPU backend). */
    val usesEngineThread: Boolean get() = false

    /** Speech probability of one [VAD_FRAME]-sample frame; the engine keeps its recurrent state. */
    fun probability(frame: FloatArray): Float

    /** Back to the start state (a new recording). */
    fun reset()

    override fun close() {}
}

/** One transcription's timings (wall clock on the worker). */
data class AsrStats(
    val audioMs: Double,
    /** Audio encoder (features + encoder), before the decoder's prefill. */
    val encoderMs: Double,
    val firstTokenMs: Double,
    val totalMs: Double,
    val newTokens: Int,
    /** Decode time after the first token. */
    val decodeMs: Double,
    val cancelled: Boolean = false,
    /** The language the model named ("Korean", …), or the forced one; "" when none. */
    val language: String = "",
) {
    val tokensPerSecond: Double get() = if (decodeMs > 0 && newTokens > 1) (newTokens - 1) * 1000.0 / decodeMs else 0.0
    /** Real-time factor: processing time over audio length (below 1 is faster than real time). */
    val rtf: Double get() = if (audioMs > 0) totalMs / audioMs else 0.0
}

interface AsrEngine : AutoCloseable {
    /**
     * Transcribes [audio] (16 kHz mono) from its start. [language] is "ko", "en", … or null to
     * detect it. [onText] gets the transcript so far after each token that changes it (whole
     * characters; the model's "language X" head is not part of it). Returns the final text in
     * [AsrResult]. Blocking; runs on the engine's worker. [cancel] from another thread ends it early.
     */
    fun transcribe(audio: FloatArray, language: String?, onText: (String) -> Unit): AsrResult

    /** Ends the running [transcribe] soon (its stats say cancelled). */
    fun cancel()

    /**
     * True when the engine streams a segment incrementally ([streamBegin] .. [streamFinish]):
     * each update redoes only what the new audio changed and says which text is stable.
     */
    val streams: Boolean get() = false

    /** A new segment (any open one is dropped). [language] as in [transcribe]. */
    fun streamBegin(language: String?): Unit = throw UnsupportedOperationException("no streaming")

    /** The segment's next samples (16 kHz mono). */
    fun streamPush(audio: FloatArray): Unit = throw UnsupportedOperationException("no streaming")

    /**
     * An update once enough new audio is in (0.5 s), else the last one with updated false.
     * [onText] gets (stable, tentative) after each new token. Blocking, on the engine's worker.
     */
    fun streamPoll(onText: (String, String) -> Unit): AsrStreamUpdate = throw UnsupportedOperationException("no streaming")

    /**
     * The segment's last update over all its audio, every id checked again (the offline text,
     * so it may change a near tie already shown as stable); then the session is empty.
     */
    fun streamFinish(onText: (String, String) -> Unit): AsrStreamUpdate = throw UnsupportedOperationException("no streaming")

    override fun close() {}
}

class AsrResult(val text: String, val stats: AsrStats)

data class StreamWork(
    val checked: Int = 0, val kept: Int = 0, val decoded: Int = 0,
    val windowsEncoded: Int = 0, val windowsReused: Int = 0,
    val melMs: Double = 0.0, val encodeMs: Double = 0.0, val prefillMs: Double = 0.0, val decodeMs: Double = 0.0,
    /** Drafts from the text so far checked in one forward each, and the draft ids they kept. */
    val draftForwards: Int = 0, val draftAccepted: Int = 0,
)

/** One streaming update: stable text (will not change during the segment) and the tentative rest. */
data class AsrStreamUpdate(
    val updated: Boolean,
    val stableText: String,
    val tentativeText: String,
    val language: String,
    /** Stable text taken back over the segment (the final re-check). */
    val revisions: Int,
    /** The segment audio the update covered, s. */
    val segmentS: Double,
    val stats: AsrStats,
    /** The update's work: text ids checked again, of them kept (the first changed id is at [kept]), ids decoded. */
    val work: StreamWork = StreamWork(),
) {
    val text: String get() = stableText + tentativeText
}

/** Why voice input cannot run here. */
sealed interface AsrUnavailable {
    /** These catalog models are not installed (Models tab). */
    data class ModelsMissing(val ids: List<String>) : AsrUnavailable
    /** The models are there, but this build has no native engine for them yet. */
    data object EngineMissing : AsrUnavailable
}

interface AsrEngineProvider {
    /** Null when [openVad] can run, else why not (then the microphone cannot start). */
    fun vadUnavailable(): AsrUnavailable?

    /** Null when [openAsr] can run, else why not (then speech segments are shown without text). */
    fun asrUnavailable(): AsrUnavailable?

    fun openVad(backend: VadBackend = VadBackend.CPU): VadEngine

    /** Loads the ASR model (seconds); FP16 is a load-time cast of the official weights. */
    fun openAsr(fp16: Boolean = true): AsrEngine

    /** Null when [openSpeaker] can run (diarization), else why not. */
    fun speakerUnavailable(): AsrUnavailable? = AsrUnavailable.EngineMissing

    /**
     * Loads CAM++ for diarization (a few MB). gpu: on vAi, fp16 a load-time cast of the official FP32
     * weights; else the CPU fallback (FP32).
     */
    fun openSpeaker(gpu: Boolean = true, fp16: Boolean = true): SpeakerEngine =
        throw IllegalStateException("no speaker model in this build")

    /** True for the debug stub: the screen marks its output so it is never taken for real text. */
    val isStub: Boolean get() = false
}
