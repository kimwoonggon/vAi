/*=============================================================================
  Written by   (contributor)
  ASR          Cuts the stream of VAD frames into speech segments and says
               when to transcribe them (the behaviour of the Mac prototype's
               streaming gateway, reimplemented):
                 - speech starts at probability >= 0.5 and only ends after
                   [silenceMs] of frames below 0.35 (hysteresis);
                 - 7 frames (224 ms) before the start are kept (pre-roll);
                 - while it lasts, every [intervalMs] of new audio asks for a
                   partial transcription of the whole segment so far;
                 - it ends (final) after the silence, at [maxMs], or on stop;
                 - a segment with under 100 ms of speech is dropped (a click).
=============================================================================*/

package ai.vai.app.asr

/** A request to transcribe segment [segment] from its start; [final] once it is over. */
class AsrJob(
    val segment: Int,
    val audio: FloatArray,
    val final: Boolean,
    val startS: Double,
    val endS: Double,
    val reason: String,   // interval | silence | max | stop
) {
    /** When the segment's last sample reached the app, on the input's clock (s); set by the caller. */
    var arrivedS = 0.0
}

class Segmenter(
    var startThreshold: Float = 0.5f,
    var endThreshold: Float = 0.35f,
    var silenceMs: Int = 800,
    var intervalMs: Int = 1000,
    /** The last pass's time x 1.2 (set by the caller): partials never come faster than they decode. */
    @kotlin.concurrent.Volatile var minIntervalMs: Int = 0,
    /**
     * Soft cap: in its last [cutWindowMs] the segment is cut after the frame with the lowest
     * speech probability (a breath) rather than at the cap itself; when that window has no dip
     * below the start threshold the segment goes on until one comes or [hardMaxMs].
     */
    var maxMs: Int = 20_000,
    var hardMaxMs: Int = 30_000,
    var cutWindowMs: Int = 3_000,
    /** Audio before a cap cut that the next segment starts with too (a word cut there is heard whole once). */
    var overlapMs: Int = 200,
    private val preRollFrames: Int = 7,
) {
    /** False: no interval jobs (a streaming engine takes the audio as it comes, [activeSince]). */
    var partials = true
    var probability = 0f
        private set
    /** True between a segment's start and its end. */
    val speaking: Boolean get() = active != null
    var segment = 0
        private set
    /** Samples seen since the start (the clock segment times use). */
    var totalSamples = 0L
        private set

    private val preRoll = ArrayDeque<FloatArray>()
    private var active: FloatBuffer? = null
    private var startSample = 0L
    private var voiced = 0
    private var quiet = 0
    private var lastPartial = 0
    /** The open segment's frames: their speech probability and where each ends in it (samples). */
    private val frameProbs = ArrayList<Float>()
    private val frameEnds = ArrayList<Int>()

    fun reset() {
        probability = 0f; segment = 0; totalSamples = 0
        preRoll.clear(); active = null; voiced = 0; quiet = 0; lastPartial = 0
        frameProbs.clear(); frameEnds.clear()
    }

    /** One [VAD_FRAME]-sample frame with its speech probability; a job when one is due. */
    fun push(frame: FloatArray, prob: Float, real: Int = frame.size): AsrJob? {
        probability = prob
        val frame = if (real < frame.size) frame.copyOf(real) else frame   // a short last frame: its real samples
        totalSamples += frame.size
        val isSpeech = prob >= startThreshold
        var buf = active
        if (buf == null) {
            if (!isSpeech) {
                preRoll.addLast(frame)
                while (preRoll.size > preRollFrames) preRoll.removeFirst()
                return null
            }
            segment++
            buf = FloatBuffer()
            for (f in preRoll) buf.add(f)
            startSample = totalSamples - frame.size - buf.size
            preRoll.clear()
            voiced = 0; quiet = 0; lastPartial = 0
            frameProbs.clear(); frameEnds.clear()
            active = buf
        }
        buf.add(frame)
        frameProbs += prob; frameEnds += buf.size
        if (isSpeech) { voiced += frame.size; quiet = 0 }
        else if (prob < endThreshold) quiet += frame.size
        val n = buf.size
        return when {
            quiet >= ms(silenceMs) -> finish("silence")
            n >= ms(maxMs) -> capCut(n >= ms(maxOf(hardMaxMs, maxMs)))
            partials && n - lastPartial >= ms(maxOf(intervalMs, minIntervalMs)) -> { lastPartial = n; job(false, "interval") }
            else -> null
        }
    }

    /** The open segment as a final job (recording stopped), or null. */
    fun flush(): AsrJob? = if (active != null) finish("stop") else null

    /** The open segment's samples from [from] on (its pre-roll included), or null when none is open. */
    fun activeSince(from: Int): FloatArray? = active?.let { it.copyRange(minOf(from, it.size), it.size) }

    /** The open segment's length (samples; 0 when none is open). */
    val activeSize: Int get() = active?.size ?: 0

    /**
     * How much of the open segment cannot be cut off any more: all of it until the cap's window;
     * from there on, all but the window (a cap cut always falls inside the last [cutWindowMs]).
     */
    val settledSize: Int get() {
        val n = activeSize
        return if (n >= ms(maxMs - cutWindowMs)) maxOf(0, n - ms(cutWindowMs)) else n
    }

    /** Where the open segment starts on the input's sample clock. */
    val activeStartSample: Long get() = startSample

    private fun ms(v: Int) = v * ASR_SAMPLE_RATE / 1000

    /**
     * The frame to cut after, from the last [windowMs] of frames ([ends]: each frame's end, in
     * samples): the one with the lowest probability (the latest of equals). -1 when [needDip] and
     * no frame there falls below [dip].
     */
    internal fun cutFrame(probs: List<Float>, ends: List<Int>, windowMs: Int, dip: Float, needDip: Boolean): Int {
        if (probs.isEmpty()) return -1
        val from = ends.last() - ms(windowMs)
        var best = -1
        for (i in probs.indices) {
            if (ends[i] <= from) continue
            if (best < 0 || probs[i] <= probs[best]) best = i
        }
        return if (best < 0 || (needDip && probs[best] >= dip)) -1 else best
    }

    /** At the soft cap (or [hard]): cut after the quietest frame of the last window; the rest opens the next segment. */
    private fun capCut(hard: Boolean): AsrJob? {
        val buf = active ?: return null
        val k = cutFrame(frameProbs, frameEnds, cutWindowMs, startThreshold, needDip = !hard)
        if (k < 0) return null   // no breath yet: on until one comes, or the hard cap
        val cut = frameEnds[k]
        val all = buf.toArray()
        val segStart = startSample
        if (voiced < ASR_SAMPLE_RATE / 10) { finish("max"); return null }
        val j = AsrJob(segment, all.copyOf(cut), true, segStart.toDouble() / ASR_SAMPLE_RATE,
            (segStart + cut).toDouble() / ASR_SAMPLE_RATE, if (hard) "hardmax" else "max")
        // The next segment: the overlap before the cut, then everything after it.
        val from = maxOf(0, cut - ms(overlapMs))
        val next = FloatBuffer().apply { add(all.copyOfRange(from, all.size)) }
        val probs = frameProbs.drop(k + 1); val ends = frameEnds.drop(k + 1).map { it - from }
        segment++
        active = next
        startSample = segStart + from
        frameProbs.clear(); frameEnds.clear(); frameProbs += probs; frameEnds += ends
        voiced = 0; quiet = 0; lastPartial = 0
        for (i in probs.indices) {
            val size = ends[i] - (if (i == 0) cut - from else ends[i - 1])
            if (probs[i] >= startThreshold) { voiced += size; quiet = 0 } else if (probs[i] < endThreshold) quiet += size
        }
        return j
    }

    private fun job(final: Boolean, reason: String): AsrJob? {
        val buf = active ?: return null
        if (voiced < ASR_SAMPLE_RATE / 10) return null   // under 100 ms of speech: a click
        return AsrJob(segment, buf.toArray(), final, startSample.toDouble() / ASR_SAMPLE_RATE,
            totalSamples.toDouble() / ASR_SAMPLE_RATE, reason)
    }

    private fun finish(reason: String): AsrJob? {
        val j = job(true, reason)
        active = null; preRoll.clear(); voiced = 0; quiet = 0; lastPartial = 0
        frameProbs.clear(); frameEnds.clear()
        return j
    }
}

/** A growable float array (a segment is at most a few hundred thousand samples). */
internal class FloatBuffer {
    private var data = FloatArray(16_384)
    var size = 0
        private set
    fun add(a: FloatArray) {
        if (size + a.size > data.size) data = data.copyOf(maxOf(data.size * 2, size + a.size))
        a.copyInto(data, size); size += a.size
    }
    fun toArray(): FloatArray = data.copyOf(size)
    fun copyRange(from: Int, to: Int): FloatArray = data.copyOfRange(from, to)
}

/** Splits any-length 16 kHz audio into [VAD_FRAME]-sample frames, keeping the remainder for next time. */
class Framer {
    private val pending = FloatArray(VAD_FRAME)
    private var n = 0
    fun push(samples: FloatArray, count: Int = samples.size, onFrame: (FloatArray) -> Unit) {
        var i = 0
        while (i < count) {
            val take = minOf(VAD_FRAME - n, count - i)
            samples.copyInto(pending, n, i, i + take)
            n += take; i += take
            if (n == VAD_FRAME) { onFrame(pending.copyOf()); n = 0 }
        }
    }
    /** The last short frame, zero padded (its real length is returned too), or null. */
    fun drain(): Pair<FloatArray, Int>? {
        if (n == 0) return null
        val f = FloatArray(VAD_FRAME); pending.copyInto(f, 0, 0, n)
        val real = n; n = 0
        return f to real
    }
    fun reset() { n = 0 }
}

/** 0..1 for a level meter: the frame's RMS in dBFS, -60 dB to 0 dB. */
fun levelOf(frame: FloatArray): Float {
    var s = 0.0
    for (v in frame) s += v * v
    val rms = kotlin.math.sqrt(s / frame.size.coerceAtLeast(1))
    if (rms <= 1e-6) return 0f
    val db = 20 * kotlin.math.log10(rms)
    return ((db + 60) / 60).toFloat().coerceIn(0f, 1f)
}
