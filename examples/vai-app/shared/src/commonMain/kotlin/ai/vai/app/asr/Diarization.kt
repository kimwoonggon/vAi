/*=============================================================================
  Written by   (contributor)
  ASR          Speaker diarization for the voice tab, online: each finished
               speech segment's CAM++ embedding (SpeakerEngine) goes to the
               SpeakerTracker, which names its speaker ("speaker 1", "2", ...)
               as segments come, never looking back:
                 - a segment under minSegmentS inherits the previous segment's
                   speaker (too little speech for a reliable embedding);
                 - else it scores every known speaker: the best of the cosine
                   to the speaker's centroid and the mean of its best two
                   recent embeddings (the last recentK of its confident
                   segments), so a voice that drifts over a session still
                   matches its recent self;
                 - the best score at or over threshold names that speaker,
                   else a new speaker begins (up to maxSpeakers, then the best);
                 - only a confident match (score >= threshold + updateMargin)
                   of at least updateMinS seconds, or a new speaker, updates the
                   speaker's centroid and recent list: a doubtful segment never
                   pulls a speaker towards someone else.
               The threshold is a starting point; Korean multi-speaker
               recordings will set it (zh_en-advanced CAM++, cosine).
=============================================================================*/

package ai.vai.app.asr

import kotlin.math.sqrt

/** CAM++ (or a stub): one finished segment's speaker embedding. */
interface SpeakerEngine {
    /** 16 kHz mono samples in [-1, 1] -> the embedding (any scale; the tracker normalizes). */
    fun embed(samples: FloatArray): FloatArray
    /** The last embed's time, ms (filterbank and network). */
    val lastMs: Double get() = 0.0
    /** The model runs on vAi: call it on the engine thread. */
    val usesEngineThread: Boolean get() = true
    fun close() {}
}

/** One segment's speaker: [speaker] counts from 1. */
data class SpeakerTurn(
    val speaker: Int,
    /** The best score (cosine) that named it; NaN when inherited or the first speaker. */
    val score: Float,
    val newSpeaker: Boolean = false,
    /** Under minSegmentS: the previous segment's speaker, not scored. */
    val inherited: Boolean = false,
)

class SpeakerTracker(
    var threshold: Float = 0.5f,
    var updateMargin: Float = 0.1f,
    var minSegmentS: Double = 1.0,
    var updateMinS: Double = 2.0,
    var recentK: Int = 8,
    var maxSpeakers: Int = 8,
) {
    private class Speaker(val id: Int, dim: Int) {
        val sum = FloatArray(dim)
        var count = 0
        val recent = ArrayDeque<FloatArray>()
        fun centroid(): FloatArray = normalized(sum)
    }

    private val speakers = ArrayList<Speaker>()
    private var last: Int? = null

    val speakerCount: Int get() = speakers.size

    fun reset() { speakers.clear(); last = null }

    /**
     * The speaker of a segment of [durationS] seconds; [embedding] may be null for a segment too short to
     * embed (then it inherits, or starts speaker 1 if there is none yet).
     */
    fun assign(embedding: FloatArray?, durationS: Double): SpeakerTurn {
        val prev = last
        if (embedding == null || durationS < minSegmentS) {
            if (prev != null) return SpeakerTurn(prev, Float.NaN, inherited = true)
            if (embedding == null) return newSpeaker(null)
        }
        val e = normalized(embedding!!)
        if (speakers.isEmpty()) return newSpeaker(e)
        var best: Speaker? = null
        var bestScore = -2f
        for (s in speakers) {
            val sc = score(s, e)
            if (sc > bestScore) { bestScore = sc; best = s }
        }
        best!!
        if (bestScore < threshold && speakers.size < maxSpeakers) return newSpeaker(e)
        if (bestScore >= threshold + updateMargin && durationS >= updateMinS) add(best, e)
        last = best.id
        return SpeakerTurn(best.id, bestScore)
    }

    private fun score(s: Speaker, e: FloatArray): Float {
        val c = dot(s.centroid(), e)
        if (s.recent.isEmpty()) return c
        val r = s.recent.map { dot(it, e) }.sortedDescending()
        val top = r.take(2).average().toFloat()
        return maxOf(c, top)
    }

    private fun newSpeaker(e: FloatArray?): SpeakerTurn {
        val s = Speaker(speakers.size + 1, e?.size ?: 0)
        speakers += s
        if (e != null) add(s, e)
        last = s.id
        return SpeakerTurn(s.id, Float.NaN, newSpeaker = true)
    }

    private fun add(s: Speaker, e: FloatArray) {
        if (s.sum.size != e.size) return   // a speaker begun without an embedding stays as it began
        for (i in e.indices) s.sum[i] += e[i]
        s.count++
        s.recent.addLast(e)
        while (s.recent.size > recentK) s.recent.removeFirst()
    }

    companion object {
        fun dot(a: FloatArray, b: FloatArray): Float {
            var s = 0.0
            for (i in 0 until minOf(a.size, b.size)) s += a[i].toDouble() * b[i]
            return s.toFloat()
        }

        fun normalized(v: FloatArray): FloatArray {
            var n = 0.0
            for (x in v) n += x.toDouble() * x
            val inv = if (n > 0) (1.0 / sqrt(n)).toFloat() else 0f
            return FloatArray(v.size) { v[it] * inv }
        }
    }
}
