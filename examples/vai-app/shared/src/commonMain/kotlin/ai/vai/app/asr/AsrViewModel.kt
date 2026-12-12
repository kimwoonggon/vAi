/*=============================================================================
  Written by   (contributor)
  ASR          The voice tab: microphone (or an audio file) -> 16 kHz frames
               -> VAD -> segments -> transcriptions, shown as they decode.
               A streaming engine (Qwen3-ASR's StreamingSession) gets the
               segment's audio as it comes and is polled on the engine thread;
               each update shows stable text (normal) and the tentative rest
               (dimmed). At the end of speech (or the 12 s cap) finish() checks
               every token again and its text REPLACES the line. An engine
               without streaming re-transcribes the segment every interval
               instead (partials coalesced; a final cancels its segment's
               running partial). Audio is never written to disk.
               Diarization (an option; from the next segment on once it is
               checked): each final segment's audio also goes to CAM++ on the
               engine thread after its text, and SpeakerTracker names its
               speaker; the line shows its text first and its speaker label
               when that comes (Diarization.kt).
=============================================================================*/

package ai.vai.app.asr

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

/** A line of the transcript: final, or the segment still being spoken (partial). */
data class AsrLine(
    val segment: Int,
    val startS: Double,
    val endS: Double,
    val text: String,
    val final: Boolean,
    /** Tokens are still arriving for it. */
    val streaming: Boolean = false,
    val stats: AsrStats? = null,
    /** A speech segment from the VAD alone (no ASR engine): times, no text. */
    val vadOnly: Boolean = false,
    /** The detected (or forced) language, as the model names it ("Korean"). */
    val language: String = "",
    /** The segment's end (the end of its closing silence) reaching the app to this line on screen, ms. */
    val latencyMs: Double? = null,
    /**
     * Incremental streaming (a session with stable / tentative text): the first [stableChars]
     * characters of [text] will not change any more; the rest may. -1: not known (a whole pass
     * re-transcribes the segment), the line is drawn all tentative as before.
     */
    val stableChars: Int = -1,
    /** Streaming: the mean age of the text on screen (an update's newest audio arriving to its text), ms. */
    val meanAgeMs: Double? = null,
    /** A final whose re-check changed text shown before (as it was shown); the screen marks the change briefly. */
    val revisedFrom: String? = null,
    /** The segment ended; its last text stays as shown ("finalizing…") until the final re-check replaces it. */
    val finalizing: Boolean = false,
    /** Debug: the segment's end reaching the app to its text being shown at the pause, ms. */
    val shownAfterMs: Double? = null,
    /** Diarization: the segment's speaker (1, 2, ...), or null (off, or not known yet). */
    val speaker: Int? = null,
    /** Diarization is on and the speaker is still being worked out (the label comes after the text). */
    val speakerPending: Boolean = false,
    /** The cosine that named [speaker]; null when inherited (a short segment) or a new speaker. */
    val speakerScore: Float? = null,
    /** The name the user gave [speaker], kept on the line when a new session numbers its speakers again. */
    val speakerName: String? = null,
) {
    /** The speaker's name: the user's (this line's, else [names] of the session), else null ("Speaker N"). */
    fun nameOf(names: Map<Int, String>): String? = speakerName ?: speaker?.let { names[it] }

    val stableText: String get() = if (stableChars < 0) "" else text.take(stableChars)
    val tentativeText: String get() = if (stableChars < 0) text else text.drop(stableChars)
}

/** The filterbank's 3 frames (CAM++'s shortest input): 25 ms + 2 x 10 ms. */
private const val MIN_EMBED_SAMPLES = 400 + 2 * 160

class AsrViewModel(
    private val provider: AsrEngineProvider,
    private val audio: AudioInput,
    private val scope: CoroutineScope,
    /** The ASR engine's thread (the GPU worker the other tabs use too). */
    private val worker: CoroutineDispatcher,
    /** VAD and framing: off the UI thread, one frame at a time. */
    private val vadDispatcher: CoroutineDispatcher = Dispatchers.Default,
    /** An audio file into 16 kHz mono floats (the platform may read more than WAV). */
    private val readAudio: (String) -> FloatArray = { error("no file reader") },
) {
    /** Why the VAD cannot run (then nothing can start), or null. */
    var unavailable by mutableStateOf(provider.vadUnavailable())
        private set
    /** Why there is no transcription (then speech segments are shown without text), or null. */
    var asrMissing by mutableStateOf(provider.asrUnavailable())
        private set
    val isStub: Boolean get() = provider.isStub

    var recording by mutableStateOf(false)
        private set
    /** "mic" or "file" while [recording]. */
    var source by mutableStateOf<String?>(null)
        private set
    var loading by mutableStateOf(false)
        private set
    var level by mutableStateOf(0f)
        private set
    var probability by mutableStateOf(0f)
        private set
    var speaking by mutableStateOf(false)
        private set
    var elapsedS by mutableStateOf(0.0)
        private set
    var error by mutableStateOf<String?>(null)
    var permissionDenied by mutableStateOf(false)
        private set

    val lines = mutableStateListOf<AsrLine>()
    private val partialState = mutableStateOf<AsrLine?>(null)
    var partial: AsrLine?
        get() = partialState.value
        private set(v) { partialState.value = v; partialSeen?.invoke(v) }
    /** Tests: every partial as it is set. */
    internal var partialSeen: ((AsrLine?) -> Unit)? = null

    /** "auto", "ko" or "en". */
    var language by mutableStateOf("auto")
    var silenceMs by mutableStateOf(800)
    var intervalMs by mutableStateOf(1000)
    /**
     * The segment's soft cap, ms (12/20/30 s); cut at a breath in its last 3 s; 30 s hard cap.
     * 12 s by default: a shorter segment re-checks less text at each update and at its end
     * (on Xclipse 960, a 21 s clip: updates 296 -> 269 ms, the first final 1.06 -> 0.70-0.81 s).
     */
    var capMs by mutableStateOf(12_000)
    var settingsOpen by mutableStateOf(false)
    /**
     * Speaker diarization (the settings' check box). It acts from the next segment that ends: that
     * segment's line and every later one get a speaker label; unchecked, new lines get none and
     * CAM++ is unloaded at once (on the engine thread, after an embed already running).
     */
    private var diarizationState by mutableStateOf(false)
    var diarization: Boolean
        get() = diarizationState
        set(on) {
            if (on == diarizationState) return
            diarizationState = on
            if (!on) scope.launch(worker) { closeSpeaker() }
        }
    /** Why diarization cannot run (CAM++ not installed, no engine), or null. */
    var speakerMissing by mutableStateOf(provider.speakerUnavailable())
        private set
    /** CAM++ in FP16 (a load-time cast; on the Xclipse phone the only choice). */
    var speakerFp16 = true
    /** Where CAM++ runs: vAi by default; the CPU fallback when vAi cannot load it (or chosen, debug). */
    var speakerGpu = true
    /** CAM++ runs on the CPU fallback (vAi failed to load it, or speakerGpu is off). */
    var speakerOnCpu by mutableStateOf(false)
        private set
    /** The last segment's embedding time, ms (the debug line). */
    var speakerMs by mutableStateOf(0.0)
        private set
    /** How many speakers the session has named so far. */
    var speakerCount by mutableStateOf(0)
        private set
    /** Names the speakers; its threshold is tunable (debug). Reset at each start and by clear(). */
    val speakers = SpeakerTracker()
    private var speakerEngine: SpeakerEngine? = null
    /**
     * Names the user gave this session's speakers (number -> name; none: "Speaker N"), any time, even while
     * listening: every line of that speaker shows it, the past ones too.
     */
    val speakerNames = mutableStateMapOf<Int, String>()

    /** Names speaker [n]; blank: back to "Speaker N". */
    fun nameSpeaker(n: Int, name: String) {
        val t = name.trim()
        if (t.isEmpty()) speakerNames.remove(n) else speakerNames[n] = t
    }

    /** The speakers so far: those the tracker named and those on lines (the dialog lists them). */
    val knownSpeakers: List<Int> get() =
        (1..speakerCount).toSet().plus(lines.mapNotNull { if (it.speakerName == null) it.speaker else null }).sorted()

    /**
     * A new session numbers its speakers from 1 again: names given so far stay on their lines (a new
     * speaker 1 may be someone else), and the new session starts without names.
     */
    private fun newSpeakerSession() {
        if (speakerNames.isNotEmpty())
            for (i in lines.indices) {
                val l = lines[i]
                val name = l.speaker?.let { speakerNames[it] }
                if (l.speakerName == null && name != null) lines[i] = l.copy(speakerName = name)
            }
        speakerNames.clear()
        speakers.reset(); speakerCount = 0
    }
    /** Diarization will label the next final (checked, and CAM++ can run). */
    private val diarizing: Boolean get() = diarization && speakerMissing == null
    /**
     * Debug only (comparisons; not in the settings): run Silero VAD on vAi instead. Null: the
     * default. A change takes effect at the next start.
     */
    var vadChoice by mutableStateOf<VadBackend?>(null)
    /**
     * Where Silero VAD runs: the CPU, on every platform (the same network in plain C++, about ten
     * times cheaper per frame, and never queued behind the ASR on the engine thread); Qwen3-ASR
     * runs on the GPU through vAi.
     */
    val vadBackend: VadBackend get() = vadChoice ?: VadBackend.CPU
    /** The VAD's time per 32 ms frame (a moving average), for the debug line. */
    var vadFrameMs by mutableStateOf(0.0)
        private set
    var vadLoadMs by mutableStateOf<Double?>(null)
        private set
    private var openBackend: VadBackend? = null

    private var vad: VadEngine? = null
    private var asr: AsrEngine? = null
    private val segmenter = Segmenter()
    private val framer = Framer()
    private var frames: Channel<FloatArray>? = null
    private var pipeline: Job? = null
    private var feeder: Job? = null

    private var frameMsAvg = 0.0
    private var inputStart = kotlin.time.TimeSource.Monotonic.markNow()
    @kotlin.concurrent.Volatile private var userCancelled = false
    /** Seconds of input since the start, on the input's own clock (real time for the mic and a paced file). */
    private fun inputClockS() = inputStart.elapsedNow().inWholeMicroseconds / 1e6
    /** The time the last pass took (shown in the debug line), ms. */
    var lastPassMs by mutableStateOf(0.0)
        private set
    /** The running or queued transcriptions (the stop button cancels them). */
    var transcribing by mutableStateOf(false)
        private set
    /** Qwen3-ASR is in memory (the VAD alone is a few MB). */
    var enginesLoaded by mutableStateOf(false)
        private set
    /** Debug builds: one JSON line per streamed final (what its pass did). */
    var debugLog: ((String) -> Unit)? = null

    /** Asked before a load (the app's memory registry); false: the user cancelled it. */
    var beforeLoad: (suspend (ai.vai.app.model.ModelSpec, Boolean) -> Boolean)? = null

    /** The user declined the load (memory): no error to show. */
    private class LoadDeclined : Exception("load declined")
    private val queueLock = Mutex()
    private val queue = ArrayDeque<AsrJob>()
    private var running: AsrJob? = null
    private val wake = Channel<Unit>(Channel.CONFLATED)
    private var consumer: Job? = null

    /** The engine streams incrementally (set when a recording starts). */
    private var streamMode = false
    private sealed interface StreamEv {
        class Begin(val segment: Int, val startS: Double, val startSample: Long) : StreamEv
        class Audio(val samples: FloatArray) : StreamEv
        class End(val job: AsrJob) : StreamEv
        /** The segment was a click (too little speech): nothing to show. */
        data object Drop : StreamEv
    }
    private val streamEvents = Channel<StreamEv>(Channel.UNLIMITED)
    private var streamConsumer: Job? = null
    /** VAD side: the segment being streamed and how many of its samples were sent. */
    private var streamSeg = 0
    private var streamSent = 0
    /** The last streaming update (its stats stand in for a final the user stopped). */
    private var lastUpdate: AsrStreamUpdate? = null

    fun refresh() {
        unavailable = provider.vadUnavailable()
        asrMissing = provider.asrUnavailable()
        speakerMissing = provider.speakerUnavailable()
    }

    private fun ui(block: () -> Unit) { scope.launch { block() } }

    /** Mic on (asking for the permission first when needed) or off. */
    fun toggleMic() = when {
        recording -> stop()
        transcribing -> cancelTranscription()
        else -> startMic()
    }

    fun startMic() {
        if (recording) return
        refresh()
        if (unavailable != null) return
        if (!audio.hasPermission()) {
            audio.requestPermission { ok -> scope.launch { permissionDenied = !ok; if (ok) startMic() } }
            return
        }
        permissionDenied = false
        begin("mic") {
            val err = audio.start({ pcm, n -> feed(FloatArray(n) { pcm[it] / 32768f }) }, { e -> ui { error = e; stop() } })
            if (err != null) { error = err; finishInput() }
        }
    }

    /**
     * Runs an audio file through the same frames, VAD and segments as the microphone. [paced]:
     * at real-time speed (so partials appear as they would live); otherwise as fast as it goes.
     */
    fun transcribeFile(path: String, paced: Boolean = true) {
        if (recording) return
        refresh()
        if (unavailable != null) return
        begin("file") {
            feeder = scope.launch(vadDispatcher) {
                try {
                    val samples = readAudio(path)
                    val chunk = ASR_SAMPLE_RATE / 10   // 100 ms
                    var i = 0
                    while (i < samples.size && recording) {
                        val n = minOf(chunk, samples.size - i)
                        feed(samples.copyOfRange(i, i + n))
                        i += n
                        if (paced) delay(100)
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    ui { error = e.message ?: e.toString() }
                }
                scope.launch { finishInput() }
            }
        }
    }

    /** Stops the input; the open segment is transcribed once more as final. */
    fun stop() {
        if (!recording) { cancelTranscription(); return }
        if (source == "mic") audio.stop()
        feeder?.cancel()
        finishInput()
    }

    private fun begin(kind: String, startInput: () -> Unit) {
        error = null
        recording = true
        source = kind
        level = 0f; probability = 0f; speaking = false; elapsedS = 0.0
        segmenter.silenceMs = silenceMs
        segmenter.intervalMs = intervalMs
        segmenter.maxMs = capMs
        segmenter.minIntervalMs = 0
        inputStart = kotlin.time.TimeSource.Monotonic.markNow()
        fedSamples = 0; fedAtS = 0.0
        newSpeakerSession()
        segmenter.reset()
        framer.reset()
        val ch = Channel<FloatArray>(Channel.UNLIMITED)
        frames = ch
        pipeline = scope.launch {
            try {
                ensureEngines()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                error = if (e is LoadDeclined) null else e.message ?: e.toString()
                audio.stop(); feeder?.cancel()
                recording = false; source = null; frames = null
                return@launch
            }
            streamMode = asr?.streams == true
            segmenter.partials = !streamMode
            streamSeg = 0; streamSent = 0
            startInput()
            withContext(if (vad!!.usesEngineThread) worker else vadDispatcher) {
                vad!!.reset()
                // In order: a final must never overtake its segment's last partial.
                val ready = ArrayList<FloatArray>()
                for (chunk in ch) {
                    framer.push(chunk) { ready += it }
                    for (f in ready) onFrame(f)
                    ready.clear()
                }
                framer.drain()?.let { (f, real) -> onFrame(f, real) }
                val last = segmenter.flush()
                if (streamMode) streamFrame(last) else last?.let { submit(it) }
            }
            recording = false; source = null; speaking = false; level = 0f; probability = 0f
        }
    }

    /** The input is over: what is still buffered goes through, then the segment closes. */
    private fun finishInput() {
        frames?.close()
        frames = null
    }

    /** 16 kHz samples from the input (any thread). */
    fun feed(samples: FloatArray) {
        fedSamples += samples.size
        fedAtS = inputClockS()
        frames?.trySend(samples)
    }

    @kotlin.concurrent.Volatile private var fedSamples = 0L
    @kotlin.concurrent.Volatile private var fedAtS = 0.0
    /** When sample [n] of the input reached the app, on the input's clock (s). */
    private fun arrivalS(n: Long) = fedAtS - (fedSamples - n).toDouble() / ASR_SAMPLE_RATE

    private suspend fun ensureEngines() {
        val wantAsr = asrMissing == null
        if (vad != null && openBackend != vadBackend) {
            val old = vad; vad = null
            withContext(worker) { old?.close() }
        }
        if (vad != null && (asr != null || !wantAsr)) { startConsumer(); return }
        if (asr == null && wantAsr && beforeLoad?.invoke(ai.vai.app.model.ModelCatalog.qwen3asr_06b, true) == false)
            throw LoadDeclined()
        loading = true
        try {
            val backend = vadBackend
            withContext(worker) {
                if (vad == null) {
                    val t0 = kotlin.time.TimeSource.Monotonic.markNow()
                    vad = provider.openVad(backend)
                    val ms = t0.elapsedNow().inWholeMicroseconds / 1000.0
                    ui { vadLoadMs = ms }
                }
                if (asr == null && wantAsr) {
                    asr = provider.openAsr(true)
                    ui { enginesLoaded = true }
                }
                if (diarizing) openSpeaker()
            }
            openBackend = backend
        } finally {
            loading = false
        }
        startConsumer()
    }

    private suspend fun onFrame(frame: FloatArray, real: Int = frame.size) {
        val t0 = kotlin.time.TimeSource.Monotonic.markNow()
        val p = vad!!.probability(frame)
        val ms = t0.elapsedNow().inWholeMicroseconds / 1000.0
        frameMsAvg = if (frameMsAvg == 0.0) ms else frameMsAvg * 0.95 + ms * 0.05
        val lv = levelOf(frame)
        val job = segmenter.push(frame, p, real)
        job?.arrivedS = arrivalS(segmenter.totalSamples)
        val sp = segmenter.speaking
        val t = segmenter.totalSamples.toDouble() / ASR_SAMPLE_RATE
        val avg = frameMsAvg
        ui { probability = p; level = lv; speaking = sp; elapsedS = t; vadFrameMs = avg }
        if (streamMode) streamFrame(job) else if (job != null) submit(job)
    }

    /** VAD side of streaming: the open segment's new samples to the engine thread, then its end. */
    private fun streamFrame(job: AsrJob?) {
        fun send(ev: StreamEv) { streamEvents.trySend(ev) }
        // The streamed segment ended (silence, a cap cut: the next one may already be open) or was a click.
        if (streamSeg != 0 && (job?.segment == streamSeg || !segmenter.speaking || segmenter.segment != streamSeg)) {
            if (job != null && job.final && job.segment == streamSeg) {
                // Its audio not streamed yet (near the cap the last 3 s wait: the cut falls there).
                if (job.audio.size > streamSent) send(StreamEv.Audio(job.audio.copyOfRange(streamSent, job.audio.size)))
                send(StreamEv.End(job))
            } else {
                send(StreamEv.Drop)
            }
            streamSeg = 0; streamSent = 0
        }
        if (!segmenter.speaking) return
        if (segmenter.segment != streamSeg) {
            streamSeg = segmenter.segment; streamSent = 0
            send(StreamEv.Begin(streamSeg, segmenter.activeStartSample.toDouble() / ASR_SAMPLE_RATE, segmenter.activeStartSample))
        }
        // Near the cap only audio a cut can no longer remove goes in (the session cannot take audio back).
        val upTo = segmenter.settledSize
        if (upTo <= streamSent) return
        val a = segmenter.activeSince(streamSent)?.copyOf(upTo - streamSent) ?: return
        streamSent += a.size; send(StreamEv.Audio(a))
    }

    /** Engine side of streaming: push what came in, finish an ended segment, else poll. */
    private suspend fun streamLoop() {
        var open: StreamEv.Begin? = null
        var pushed = 0
        val ages = ArrayList<Double>()
        var shown = ""
        fun ageMs(segmentS: Double) = (inputClockS() - arrivalS(open!!.startSample + (segmentS * ASR_SAMPLE_RATE).toLong())) * 1000
        for (first in streamEvents) {
            var ev: StreamEv? = first
            while (ev != null) {
                val engine = asr
                try {
                    when (ev) {
                        is StreamEv.Begin -> {
                            open = ev; pushed = 0; ages.clear(); shown = ""; userCancelled = false; lastUpdate = null
                            engine?.streamBegin(language.takeIf { it != "auto" })
                            val b = ev
                            ui { transcribing = true; partial = AsrLine(b.segment, b.startS, b.startS, "", final = false, streaming = true, stableChars = 0) }
                        }
                        is StreamEv.Audio -> if (open != null) { engine?.streamPush(ev.samples); pushed += ev.samples.size }
                        is StreamEv.Drop -> {
                            val seg = open?.segment
                            open = null
                            engine?.streamBegin(null)   // empties the session
                            ui { if (partial?.segment == seg) partial = null; transcribing = false }
                        }
                        is StreamEv.End -> if (open != null && engine != null) {
                            if (pushed > ev.job.audio.size) {
                                // Cut before the end of what the session has (not expected: near the cap audio
                                // waits): the segment's own audio again, from the start.
                                engine.streamBegin(language.takeIf { it != "auto" })
                                engine.streamPush(ev.job.audio)
                            }
                            streamFinish(engine, ev.job, open!!, ages, shown, ::ageMs)
                            open = null
                        }
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    open = null
                    ui { error = e.message ?: e.toString(); partial = null; transcribing = false }
                }
                ev = streamEvents.tryReceive().getOrNull()
            }
            val b = open
            val engine = asr
            if (b == null || engine == null || userCancelled) continue
            try {
                val u = engine.streamPoll { st, te ->
                    ui { partial = AsrLine(b.segment, b.startS, partial?.endS ?: b.startS, st + te, final = false, streaming = true,
                        language = partial?.language ?: "", stableChars = st.length, meanAgeMs = partial?.meanAgeMs) }
                }
                if (!u.updated || userCancelled) continue
                ages += ageMs(u.segmentS)
                val mean = ages.average()
                shown = u.text
                lastUpdate = u
                ui {
                    lastPassMs = u.stats.totalMs
                    partial = AsrLine(b.segment, b.startS, b.startS + u.segmentS, u.text, final = false, streaming = false,
                        stats = u.stats, language = u.language, stableChars = u.stableText.length, meanAgeMs = mean)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                ui { error = e.message ?: e.toString() }
            }
        }
    }

    private fun streamFinish(engine: AsrEngine, j: AsrJob, b: StreamEv.Begin, ages: ArrayList<Double>, shown: String,
                             ageMs: (Double) -> Double) {
        val stopped = userCancelled
        // At the pause the text so far stays on screen as it is, marked "finalizing"; the re-check
        // (which may decode much of the segment again) replaces it once, when it returns.
        val shownAfter = (inputClockS() - j.arrivedS) * 1000
        ui { transcribing = true; partial = partial?.copy(streaming = false, finalizing = !stopped, shownAfterMs = shownAfter) }
        // Stopped by the user: the text shown so far is kept (no final pass).
        val u = if (stopped) {
            engine.streamBegin(null)
            val l = lastUpdate
            AsrStreamUpdate(true, shown, "", l?.language ?: "", 0, l?.segmentS ?: 0.0,
                (l?.stats ?: AsrStats(0.0, 0.0, 0.0, 0.0, 0, 0.0)).copy(cancelled = true))
        } else engine.streamFinish { _, _ -> }
        val stats = u.stats
        debugLog?.let { log ->
            val w = u.work
            val held = u.segmentS - (lastUpdate?.segmentS ?: 0.0)
            log("{\"asrFinish\":${j.segment},\"reason\":\"${j.reason}\",\"segmentS\":${u.segmentS}," +
                "\"newAudioS\":${(held * 1000).toInt() / 1000.0},\"totalMs\":${stats.totalMs.toInt()}," +
                "\"melMs\":${w.melMs.toInt()},\"encodeMs\":${w.encodeMs.toInt()},\"windowsEncoded\":${w.windowsEncoded}," +
                "\"windowsReused\":${w.windowsReused},\"prefillMs\":${w.prefillMs.toInt()},\"checked\":${w.checked}," +
                "\"firstChanged\":${if (w.kept < w.checked) w.kept else -1},\"decoded\":${w.decoded}," +
                "\"decodeMs\":${w.decodeMs.toInt()},\"drafts\":${w.draftForwards},\"draftKept\":${w.draftAccepted}," +
                "\"revisions\":${u.revisions},\"changed\":${u.text.trim() != shown.trim()}," +
                "\"shownAfterMs\":${shownAfter.toInt()},\"finalAfterMs\":${((inputClockS() - j.arrivedS) * 1000).toInt()}}")
        }
        val latency = if (j.reason == "silence") (inputClockS() - j.arrivedS) * 1000 else null
        val pending = diarizing && !stopped
        ages += ageMs(u.segmentS)
        val mean = ages.average()
        val t = (if (stats.cancelled && u.text.length < shown.length) shown else u.text).trim()
        // The re-check may change a near tie already shown (e.g. a full stop added): marked briefly.
        // (A cap cut drops what came after the cut: that is not a revision.)
        val revised = shown.trim().takeIf { !j.reason.endsWith("max") &&
            (u.revisions > 0 || (it.isNotEmpty() && !t.startsWith(it.take(minOf(it.length, t.length))))) }
        ui {
            lastPassMs = stats.totalMs
            transcribing = false
            if (t.isNotEmpty()) lines.add(AsrLine(j.segment, j.startS, j.endS, t, final = true, stats = stats,
                language = u.language, latencyMs = latency, meanAgeMs = mean, revisedFrom = revised?.takeIf { it != t },
                speakerPending = pending))
            if (partial?.segment == j.segment) partial = null
        }
        if (pending) diarize(j)
    }

    /** Unloads CAM++ (engine thread); the next diarized segment loads it again. */
    private fun closeSpeaker() {
        if (diarizationState) return   // switched on again meanwhile
        speakerEngine?.close()
        speakerEngine = null
    }

    /** Loads CAM++ (engine thread) if it is not loaded: on vAi, else the CPU fallback; false when neither runs. */
    private fun openSpeaker(): Boolean {
        if (speakerEngine != null) return true
        var gpuError: Throwable? = null
        if (speakerGpu) {
            try {
                speakerEngine = provider.openSpeaker(gpu = true, fp16 = speakerFp16)
                ui { speakerOnCpu = false }
                return true
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                gpuError = e
            }
        }
        return try {
            speakerEngine = provider.openSpeaker(gpu = false, fp16 = false)
            ui { speakerOnCpu = true }
            true
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            val why = (gpuError ?: e).message ?: e.toString()
            ui { error = why; diarization = false }
            false
        }
    }

    /**
     * Diarization of a final segment (engine thread, after its text is shown): its embedding, its
     * speaker, then the label on its line.
     */
    private fun diarize(j: AsrJob) {
        val label: AsrLine.() -> AsrLine
        if (!diarizing || !openSpeaker()) {   // switched off since the segment ended: no CAM++ again
            label = { copy(speakerPending = false) }
        } else {
            val engine = speakerEngine!!
            val durationS = j.audio.size.toDouble() / ASR_SAMPLE_RATE
            val turn = try {
                // A segment too short for the filterbank (under 40 ms) has no embedding: it inherits.
                speakers.assign(if (j.audio.size >= MIN_EMBED_SAMPLES) engine.embed(j.audio) else null, durationS)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                ui { error = e.message ?: e.toString() }
                null
            }
            val ms = engine.lastMs
            val count = speakers.speakerCount
            debugLog?.invoke("{\"diarize\":${j.segment},\"segmentS\":${(durationS * 1000).toInt() / 1000.0}," +
                "\"speaker\":${turn?.speaker},\"score\":${turn?.score?.takeIf { !it.isNaN() }?.let { (it * 1000).toInt() / 1000.0 }}," +
                "\"newSpeaker\":${turn?.newSpeaker},\"inherited\":${turn?.inherited},\"embedMs\":${ms.toInt()}," +
                "\"cpu\":${!engine.usesEngineThread},\"speakers\":$count}")
            ui { speakerMs = ms; speakerCount = count }
            label = { copy(speaker = turn?.speaker, speakerPending = false, speakerScore = turn?.score?.takeIf { !it.isNaN() }) }
        }
        ui {
            val i = lines.indexOfLast { it.segment == j.segment }
            if (i >= 0) lines[i] = lines[i].label()
        }
    }

    private suspend fun submit(job: AsrJob) {
        if (asr == null) {
            // No ASR engine: the segment is shown with its times, never with text.
            ui {
                if (job.final) {
                    lines.add(AsrLine(job.segment, job.startS, job.endS, "", final = true, vadOnly = true))
                    if (partial?.segment == job.segment) partial = null
                } else {
                    partial = AsrLine(job.segment, job.startS, job.endS, "", final = false, vadOnly = true)
                }
            }
            return
        }
        queueLock.withLock {
            queue.removeAll { !it.final && it.segment == job.segment }
            if (job.final) {
                val r = running
                if (r != null && !r.final && r.segment == job.segment) asr?.cancel()
            }
            queue.addLast(job)
        }
        wake.trySend(Unit)
    }

    private fun startConsumer() {
        if (streamConsumer?.isActive != true) streamConsumer = scope.launch(worker) { streamLoop() }
        if (consumer?.isActive == true) return
        consumer = scope.launch(worker) {
            for (w in wake) {
                while (true) {
                    val j = queueLock.withLock { queue.removeFirstOrNull()?.also { running = it; userCancelled = false } } ?: break
                    try {
                        run(j)
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Throwable) {
                        ui { error = e.message ?: e.toString() }
                    } finally {
                        queueLock.withLock { running = null }
                    }
                }
            }
        }
    }

    private fun run(j: AsrJob) {
        val engine = asr ?: return
        ui {
            transcribing = true
            // The previous partial's text stays (dimmed) until this pass's first token replaces it.
            val prev = partial?.takeIf { it.segment == j.segment }
            partial = AsrLine(j.segment, j.startS, j.endS, prev?.text ?: "", final = false, streaming = true, language = prev?.language ?: "")
        }
        val r = engine.transcribe(j.audio, language.takeIf { it != "auto" }) { soFar ->
            // This pass's transcript so far replaces the line's.
            ui { partial = partial?.copy(text = soFar, streaming = true) ?: AsrLine(j.segment, j.startS, j.endS, soFar, false, true) }
        }
        val stats = r.stats
        val t = r.text.trim()
        // Partials never come faster than a pass takes (x 1.2): the speaker is never left behind.
        if (!j.final && !stats.cancelled) segmenter.minIntervalMs = (stats.totalMs * 1.2).toInt()
        val latency = if (j.final && j.reason == "silence") (inputClockS() - j.arrivedS) * 1000 else null
        val byUser = userCancelled
        val pending = j.final && diarizing && !stats.cancelled
        ui {
            lastPassMs = stats.totalMs
            transcribing = queueSize() > 0
            if (stats.cancelled && !(j.final && byUser)) return@ui   // a partial superseded by its final
            if (j.final) {
                if (t.isNotEmpty()) lines.add(AsrLine(j.segment, j.startS, j.endS, t, final = true, stats = stats,
                    language = stats.language, latencyMs = latency, speakerPending = pending))
                if (partial?.segment == j.segment) partial = null
            } else {
                partial = AsrLine(j.segment, j.startS, j.endS, t, final = false, streaming = false, stats = stats, language = stats.language)
            }
        }
        if (pending) diarize(j)
    }

    private fun queueSize() = queue.size

    /** Stop while a transcription still runs: it ends now (its text so far kept) and nothing queued runs. */
    fun cancelTranscription() {
        scope.launch {
            queueLock.withLock {
                queue.clear()
                if (running != null) { userCancelled = true; asr?.cancel() }
            }
            if (streamMode && transcribing) { userCancelled = true; asr?.cancel() }
        }
    }

    fun clear() {
        lines.clear()
        if (!recording) partial = null
        speakerNames.clear()
        speakers.reset(); speakerCount = 0
    }

    /**
     * The final lines as plain text, one per line; [speakerName] labels a diarized line ("Speaker 1: ...")
     * where the user gave no name ("Name: ..."), null: no speakers.
     */
    fun transcriptText(speakerName: ((Int) -> String)? = { "S$it" }): String =
        lines.filter { !it.vadOnly }.joinToString("\n") { l ->
            l.speaker?.let { s -> speakerName?.let { (l.nameOf(speakerNames) ?: it(s)) + ": " + l.text } } ?: l.text
        }

    /** Segment boundaries as "start-end" seconds, one per line (QA log). */
    fun segmentsText(): String = lines.joinToString("\n") { "${it.startS}-${it.endS}" }

    /** Frees the engines (Models tab delete); false while recording. */
    suspend fun releaseModel(): Boolean {
        if (recording) return false
        withContext(worker) {
            asr?.close(); vad?.close(); speakerEngine?.close()
            asr = null; vad = null; speakerEngine = null
        }
        enginesLoaded = false
        openBackend = null
        refresh()
        return true
    }
}
