/*=============================================================================
  Written by   (contributor)
  Vision       The Vision tab's state. Two modes:
                 single  one image (file / drag & drop / camera later), a text
                         concept, run, then the overlay: masks, boxes, labels,
                         scores, a list of instances to toggle
                 batch   a folder of images, the same concept on each, progress
                         and cancel; each row opens in the single view
               The model runs once per (image, prompt). The confidence and
               mask-threshold sliders and the toggles only re-filter the kept
               SegResult on the host (PostProcess), never the model.
               Export: the overlay PNG (full resolution, labels drawn by the
               platform) and the JSON (COCO RLE masks, boxes, scores).
               Input in single mode: Text (a concept) or Click (SAM 3.1's
               interactive head): taps (positive), long-presses (negative)
               and a dragged box re-run click() with every input so far and
               the shown mask's logits as refinement; one point alone gives
               3 candidates to pick from. Rapid input coalesces (the latest
               wins). "Keep" adds the mask to the objects and starts a new
               one. Each mode keeps its own result while the other shows.
=============================================================================*/

package ai.vai.app.vision

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlin.math.max
import kotlin.time.DurationUnit
import kotlin.time.TimeSource
import kotlin.math.roundToInt

/** Files and pixels: the platform's part (desktop: ImageIO / AWT; Android: Bitmap / MediaStore). */
interface VisionIo {
    fun loadImage(path: String): RgbImage
    fun listImages(folder: String): List<String>
    fun fileName(path: String): String
    /** The overlay with labels drawn at their boxes' top-left corners. */
    fun writeOverlayPng(path: String, argb: IntArray, width: Int, height: Int, labels: List<OverlayLabel>)
    fun writeText(path: String, text: String)
    fun join(dir: String, name: String): String
    fun ensureDir(dir: String)
}

data class OverlayLabel(val text: String, val x: Float, val y: Float, val color: Int)

enum class VisionMode { Single, Batch }

/** How the single image is prompted: a text concept or clicks (points / a box). */
enum class InputMode { Text, Click }

/** What a tap on the photo places in Click mode: a positive point, a negative point, or (dragged) a box. */
enum class ClickTool { Positive, Negative, Box }

data class BatchItem(
    val path: String,
    val state: String = "pending",   // pending | running | done | failed | cancelled
    val found: Int = 0,
    val millis: Double = 0.0,
    val error: String? = null,
    val result: SegResult? = null,
    /** This row's stages: the model load (first row only, if it ran), the encode, the prompt, the wall time. */
    val timings: VisionTimings? = null,
)

class VisionViewModel(
    private val backend: SegmentationBackend,
    private val io: VisionIo,
    private val scope: CoroutineScope,
    private val worker: CoroutineDispatcher,
    /** The longest side the preview overlay is computed at; export is always full size. */
    private val previewMax: Int = 768,
    val modelName: String = "SAM 3.1",
) {
    var mode by mutableStateOf(VisionMode.Single)
    var prompt by mutableStateOf("")
    var confidence by mutableStateOf(0.5f)
        private set
    var maskThreshold by mutableStateOf(0.5f)
        private set

    var imagePath by mutableStateOf<String?>(null)
        private set
    var image by mutableStateOf<RgbImage?>(null)
        private set
    var preview by mutableStateOf<RgbImage?>(null)
        private set
    var result by mutableStateOf<SegResult?>(null)
        private set
    /** How long the result on screen took, by stage (the small caption under it). */
    var timings by mutableStateOf<VisionTimings?>(null)
        private set
    // Stages that ran since the last result (a load, the image's encode): shown with the next one.
    private var pendingLoadMs: Double? = null
    private var pendingImageMs: Double? = null
    private var pendingWallMs = 0.0

    private fun takeTimings(promptMs: Double? = null, clickMs: Double? = null, wallMs: Double): VisionTimings {
        val t = VisionTimings(pendingLoadMs, pendingImageMs, promptMs, clickMs, pendingWallMs + wallMs)
        pendingLoadMs = null; pendingImageMs = null; pendingWallMs = 0.0
        return t
    }

    private fun msSince(mark: TimeSource.Monotonic.ValueTimeMark) = mark.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
    val hidden = mutableStateListOf<Int>()

    /** What the overlay shows now: filtered, thresholded at preview size, minus the hidden ones. */
    var shown by mutableStateOf<List<ShownInstance>>(emptyList())
        private set
    /** Every instance above the confidence line (the list, with toggles). */
    var candidates by mutableStateOf<List<SegInstance>>(emptyList())
        private set
    var overlay by mutableStateOf<IntArray?>(null)
        private set

    var busy by mutableStateOf(false)
        private set
    /** What the busy model is doing: "load", "image" (ViT + FPN), "prompt"; null when idle. */
    var stage by mutableStateOf<String?>(null)
        private set
    var status by mutableStateOf<String?>(null)
    var error by mutableStateOf<String?>(null)
    var lastExport by mutableStateOf<List<String>>(emptyList())
        private set

    var batchFolder by mutableStateOf<String?>(null)
        private set
    val batch = mutableStateListOf<BatchItem>()
    var batchDone by mutableStateOf(0)
        private set
    private var batchJob: Job? = null
    private var singleJob: Job? = null
    /** The model's calls run here, apart from the caller: Cancel stops the waiting at once. */
    private val detached = CoroutineScope(SupervisorJob())
    @kotlin.concurrent.Volatile
    private var batchCancel = false

    // ---- click mode state ----
    var inputMode by mutableStateOf(InputMode.Text)
        private set
    /** The current object's points, in image pixels, in the order placed. */
    val points = mutableStateListOf<ClickPoint>()
    /** View mode: only the masks on the photo, no markers / boxes / labels, and taps place nothing. */
    var viewOnly by mutableStateOf(false)

    /** The tool the click mode's selector has on (kept across photos). */
    var clickTool by mutableStateOf(ClickTool.Positive)
    var clickBox by mutableStateOf<Box?>(null)
        private set
    /** The click head's last answer for the current inputs (null: none yet / cleared). */
    var clickResult by mutableStateOf<ClickResult?>(null)
        private set
    /** The candidate shown (of clickResult's K): SAM's best unless the user picked another. */
    var candidate by mutableStateOf(0)
        private set
    /** Masks kept with "Keep as object" (click mode), ids 1, 2, ... */
    val kept = mutableStateListOf<SegInstance>()
    /** A click() is running or queued. */
    var clicking by mutableStateOf(false)
        private set
    /** How many times click() ran (tests: rapid input coalesces). */
    var clickRuns = 0
        private set
    private val inputs = ArrayList<Char>()          // 'p' point / 'b' box, for Undo
    private var clickDirty = false
    private var refineNext = false                  // the next call may refine the shown mask
    private var stashed: SegResult? = null          // the other input mode's result
    val supportsClicks get() = backend.supportsClicks

    /** How many times the model ran (tests: sliders must not add to it). */
    var runs = 0
        private set

    val backendName get() = backend.name
    val backendIsReal get() = backend.isReal
    val backendUnavailable get() = backend.unavailableReason
    /** The synthetic stub (a debug flag only): the tab shows a STUB badge. */
    val backendIsStub get() = backend.unavailableReason == null && !backend.isReal

    /**
     * A model call on the worker that the caller can stop waiting for (Cancel): the call itself
     * runs to its end there (a GPU pass is not interrupted; with submit slicing it is short
     * pieces), its result is dropped, and the next call queues behind it on the one worker.
     */
    private suspend fun <T> onWorker(block: () -> T): T = detached.async(worker) { block() }.await()

    /** Cancel for the single image: the image encode (or load) or the prompt now running. */
    fun cancel() {
        val job = singleJob ?: return
        if (!job.isActive) return
        backend.requestStop()   // a load stops at its next checkpoint
        job.cancel()
    }

    // ---- the model: loaded on request only ---------------------------------------------

    /** SAM 3.1 is in memory. Nothing runs (no encode, prompt or click) until it is: [loadModel]. */
    var modelLoaded by mutableStateOf(backend.loaded)
        private set
    var modelLoading by mutableStateOf(false)
        private set
    /** When the running load started (the tab counts the seconds). */
    var loadStarted by mutableStateOf<TimeSource.Monotonic.ValueTimeMark?>(null)
        private set
    /** The last load's time, ms. */
    var loadMs by mutableStateOf<Double?>(null)
        private set
    /** The load's step: "weights", then "shaders" (the warm-up encode that builds the GPU pipelines). */
    var loadStep by mutableStateOf<String?>(null)
        private set
    /** The warm-up's own share of [loadMs] (ms). */
    var warmupMs by mutableStateOf<Double?>(null)
        private set
    /** The image encode's stage while it runs: "resize" then "vit_fpn" (null otherwise). */
    var encodeStage by mutableStateOf<String?>(null)
        private set
    var encodeStarted by mutableStateOf<TimeSource.Monotonic.ValueTimeMark?>(null)
        private set
    /** The image the model has encoded (prompts and clicks run on it). */
    private var encodedImage: RgbImage? = null
    /** Debug builds: one line per encode with its stages' ms (logcat). */
    var debugLog: ((String) -> Unit)? = null

    /** Asked before a load (the app's memory registry); false: the user cancelled it. */
    var beforeLoad: (suspend (ai.vai.app.model.ModelSpec, Boolean) -> Boolean)? = null

    /** Loads SAM 3.1 (FP16); then encodes the photo already shown, if any. */
    fun loadModel(): Job? {
        if (modelLoaded || modelLoading || backend.unavailableReason != null) return null
        modelLoading = true
        busy = true
        error = null
        return scope.launch {
            singleJob = coroutineContext[Job]
            try {
                if (beforeLoad?.invoke(ai.vai.app.model.ModelCatalog.sam3, true) == false) return@launch
                stage = "load"
                val t0 = TimeSource.Monotonic.markNow()
                loadStarted = t0
                loadStep = "weights"
                onWorker { backend.load(true) {} }
                val weightsMs = backend.lastLoadMs.takeIf { it > 0 } ?: msSince(t0)
                // The first encode of a process builds every GPU pipeline of the encoder (seconds of
                // shader compiling, less once the driver's pipeline cache has them). With a photo shown,
                // its own encode right after does it; without one, a black frame does it now, so the
                // first photo encodes at full speed. Part of the load, and of its time.
                var warm = 0.0
                if (image == null && backend.loaded) {
                    loadStep = "shaders"
                    val w0 = TimeSource.Monotonic.markNow()
                    onWorker { backend.setImage(RgbImage(64, 64, IntArray(64 * 64) { 0xFF000000.toInt() })) {} }
                    warm = msSince(w0)
                    encodedImage = null
                }
                warmupMs = warm.takeIf { it > 0 }
                loadMs = weightsMs + warm
                debugLog?.invoke("load weights ${weightsMs.toInt()} ms, warm-up ${warm.toInt()} ms")
                modelLoaded = backend.loaded
                modelLoading = false
                loadStep = null
                image?.let { if (encodedImage !== it) encode(it) }
            } catch (e: CancellationException) {
                status = "cancelled"
                throw e
            } catch (e: Throwable) {
                error = e.message ?: e.toString()
            } finally {
                modelLoading = false
                loadStep = null
                loadStarted = null
                busy = false
                stage = null
            }
        }
    }

    /** Frees SAM 3.1 (the gear's Unload); the photo stays and is encoded again after the next load. */
    fun unloadModel(): Job? {
        if (busy || clicking || !modelLoaded) return null
        return scope.launch { releaseModel() }
    }

    /** Unloads the model (also before its files are deleted). False while it is busy. */
    suspend fun releaseModel(): Boolean {
        if (busy || clicking) return false
        withContext(worker) { backend.close() }
        modelLoaded = backend.loaded
        encodedImage = null
        return true
    }

    /** The encode in stages (resize, ViT + FPN), timed; the same computation as before. */
    private suspend fun encode(img: RgbImage) {
        stage = "image"
        val t0 = TimeSource.Monotonic.markNow()
        encodeStarted = t0
        encodeStage = "resize"
        try {
            onWorker { backend.setImage(img) { st -> scope.launch { if (encodeStarted == t0) encodeStage = st } } }
        } finally {
            encodeStage = null
            encodeStarted = null
        }
        val wall = msSince(t0)
        pendingImageMs = backend.lastImageMs.takeIf { it > 0 } ?: wall
        pendingWallMs += wall
        encodedImage = img
        status = "image"
        debugLog?.invoke("vision encode ${img.width}x${img.height}: resize ${fixed1(backend.lastPrepMs)} ms, " +
            "vit+fpn ${fixed1(backend.lastVisionMs)} ms, engine ${fixed1(backend.lastImageMs)} ms, wall ${fixed1(wall)} ms")
    }

    private fun fixed1(x: Double) = (kotlin.math.round(x * 10) / 10).toString()

    /** The X on the photo: drop the photo, its result and every click; the next photo starts clean. */

    fun closeImage() {
        cancel()
        val had = image != null
        saveSession()
        // The engine keeps the photo's features: Undo right after needs no encode (encodedImage stays).
        image = null; preview = null; imagePath = null; overlay = null
        result = null; stashed = null; timings = null
        resetClicks(keepObjects = false)
        exemplars.clear(); selectedExemplar = null
        clearHistory()
        hidden.clear()
        recompute()
        status = null; error = null
        if (had) notify("photoClosed")
    }

    fun openImage(path: String): Job = scope.launch {
        singleJob = coroutineContext[Job]
        error = null
        busy = true
        try {
            val img = withContext(worker) { io.loadImage(path) }
            val replaced = image != null
            if (replaced) saveSession()
            imagePath = path
            image = img
            preview = downscale(img, previewMax)
            result = null
            stashed = null
            resetClicks(keepObjects = false)
            exemplars.clear(); selectedExemplar = null
            clearHistory()
            if (replaced) notify("photoReplaced")
            hidden.clear()
            recompute()
            // Not installed or not loaded: only shown; encoded once the model is loaded (the tab says so).
            timings = null
            pendingLoadMs = null; pendingImageMs = null; pendingWallMs = 0.0
            encodedImage = null
            if (backend.unavailableReason != null || !modelLoaded) { status = "needsModel"; return@launch }
            encode(img)
        } catch (e: CancellationException) {
            // Not encoded: no prompt may run on it (the backend's image is unknown now).
            image = null; preview = null; imagePath = null; overlay = null
            status = "cancelled"
            throw e
        } catch (e: Throwable) {
            error = e.message ?: e.toString()
        } finally {
            busy = false
            stage = null
        }
    }

    /** Nothing loads implicitly: a call that needs the model without it says so. */
    private fun needModel(): Boolean {
        if (modelLoaded) return false
        status = "needsModel"
        return true
    }

    fun run(): Job? {
        val img = image ?: return null
        val concept = prompt.trim()
        val boxes = if (supportsExemplars) exemplars.toList() else emptyList()
        if ((concept.isEmpty() && boxes.isEmpty()) || busy) return null
        if (needModel()) return null
        busy = true
        error = null
        // singleJob is set as soon as launch returns, so a cancel right after run() finds it; ATOMIC:
        // a cancel before the body starts still runs it to its first suspension (the finally resets busy).
        val job = scope.launch(start = kotlinx.coroutines.CoroutineStart.ATOMIC) {
            try {
                if (encodedImage !== img) encode(img)
                stage = "prompt"
                val wasLoaded = backend.loaded
                val t0 = TimeSource.Monotonic.markNow()
                val r0 = onWorker { if (boxes.isEmpty()) backend.segment(concept) else backend.segment(concept, boxes) }
                // Boxes alone: the instances have no concept name; the UI says "example" for them.
                val r = if (concept.isEmpty()) r0.copy(instances = r0.instances.map { it.copy(label = EXEMPLAR_LABEL) }) else r0
                val wall = msSince(t0)
                // An image opened before the model was there loads it inside segment().
                if (!wasLoaded && backend.loaded) pendingLoadMs = backend.lastLoadMs.takeIf { it > 0 }
                runs++
                check(r.imageWidth == img.width && r.imageHeight == img.height) { "result is for another image" }
                result = r
                timings = takeTimings(promptMs = r.millis, wallMs = wall)
                hidden.clear()
                recompute()
                status = "done"
            } catch (e: CancellationException) {
                status = "cancelled"   // the last result stays
                throw e
            } catch (e: Throwable) {
                error = e.message ?: e.toString()
            } finally {
                busy = false
                stage = null
            }
        }
        singleJob = job
        return job
    }

    fun changeConfidence(v: Float) {
        confidence = v.coerceIn(0f, 1f)
        recompute()
    }

    fun changeMaskThreshold(v: Float) {
        maskThreshold = v.coerceIn(0.01f, 0.99f)
        recompute()
    }

    fun toggle(id: Int) {
        if (id in hidden) hidden.remove(id) else hidden.add(id)
        recompute()
    }

    fun showAll(on: Boolean) {
        hidden.clear()
        if (!on) hidden.addAll(candidates.map { it.id })
        recompute()
    }

    /** Re-filters the kept result: no model call. */
    private fun recompute() {
        val r = result
        val p = preview
        if (r == null || p == null) {
            candidates = emptyList(); shown = emptyList(); overlay = null
            return
        }
        candidates = PostProcess.filter(r.instances, if (inputMode == InputMode.Click) 0f else confidence)
        shown = candidates.filter { it.id !in hidden }.map { inst ->
            val m = PostProcess.binarize(inst.mask, p.width, p.height, maskThreshold)
            val box = PostProcess.scale(inst.box, r.imageWidth, r.imageHeight, p.width, p.height)
            ShownInstance(inst.copy(box = box), m, Palette.of(inst.id))
        }
        overlay = Overlay.compose(p, shown, stroke = 0)
    }

    /** The masks shown on the photo, united at its full size (the 3D input); null: no photo or no mask. */
    fun objectMask(): BinaryMask? {
        val img = image ?: return null
        if (mode != VisionMode.Single) return null
        val visible = candidates.filter { it.id !in hidden }
        if (visible.isEmpty()) return null
        val bits = BooleanArray(img.width * img.height)
        for (inst in visible) {
            val m = PostProcess.binarize(inst.mask, img.width, img.height, maskThreshold)
            for (i in bits.indices) if (m.bits[i]) bits[i] = true
        }
        return BinaryMask(img.width, img.height, bits).takeIf { it.area > 0 }
    }

    /** The full-resolution overlay and JSON of the current result, into [dir]. Returns the files. */
    /** [publish]: a copy where other apps see it (the shown path), or null to show the saved one. */
    fun export(dir: String, publish: (String) -> String? = { null }): Job? {
        val r = result ?: return null
        val img = image ?: return null
        val path = imagePath ?: return null
        return scope.launch {
            try {
                lastExport = withContext(worker) { exportOne(dir, path, img, r).map { publish(it) ?: it } }
                status = "exported"
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                error = e.message ?: e.toString()
            }
        }
    }

    private fun exportOne(dir: String, path: String, img: RgbImage, r: SegResult): List<String> {
        io.ensureDir(dir)
        val visible = PostProcess.filter(r.instances, if (inputMode == InputMode.Click) 0f else confidence).filter { it.id !in hidden }
        val full = visible.map { ShownInstance(it, PostProcess.binarize(it.mask, img.width, img.height, maskThreshold), Palette.of(it.id)) }
        val stroke = max(2, (max(img.width, img.height) / 300f).roundToInt())
        val argb = Overlay.compose(img, full, stroke = stroke)
        val base = io.fileName(path).substringBeforeLast('.')
        val png = io.join(dir, "${base}_overlay.png")
        val json = io.join(dir, "$base.json")
        io.writeOverlayPng(png, argb, img.width, img.height,
            full.map { OverlayLabel(label(it.instance), it.instance.box.x0, it.instance.box.y0, it.color) })
        io.writeText(json, jsonPretty.encodeToString(JsonObject.serializer(),
            SegExport.json(r, full, io.fileName(path), confidence, maskThreshold, modelName)))
        return listOf(png, json)
    }

    // ---- exemplar boxes (Text mode) ----------------------------------------------------------

    /** True when the backend takes exemplar boxes with (or instead of) the text. */
    val supportsExemplars get() = backend.supportsExemplars

    /** The example boxes on this photo (image pixels), in the order drawn. */
    val exemplars = mutableStateListOf<Exemplar>()

    /** The box tool's polarity: + "more like this" or − "not this". */
    var exemplarPositive by mutableStateOf(true)

    /** The tapped box (index into [exemplars]), offered for deletion; null: none. */
    var selectedExemplar by mutableStateOf<Int?>(null)

    /** A dragged box (image pixels, any corner order) of the current polarity; tiny drags are dropped. */
    fun addExemplar(b: Box): Boolean {
        val img = image ?: return false
        val box = PostProcess.clamp(Box(minOf(b.x0, b.x1), minOf(b.y0, b.y1), maxOf(b.x0, b.x1), maxOf(b.y0, b.y1)), img.width, img.height)
        if (box.width < 2f || box.height < 2f) return false
        record("exemplar")
        exemplars += Exemplar(box, exemplarPositive)
        selectedExemplar = null
        return true
    }

    /** A tap at image pixels: selects the last-drawn box under it, or clears the selection. */
    fun selectExemplarAt(x: Float, y: Float): Int? {
        val i = exemplars.indices.lastOrNull { val b = exemplars[it].box; x in b.x0..b.x1 && y in b.y0..b.y1 }
        selectedExemplar = i
        return i
    }

    /** Deletes box [i] (its ✕): a step of the history, offered back at once. */
    fun deleteExemplar(i: Int) {
        if (i !in exemplars.indices) return
        record("delete")
        exemplars.removeAt(i)
        selectedExemplar = null
        notify("boxDeleted")
    }

    /** Takes back the last step (↶): kept for the box row; the same history as [undo]. */
    fun undoExemplar(): Boolean = undo()

    /** ✕ in Text mode: every box, as one step (offered back at once). */
    fun clearExemplars() {
        if (exemplars.isEmpty()) return
        record("clear")
        exemplars.clear()
        selectedExemplar = null
        notify("cleared")
    }

    // ---- the photo's input history: ↶ / Back / ↷, and the snackbar ----------------------------

    /** The input on the photo at one step: restoring it needs no model call when [clickFor] matches. */
    data class InputState(
        val inputMode: InputMode,
        val points: List<ClickPoint>,
        val clickBox: Box?,
        val inputs: List<Char>,
        val clickResult: ClickResult?,
        /** The points and box [clickResult] was computed for (null: none / unknown). */
        val clickFor: Pair<List<ClickPoint>, Box?>?,
        val candidate: Int,
        val kept: List<SegInstance>,
        val exemplars: List<Exemplar>,
    )

    private class Step(val kind: String, val state: InputState)

    private var undoSteps = ArrayDeque<Step>()
    private var redoSteps = ArrayDeque<Step>()

    /** Steps that ↶ / Back can take back, and ↷ redo (observable). */
    var undoDepth by mutableStateOf(0)
        private set
    var redoDepth by mutableStateOf(0)
        private set

    private var clickFor: Pair<List<ClickPoint>, Box?>? = null

    private fun captureInput() = InputState(inputMode, points.toList(), clickBox, inputs.toList(), clickResult, clickFor,
        candidate, kept.toList(), exemplars.toList())

    private fun syncDepth() { undoDepth = undoSteps.size; redoDepth = redoSteps.size }

    /** Before an input changes: the state as it is, for ↶ (a new step drops ↷). */
    private fun record(kind: String) {
        undoSteps.addLast(Step(kind, captureInput()))
        while (undoSteps.size > HISTORY) undoSteps.removeFirst()
        redoSteps.clear()
        syncDepth()
    }

    private fun applyInput(st: InputState) {
        if (st.inputMode != inputMode) changeInputMode(st.inputMode)
        points.clear(); points.addAll(st.points)
        clickBox = st.clickBox
        inputs.clear(); inputs.addAll(st.inputs)
        kept.clear(); kept.addAll(st.kept)
        exemplars.clear(); exemplars.addAll(st.exemplars)
        selectedExemplar = null
        refineNext = false
        val current = st.points to st.clickBox
        if (st.clickResult != null && st.clickFor == current) {
            clickResult = st.clickResult; clickFor = st.clickFor; candidate = st.candidate
        } else {
            clickResult = null; clickFor = null; candidate = 0
        }
        showClicks()
        // A step whose mask was still on its way: computed again (no refinement).
        if (clickResult == null && (points.isNotEmpty() || clickBox != null)) requestClick()
    }

    /** ↶ / Back: the step before (switching to its input mode when it was the other one). */
    fun undo(): Boolean = undo(announce = true)

    private fun undo(announce: Boolean): Boolean {
        val step = undoSteps.removeLastOrNull() ?: return false
        redoSteps.addLast(Step(step.kind, captureInput()))
        applyInput(step.state)
        syncDepth()
        if (announce) notify(if (step.kind == "exemplar") "boxUndone" else "undone")
        return true
    }

    /** ↷: the step ↶ took back. */
    fun redo(): Boolean {
        val step = redoSteps.removeLastOrNull() ?: return false
        undoSteps.addLast(Step(step.kind, captureInput()))
        applyInput(step.state)
        syncDepth()
        return true
    }

    private fun clearHistory() {
        undoSteps.clear(); redoSteps.clear(); syncDepth()
    }

    /** True when system Back has a step to take back on this photo. */
    val backUndoes: Boolean
        get() = mode == VisionMode.Single && image != null && undoDepth > 0

    /** System Back on the photo: one step back; false: nothing (the tab history goes next). */
    fun back(): Boolean = backUndoes && undo()

    /** What just happened that can be taken back (the snackbar); [seq] tells repeats apart. */
    data class Notice(val kind: String, val seq: Int)

    var notice by mutableStateOf<Notice?>(null)
        private set
    private var noticeSeq = 0

    private fun notify(kind: String) { notice = Notice(kind, ++noticeSeq) }

    /** The snackbar's action: redo what ↶ took, undo a clear / delete, or bring the photo back. */
    fun noticeAction(n: Notice): Boolean = when (n.kind) {
        "undone", "boxUndone" -> redo()
        "cleared", "boxDeleted" -> undo(announce = false)
        "photoClosed", "photoReplaced" -> { restorePhoto(); true }
        else -> false
    }

    // ---- photos left behind: Undo after close / replace, and the recent list -------------------

    /** A photo with everything on it, kept for this session only (memory; nothing written). */
    class PhotoSession(
        val path: String,
        /** The decoded photo: kept for the last one left (restored without reloading). */
        val image: RgbImage?,
        val preview: RgbImage,
        val prompt: String,
        val input: InputState,
        val result: SegResult?,
        val stashed: SegResult?,
        val timings: VisionTimings?,
        internal val undo: List<Any>,
        internal val redo: List<Any>,
    ) {
        fun withoutImage() = PhotoSession(path, null, preview, prompt, input, result, stashed, timings, undo, redo)
    }

    /** The last photos left (most recent first, at most [RECENT]); not the one shown. */
    val recent = mutableStateListOf<PhotoSession>()

    private var closed: PhotoSession? = null

    private fun saveSession() {
        val img = image ?: return
        val path = imagePath ?: return
        val p = preview ?: return
        val sess = PhotoSession(path, img, p, prompt, captureInput(), result, stashed, timings, undoSteps.toList(), redoSteps.toList())
        closed = sess
        recent.removeAll { it.path == path }
        for (i in recent.indices) if (recent[i].image != null) recent[i] = recent[i].withoutImage()
        recent.add(0, sess)
        while (recent.size > RECENT) recent.removeAt(recent.lastIndex)
    }

    /** Undo of a close / replace: the photo left last, as it was. */
    fun restorePhoto(): Job? = closed?.let { restoreSession(it) }

    /** A photo from the recent list, with its results (encoded again if the engine has another photo). */
    fun openRecent(index: Int): Job? = recent.getOrNull(index)?.let { restoreSession(it) }

    @Suppress("UNCHECKED_CAST")
    private fun restoreSession(sess: PhotoSession): Job = scope.launch {
        singleJob = coroutineContext[Job]
        error = null
        busy = true
        try {
            val img = sess.image ?: withContext(worker) { io.loadImage(sess.path) }
            if (image != null && imagePath != sess.path) saveSession()
            recent.removeAll { it.path == sess.path }
            if (closed?.path == sess.path) closed = null
            mode = VisionMode.Single
            imagePath = sess.path
            image = img
            preview = sess.preview
            prompt = sess.prompt
            resetClicks(keepObjects = false)
            exemplars.clear(); selectedExemplar = null
            inputMode = sess.input.inputMode
            result = sess.result
            stashed = sess.stashed
            timings = sess.timings
            hidden.clear()
            undoSteps = ArrayDeque(sess.undo as List<Step>)
            redoSteps = ArrayDeque(sess.redo as List<Step>)
            syncDepth()
            applyInput(sess.input)
            recompute()
            status = null
            if (backend.unavailableReason == null && modelLoaded && encodedImage !== img) encode(img)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            error = e.message ?: e.toString()
        } finally {
            busy = false
            stage = null
        }
    }

    // ---- click mode -----------------------------------------------------------------------

    /** Text or Click: each keeps its own result, shown again when switched back. */
    fun changeInputMode(m: InputMode) {
        if (m == inputMode) return
        val other = stashed
        stashed = result
        inputMode = m
        result = other
        hidden.clear()
        recompute()
    }

    /** A tap (positive) or a long-press (negative) at image pixels. */
    fun addPoint(x: Float, y: Float, positive: Boolean) {
        if (image == null) return
        record("point")
        points += ClickPoint(x.coerceIn(0f, (image!!.width - 1).toFloat()), y.coerceIn(0f, (image!!.height - 1).toFloat()), positive)
        inputs += 'p'
        refineNext = clickResult != null
        requestClick()
    }

    /**
     * A tap at image pixels with the selected [clickTool]: a point of its polarity; [negative]
     * (a long-press or a right-click) is a negative point with any tool. A plain tap with the
     * Box tool places nothing (a box is dragged). True when a point was placed.
     */
    fun tap(x: Float, y: Float, negative: Boolean = false): Boolean {
        val positive = when {
            negative -> false
            clickTool == ClickTool.Box -> return false
            else -> clickTool == ClickTool.Positive
        }
        if (image == null) return false
        addPoint(x, y, positive)
        return true
    }

    /** A dragged box (image pixels, any corner order); a new box replaces the old one. */
    fun setBox(b: Box) {
        val img = image ?: return
        val box = PostProcess.clamp(Box(minOf(b.x0, b.x1), minOf(b.y0, b.y1), maxOf(b.x0, b.x1), maxOf(b.y0, b.y1)), img.width, img.height)
        if (box.width < 2f || box.height < 2f) return
        record("box")
        if (clickBox == null) inputs += 'b'
        clickBox = box
        refineNext = false   // a box changes the object's extent: start from it
        requestClick()
    }

    /** ↶ in Click mode: the step before (the same history as [undo]). */
    fun undoClick(): Boolean = undo()

    /** ✕ in Click mode: the current object's inputs and every kept object, as one step (offered back). */
    fun clearClicks() {
        if (points.isEmpty() && clickBox == null && kept.isEmpty()) return
        record("clear")
        resetClicks(keepObjects = false)
        showClicks()
        notify("cleared")
    }

    /** Another of the K candidates (one point only): no model call. */
    fun pickCandidate(k: Int) {
        val r = clickResult ?: return
        if (k !in r.iou.indices || k == candidate) return
        record("candidate")
        candidate = k
        showClicks()
    }

    /** Adds the shown mask to the objects; the next input starts a new object. */
    fun keepObject() {
        val cur = currentObject() ?: return
        record("keep")
        kept += cur
        resetClicks(keepObjects = true)
        showClicks()
    }

    private fun resetClicks(keepObjects: Boolean) {
        points.clear()
        clickBox = null
        inputs.clear()
        clickResult = null
        clickFor = null
        candidate = 0
        refineNext = false
        clickDirty = false
        if (!keepObjects) kept.clear()
    }

    private fun currentObject(): SegInstance? {
        val r = clickResult ?: return null
        val k = candidate.coerceIn(0, r.iou.size - 1)
        val mask = r.mask(k)
        val box = PostProcess.boxOf(PostProcess.binarize(mask, r.maskSize, r.maskSize, 0.5f))
            ?.let { PostProcess.scale(it, r.maskSize, r.maskSize, r.imageWidth, r.imageHeight) } ?: Box(0f, 0f, 0f, 0f)
        return SegInstance(kept.size + 1, CLICK_LABEL, r.iou[k], box, mask)
    }

    /** The click result as what the overlay, the list and Export show: the kept objects, then the current one. */
    private fun showClicks() {
        if (inputMode != InputMode.Click) return
        val img = image ?: return
        val cur = currentObject()
        val all = kept + listOfNotNull(cur)
        result = if (all.isEmpty()) null else SegResult(img.width, img.height, "click", all,
            presenceScore = clickResult?.let { 1f / (1f + kotlin.math.exp(-it.objectScore)) } ?: 1f,
            backend = backend.name, millis = clickResult?.millis ?: 0.0)
        hidden.clear()
        recompute()
    }

    /**
     * Runs click() with every input so far, off the UI thread. While one runs, new input only
     * marks it stale: when it ends, one more call runs with the latest inputs (the latest wins;
     * a stale answer is never shown).
     */
    private fun requestClick() {
        if (image == null || backend.unavailableReason != null) return
        if (needModel()) return
        if (clicking) { clickDirty = true; return }
        clicking = true
        error = null
        scope.launch {
            try {
                val img0 = image
                if (img0 != null && encodedImage !== img0) encode(img0)
                stage = "click"
                do {
                    clickDirty = false
                    if (points.isEmpty() && clickBox == null) break
                    val pts = points.toList()
                    val box = clickBox
                    if (clickResult != null && clickFor == (pts to box)) break   // a restored step: shown already
                    val multi = pts.size == 1 && box == null
                    val prev = clickResult?.takeIf { refineNext }?.let { it.logits[candidate.coerceIn(0, it.logits.size - 1)] }
                    val t0 = TimeSource.Monotonic.markNow()
                    val r = onWorker { backend.click(pts, box, multi, prev) }
                    val wall = msSince(t0)
                    clickRuns++
                    if (image !== img0) break   // another photo opened meanwhile: drop it
                    // Input arrived (or ↶ went back) meanwhile: run again with what is there now.
                    if (clickDirty || points.toList() != pts || clickBox != box) { clickDirty = true; continue }
                    clickResult = r
                    clickFor = pts to box
                    timings = takeTimings(clickMs = r.millis, wallMs = wall)
                    candidate = r.best
                    showClicks()
                } while (clickDirty)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                error = e.message ?: e.toString()
            } finally {
                clicking = false
                stage = null
            }
        }
    }

    // ---- batch --------------------------------------------------------------------------

    fun openFolder(folder: String): Job = scope.launch {
        error = null
        try {
            val files = withContext(worker) { io.listImages(folder) }
            batchFolder = folder
            batch.clear()
            batch.addAll(files.map { BatchItem(it) })
            batchDone = 0
            mode = VisionMode.Batch
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            error = e.message ?: e.toString()
        }
    }

    /** Runs the prompt on every image of the folder, one after another; [exportDir] non-null also exports each. */
    fun runBatch(exportDir: String? = null): Job? {
        val concept = prompt.trim()
        if (concept.isEmpty() || batch.isEmpty() || busy) return null
        if (needModel()) return null
        busy = true
        batchCancel = false
        batchDone = 0
        for (i in batch.indices) batch[i] = BatchItem(batch[i].path)
        val job = scope.launch {
            try {
                for (i in batch.indices) {
                    if (batchCancel) {
                        for (j in i until batch.size) batch[j] = batch[j].copy(state = "cancelled")
                        break
                    }
                    ensureActive()
                    batch[i] = batch[i].copy(state = "running")
                    val item = batch[i]
                    try {
                        val t0 = TimeSource.Monotonic.markNow()
                        var imageMs = 0.0
                        val r = withContext(worker) {
                            val img = io.loadImage(item.path)
                            val ti = TimeSource.Monotonic.markNow()
                            backend.setImage(img)
                            encodedImage = img
                            imageMs = backend.lastImageMs.takeIf { it > 0 } ?: msSince(ti)
                            val res = backend.segment(concept)
                            if (exportDir != null) {
                                val visible = PostProcess.filter(res.instances, confidence)
                                val full = visible.map { ShownInstance(it, PostProcess.binarize(it.mask, img.width, img.height, maskThreshold), Palette.of(it.id)) }
                                val base = io.fileName(item.path).substringBeforeLast('.')
                                io.ensureDir(exportDir)
                                io.writeText(io.join(exportDir, "$base.json"), jsonPretty.encodeToString(JsonObject.serializer(),
                                    SegExport.json(res, full, io.fileName(item.path), confidence, maskThreshold, modelName)))
                            }
                            res
                        }
                        runs++
                        val load = pendingLoadMs; val loadWall = pendingWallMs
                        pendingLoadMs = null; pendingImageMs = null; pendingWallMs = 0.0
                        batch[i] = item.copy(state = "done", result = r, millis = r.millis,
                            found = PostProcess.filter(r.instances, confidence).size,
                            timings = VisionTimings(load, imageMs, r.millis, null, loadWall + msSince(t0)))
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Throwable) {
                        batch[i] = item.copy(state = "failed", error = e.message ?: e.toString())
                    }
                    batchDone = i + 1
                }
            } finally {
                busy = false
            }
        }
        batchJob = job
        return job
    }

    fun cancelBatch() {
        batchCancel = true
        backend.requestStop()
    }

    /** Opens a finished batch row in the single view, with its kept result (no re-run). */
    fun openBatchItem(index: Int): Job? {
        val item = batch.getOrNull(index) ?: return null
        val r = item.result
        return scope.launch {
            try {
                val img = withContext(worker) { io.loadImage(item.path) }
                if (image != null) saveSession()
                imagePath = item.path
                image = img
                preview = downscale(img, previewMax)
                result = r
                timings = item.timings
                resetClicks(keepObjects = false)
                exemplars.clear(); selectedExemplar = null
                clearHistory()
                hidden.clear()
                recompute()
                mode = VisionMode.Single
                if (modelLoaded) { withContext(worker) { backend.setImage(img) }; encodedImage = img }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                error = e.message ?: e.toString()
            }
        }
    }

    companion object {
        /** A click-made object has no concept name; the UI shows "Selection n · IoU x%" for it. */
        const val CLICK_LABEL = "(click)"
        /** Steps ↶ / Back can take back per photo. */
        const val HISTORY = 30
        /** Photos in the recent list. */
        const val RECENT = 5
        /** Found from example boxes alone (no text): the UI shows its word for "example" instead. */
        const val EXEMPLAR_LABEL = "(exemplar)"
        fun label(i: SegInstance) = "${i.label} ${(i.score * 100).roundToInt()}%"
        fun label(i: SegInstance, clickWord: String, exemplarWord: String = "example") = when (i.label) {
            CLICK_LABEL -> "$clickWord ${i.id} · IoU ${(i.score * 100).roundToInt()}%"
            EXEMPLAR_LABEL -> "$exemplarWord ${(i.score * 100).roundToInt()}%"
            else -> label(i)
        }

        private val jsonPretty = Json { prettyPrint = true }

        /** Box-filtered downscale so the longer side is at most [maxSide] (the image itself when it fits). */
        fun downscale(img: RgbImage, maxSide: Int): RgbImage {
            val longest = max(img.width, img.height)
            if (longest <= maxSide) return img
            val s = maxSide.toFloat() / longest
            val w = max(1, (img.width * s).roundToInt())
            val h = max(1, (img.height * s).roundToInt())
            val out = IntArray(w * h)
            for (y in 0 until h) {
                val sy0 = y * img.height / h
                val sy1 = max(sy0 + 1, (y + 1) * img.height / h)
                for (x in 0 until w) {
                    val sx0 = x * img.width / w
                    val sx1 = max(sx0 + 1, (x + 1) * img.width / w)
                    var r = 0L; var g = 0L; var b = 0L; var n = 0
                    for (yy in sy0 until sy1) for (xx in sx0 until sx1) {
                        val p = img.argb[yy * img.width + xx]
                        r += (p shr 16) and 0xFF; g += (p shr 8) and 0xFF; b += p and 0xFF; n++
                    }
                    out[y * w + x] = (0xFF shl 24) or ((r / n).toInt() shl 16) or ((g / n).toInt() shl 8) or (b / n).toInt()
                }
            }
            return RgbImage(w, h, out)
        }
    }
}
