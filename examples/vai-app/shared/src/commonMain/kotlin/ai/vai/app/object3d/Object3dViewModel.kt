/*=============================================================================
  Written by   (contributor)
  3D           The "3D로 만들기" job and the viewer.

    Job      start(photo, mask): the photo with the mask in alpha goes to a
             new folder under Object3dIo.workRoot(); the backend runs there
             (on [jobs], a blocking subprocess), its progress shown per stage
             with the elapsed time; cancel() stops it. When it ends the
             viewer opens on its PLY.
    Viewer   the scene is loaded into vAi's splat renderer (engine thread);
             a frame is drawn only when something asks for one (size,
             camera, background): requests are conflated, so a drag never
             queues more than one frame behind the one being drawn. While
             dragging frames are drawn at half size; when the drag ends,
             once more at full size.
=============================================================================*/

package ai.vai.app.object3d

import ai.vai.app.vision.RgbImage
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt
import kotlin.time.TimeSource

class Object3dViewModel(
    val backend: ObjectTo3d,
    val renderer: SplatRenderer,
    private val io: Object3dIo,
    private val scope: CoroutineScope,
    /** The engine thread (every vAi call). */
    private val worker: CoroutineDispatcher,
    /** Where the blocking job and file work run. */
    private val jobs: CoroutineDispatcher,
    private val newJobName: () -> String = { "job-" + kotlin.random.Random.nextLong(1L shl 40).toString(36) },
) {
    enum class Phase { Idle, Running, Done, Failed, Cancelled }

    var phase by mutableStateOf(Phase.Idle)
        private set
    var progress by mutableStateOf<Obj3dProgress?>(null)
        private set
    var started by mutableStateOf<TimeSource.Monotonic.ValueTimeMark?>(null)
        private set
    /** The finished job's time, seconds. */
    var elapsedSeconds by mutableStateOf<Double?>(null)
        private set
    var result by mutableStateOf<Obj3dResult?>(null)
        private set
    var error by mutableStateOf<String?>(null)
        private set
    /** The job's last log line (shown small under the progress). */
    var lastLog by mutableStateOf<String?>(null)
        private set
    private var job: Job? = null

    val running get() = phase == Phase.Running

    // ---- the 3D tab: a photo, the object as its cutout or SAM 3.1's mask ----

    /** The photo shown in the 3D tab. */
    var photo by mutableStateOf<Photo3d?>(null)
        private set
    /** How SAM 3.1 picks the object on a photo without a cutout: by text, by points, or by a box. */
    var pick by mutableStateOf(Pick3d.Click)
    /** Why the last photo could not be opened. */
    var photoError by mutableStateOf<String?>(null)
        private set
    var opening by mutableStateOf(false)
        private set

    /** The photo's own object: its cutout (alpha); null: a plain photo (SAM 3.1 picks it). */
    fun photoMask(): BooleanArray? = photo?.cutout

    /** The ✕ on the photo: no photo (the last result stays to view). */
    fun closePhoto() {
        if (running) return
        photo = null; photoError = null
        if (phase != Phase.Done) phase = Phase.Idle
    }

    /** Opens a photo, then [then] with it (the caller starts a cutout's job: SAM 3.1 has to go first). */
    fun openPhoto(path: String, then: suspend (Photo3d) -> Unit = {}): Job = scope.launch {
        if (running) return@launch
        opening = true; photoError = null
        try {
            val p = withContext(jobs) { io.loadPhoto(path) }
            photo = p
            phase = Phase.Idle; result = null; error = null
            then(p)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            photoError = e.message ?: e.toString()
        } finally {
            opening = false
        }
    }

    fun startPhoto(): Job? {
        val p = photo ?: return null
        val m = photoMask() ?: return null
        return start(p.image, m)
    }

    /** The photo with [mask] (true: the object, image pixels) to a 3D object. */
    fun start(image: RgbImage, mask: BooleanArray): Job? {
        if (running) return null
        require(mask.size == image.width * image.height) { "mask ${mask.size} for ${image.width}x${image.height}" }
        backend.unavailableReason?.let { error = it; phase = Phase.Failed; return null }
        phase = Phase.Running
        progress = Obj3dProgress(Obj3dStage.Load)
        error = null; result = null; lastLog = null; elapsedSeconds = null
        val t0 = TimeSource.Monotonic.markNow()
        started = t0
        val j = scope.launch {
            try {
                val r = withContext(jobs) {
                    val dir = io.join(io.workRoot(), newJobName())
                    io.ensureDir(dir)
                    val png = io.join(dir, "input.png")
                    io.writeRgbaPng(png, image.argb, mask, image.width, image.height)
                    backend.run(png, dir, onProgress = { p -> scope.launch { if (phase == Phase.Running) progress = p } },
                        onLog = { line -> scope.launch { lastLog = line } })
                }
                result = r
                progress = Obj3dProgress(Obj3dStage.Done)
                phase = Phase.Done
                elapsedSeconds = t0.elapsedNow().inWholeMilliseconds / 1000.0
                openViewer(r.plyPath, turn = true)
            } catch (e: CancellationException) {
                phase = Phase.Cancelled
                throw e
            } catch (e: Obj3dCancelled) {
                phase = Phase.Cancelled
            } catch (e: Throwable) {
                error = e.message ?: e.toString()
                phase = Phase.Failed
            } finally {
                if (phase == Phase.Running) phase = Phase.Cancelled
                started = null
                job = null
            }
        }
        job = j
        return j
    }

    /** Stops the running job (the subprocess is killed). */
    fun cancel() {
        if (!running) return
        backend.cancel()
        job?.cancel()
    }

    // ---- viewer --------------------------------------------------------------------------

    /** A drawn view: ARGB [height * width]. */
    class Frame(val argb: IntArray, val width: Int, val height: Int, val ms: Double)

    var viewerOpen by mutableStateOf(false)
        private set
    var viewerPly by mutableStateOf<String?>(null)
        private set
    var bounds by mutableStateOf<SplatBounds?>(null)
        private set
    var camera by mutableStateOf<OrbitCamera?>(null)
        private set
    var background by mutableStateOf(SplatBackground.White)
    var frame by mutableStateOf<Frame?>(null)
        private set
    var viewerError by mutableStateOf<String?>(null)
        private set
    /** Frames drawn (tests, the viewer's corner). */
    var frames by mutableStateOf(0)
        private set
    var dragging by mutableStateOf(false)
        private set
    /** Note after a save ("saved to …"). */
    var saved by mutableStateOf<String?>(null)
        private set

    var scene: SplatScene? = null   // the loaded object (the drawer's), for stats
        private set
    private var viewW = 0
    private var viewH = 0
    private val requests = Channel<Unit>(Channel.CONFLATED)
    private var drawer: Job? = null

    /** The PLYs the app made (its jobs) or saved into [extraDirs], newest first. */
    fun savedPlys(extraDirs: List<String>): List<SavedPly> = io.savedPlys(extraDirs)

    /** Loads [plyPath] into the renderer and opens the viewer on it. */
    fun openViewer(plyPath: String, turn: Boolean = false): Job = scope.launch {
        viewerError = null; saved = null
        viewerOpen = true
        viewerPly = plyPath
        try {
            val s = withContext(worker) { scene?.close(); scene = null; renderer.load(plyPath) }
            scene = s
            bounds = s.bounds
            // The job's pose (result.json beside the PLY): the photo's view and vertical.
            val basis = io.readText(plyPath.substringBeforeLast('/') + "/result.json")
                ?.let { OrbitCamera.poseRotation(it) }?.let { OrbitCamera.poseBasis(it) }
            camera = OrbitCamera.framing(s.bounds, basis)
            if (drawer == null) drawer = scope.launch { for (r in requests) drawNow() }
            requestFrame()
            if (turn) turnPending = true
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            viewerError = e.message ?: e.toString()
        }
    }

    fun closeViewer() {
        viewerOpen = false
        turnPending = false
        drawer?.cancel(); drawer = null
        val s = scene
        scene = null; frame = null; bounds = null; camera = null
        if (s != null) scope.launch(worker) { s.close() }
    }

    /** The viewer's size in pixels (a frame for it is drawn). */
    fun resize(width: Int, height: Int) {
        if (width == viewW && height == viewH) return
        viewW = width; viewH = height
        requestFrame()
    }

    /**
     * A new object turns once by itself (about 3 s) so it reads as 3D at once. The view runs it
     * ([turnStep] per frame) while it is on screen; a touch or any other camera change stops it.
     */
    var turnPending by mutableStateOf(false)

    /** One step of the turn; false when the turn is over (the user moved the view, or it closed). */
    fun turnStep(deg: Float, expected: OrbitCamera?): OrbitCamera? {
        val c = camera ?: return null
        if (dragging || !viewerOpen || (expected != null && c != expected)) return null
        val next = c.copy(yawDeg = c.yawDeg + deg)
        camera = next
        requestFrame()
        return next
    }

    fun dragBy(dx: Float, dy: Float) {
        turnPending = false
        val c = camera ?: return
        dragging = true
        camera = c.drag(dx, dy, viewH.toFloat().coerceAtLeast(1f))
        requestFrame()
    }

    fun dragEnd() {
        if (!dragging) return
        dragging = false
        requestFrame()
    }

    fun zoomBy(notches: Float) {
        val c = camera ?: return
        camera = c.zoom(notches)
        requestFrame()
    }

    /** Two fingers: [scale] from the pinch, (dx, dy) the move of their midpoint. */
    fun pinchBy(scale: Float, dx: Float, dy: Float) {
        val c = camera ?: return
        dragging = true
        camera = c.pinch(scale).pan(dx, dy, minOf(viewW, viewH).toFloat().coerceAtLeast(1f))
        requestFrame()
    }

    fun resetView() {
        val c = camera ?: return
        camera = c.reset()
        requestFrame()
    }

    fun changeBackground(bg: SplatBackground) {
        if (bg == background) return
        background = bg
        requestFrame()
    }

    fun requestFrame() { requests.trySend(Unit) }

    /** The render size for the view: half while dragging, the view's own otherwise (at most [MAX_SIDE]). */
    fun renderSize(w: Int, h: Int, interactive: Boolean): Pair<Int, Int> {
        if (w <= 0 || h <= 0) return 0 to 0
        var k = minOf(1f, MAX_SIDE.toFloat() / maxOf(w, h))
        if (interactive) k *= 0.5f
        return maxOf(16, (w * k).roundToInt()) to maxOf(16, (h * k).roundToInt())
    }

    private suspend fun drawNow() {
        val s = scene ?: return
        val c = camera ?: return
        val (w, h) = renderSize(viewW, viewH, dragging)
        if (w == 0) return
        val bg = background
        try {
            val px = withContext(worker) { s.render(c.matrix(w, h), w, h, bg) }
            frame = Frame(px, w, h, s.lastMs)
            frames++
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            viewerError = e.message ?: e.toString()
        }
    }

    /** Copies the PLY to [dest]. */
    /** A name for the saved PLY: the job's (its folder), so saves of different jobs don't collide. */
    fun saveName(): String = viewerPly?.substringBeforeLast('/')?.substringAfterLast('/')
        ?.takeIf { it.isNotEmpty() }?.let { "sam3d-$it.ply" } ?: "object.ply"

    /**
     * The PLY to [dest]; beside it, when the job left them, the photo and mask it ran on
     * ([dest]-input.png, RGBA: the mask is the alpha) and its result.json ([dest].json), so the
     * same input can be run elsewhere (sam3d-objects-run --image). [publish]: a copy where
     * other apps see it, as in Vision's export.
     */
    fun savePly(dest: String, publish: (String) -> String? = { null }): Job? {
        val src = viewerPly ?: return null
        return scope.launch {
            try {
                saved = withContext(jobs) {
                    val dir = src.substringBeforeLast('/')
                    val base = dest.substringBeforeLast('.')
                    io.copyFile(src, dest)
                    val files = mutableListOf(dest)
                    // Opened from a saved PLY there may be neither: then just the PLY.
                    for ((from, to) in listOf("input.png" to "$base-input.png", "result.json" to "$base.json"))
                        runCatching { io.copyFile(io.join(dir, from), to); files += to }
                    files.map { publish(it) ?: it }.joinToString(", ")
                }
            } catch (e: Throwable) {
                viewerError = e.message ?: e.toString()
            }
        }
    }

    /** A turn around the object ([frameCount] frames, [size] px) as a looping GIF at [dest]. */
    /** True while a turning GIF is being made (its buttons wait). */
    var gifBusy by mutableStateOf(false)
        private set

    /**
     * The turning GIF to [dest]. [onSaved] instead of the "saved" note: a share writes to the app's
     * cache, a path that means nothing to the user.
     */
    /** The "saved" note, for a save that finished elsewhere (a GIF copied to the gallery). */
    fun noteSaved(where: String) { saved = where }

    fun saveTurnGif(dest: String, frameCount: Int = 36, size: Int = 360, onSaved: ((String) -> Unit)? = null): Job? {
        val s = scene ?: return null
        if (gifBusy) return null
        val c0 = camera ?: return null
        val bg = background
        gifBusy = true
        return scope.launch {
            try {
                val frames = withContext(worker) {
                    (0 until frameCount).map { k -> s.render(c0.copy(yawDeg = c0.yawDeg + 360f * k / frameCount).matrix(size, size), size, size, bg) }
                }
                val ok = withContext(jobs) { io.writeGif(dest, frames, size, size, 1000 / 15) }
                if (!ok) viewerError = "GIF: no encoder on this platform"
                else if (onSaved != null) onSaved(dest) else saved = dest
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                viewerError = e.message ?: e.toString()
            } finally {
                gifBusy = false
            }
        }
    }

    companion object {
        const val MAX_SIDE = 1024
    }
}

/** How SAM 3.1 picks the object in the 3D tab: a text prompt, + / − points, or a box (points refine it). */
enum class Pick3d { Text, Click, Box }
