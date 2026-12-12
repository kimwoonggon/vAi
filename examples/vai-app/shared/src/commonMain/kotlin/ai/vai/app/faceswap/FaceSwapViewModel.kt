/*=============================================================================
  Written by   (contributor)
  Face swap    The Face swap tab's state:
                 references  up to MAX_REFERENCES photos (album, camera or a
                             drop), each kept with its identity (the largest
                             face's netArc embedding) in <refsDir>/<id>/:
                             photo.png (longest side REF_SIDE) and ref.json.
                             One is selected: the identity every swap uses.
                 photo       the picture whose faces are swapped: every face
                             SCRFD finds (four turns), each on unless too small;
                             a tap on a box turns it on or off
                 swap        the selected reference's identity into every face
                             that is on, pasted back into the photo; the result
                             replaces the photo on the stage, holding it shows
                             the original
               A removed reference goes to <refsDir>/.trash first, so the
               notice's Undo can bring it back; the trash is emptied at the
               next start. Nothing runs before the person has accepted the
               consent notice (kept in prefs) and the models are loaded.
=============================================================================*/

package ai.vai.app.faceswap

import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.Prefs
import ai.vai.app.vision.Box
import ai.vai.app.vision.RgbImage
import ai.vai.app.vision.VisionViewModel
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.long
import kotlinx.serialization.json.put
import kotlin.time.DurationUnit
import kotlin.time.TimeSource

/** A reference photo with its identity. [photo]: the stored copy (longest side REF_SIDE);
 *  [original]: the photo kept as a target would open it (longest side PHOTO_SIDE), for swapping roles. */
class Reference(
    val id: String,
    val name: String,
    val photo: String,
    val identity: FaceIdentity,
    val width: Int,
    val height: Int,
    val addedAt: Long,
    val original: String = photo,
)

/** A moment of "… · Undo" (or just "…") the screen shows. */
data class FaceSwapNotice(val kind: String, val arg: String = "", val undo: (() -> Unit)? = null, val seq: Long = 0)

class FaceSwapViewModel(
    private val backend: FaceSwapBackend,
    private val io: FaceSwapIo,
    private val scope: CoroutineScope,
    private val worker: CoroutineDispatcher,
    private val fileWorker: CoroutineDispatcher,
    private val refsDir: String,
    private val prefs: Prefs,
    private val clock: () -> Long = { kotlin.time.Clock.System.now().toEpochMilliseconds() },
    private val newId: () -> String = { kotlin.random.Random.nextLong().toULong().toString(16) },
) {
    // ---- consent -----------------------------------------------------------------------
    var consented by mutableStateOf(prefs.get(KEY_CONSENT) == "1")
        private set

    fun acceptConsent() {
        consented = true
        prefs.put(KEY_CONSENT, "1")
    }

    var autoRun by mutableStateOf(prefs.get(KEY_AUTO) != "0")
        private set

    fun changeAutoRun(on: Boolean) {
        autoRun = on
        prefs.put(KEY_AUTO, if (on) "1" else "0")
    }

    // ---- the model ---------------------------------------------------------------------
    val modelName get() = backend.name
    val unavailableReason: String? get() = backend.unavailableReason
    var modelLoaded by mutableStateOf(backend.loaded)
        private set
    var modelLoading by mutableStateOf(false)
        private set
    var loadMs by mutableStateOf<Double?>(null)
        private set

    /** Asked before a load (the app's memory registry); false: the person cancelled it. */
    var beforeLoad: (suspend (ai.vai.app.model.ModelSpec, Boolean) -> Boolean)? = null

    // ---- references --------------------------------------------------------------------
    val references = mutableStateListOf<Reference>()
    var selectedId by mutableStateOf<String?>(null)
        private set
    val selected: Reference? get() = references.firstOrNull { it.id == selectedId }
    /** Reference photos still being read (a spinner tile each). */
    var adding by mutableStateOf(0)
        private set

    // ---- the photo and the result ------------------------------------------------------
    var photoPath by mutableStateOf<String?>(null)
        private set
    var photo by mutableStateOf<RgbImage?>(null)
        private set
    var faces by mutableStateOf<List<Face>>(emptyList())
        private set
    /** Indices into [faces] that are swapped. */
    var enabled by mutableStateOf<Set<Int>>(emptySet())
        private set
    var detecting by mutableStateOf(false)
        private set
    var result by mutableStateOf<RgbImage?>(null)
        private set
    /** Which reference made [result] (its name on the stage). */
    var resultRef by mutableStateOf<String?>(null)
        private set
    var stats by mutableStateOf<SwapStats?>(null)
        private set
    var detectMs by mutableStateOf<Double?>(null)
        private set
    /** The last reference's detection + netArc, ms (the backend's own clock). */
    var identityMs by mutableStateOf<Double?>(null)
        private set
    /** Holding the stage shows the photo before the swap. */
    var showOriginal by mutableStateOf(false)

    // ---- undo / redo of what the stage shows (a swap, Clear) ---------------------------
    /** What the stage showed: a result (with its numbers and reference) or the photo (null). */
    /** [key]: the reference and the faces the result was made from (null: no result). */
    private data class Shown(val result: RgbImage?, val stats: SwapStats?, val ref: String?, val key: Any? = null)
    private var resultKey: Any? = null
    private val undoStack = ArrayDeque<Shown>()
    private val redoStack = ArrayDeque<Shown>()
    /** Bumped on every history change (the buttons read the stacks through it). */
    private var historySeq by mutableStateOf(0)
    val canUndo: Boolean get() { historySeq; return undoStack.isNotEmpty() && !busy }
    val canRedo: Boolean get() { historySeq; return redoStack.isNotEmpty() && !busy }

    private fun shown() = Shown(result, stats, resultRef, resultKey)
    private fun show(v: Shown) { result = v.result; stats = v.stats; resultRef = v.ref; resultKey = v.key; showOriginal = false; savedNote = null }

    /** A new result or Clear: the old view goes on the undo stack (at most HISTORY), redo is dropped. */
    private fun changeShown(next: Shown) {
        undoStack.addLast(shown())
        while (undoStack.size > HISTORY) undoStack.removeFirst()
        redoStack.clear()
        show(next)
        historySeq++
    }

    private fun resetHistory() { undoStack.clear(); redoStack.clear(); historySeq++ }

    /** Back one step: the previous result, or the photo before the first swap. */
    fun undo() {
        if (!canUndo) return
        redoStack.addLast(shown())
        show(undoStack.removeLast())
        historySeq++
    }

    fun redo() {
        if (!canRedo) return
        undoStack.addLast(shown())
        show(redoStack.removeLast())
        historySeq++
    }

    // ---- running -----------------------------------------------------------------------
    var busy by mutableStateOf(false)
        private set
    /** "load", "identity", "detect", "swap" while the engine works; null when idle. */
    var stage by mutableStateOf<String?>(null)
        private set
    var error by mutableStateOf<String?>(null)
    /** Where the last result was saved (a line under the buttons until the next swap or photo). */
    var savedNote by mutableStateOf<String?>(null)
    var notice by mutableStateOf<FaceSwapNotice?>(null)
        private set
    private var noticeSeq = 0L
    private var job: Job? = null

    private fun say(kind: String, arg: String = "", undo: (() -> Unit)? = null) {
        notice = FaceSwapNotice(kind, arg, undo, ++noticeSeq)
    }

    init {
        scope.launch { loadReferences() }
    }

    private suspend fun loadReferences() {
        val found = withContext(fileWorker) {
            io.ensureDir(refsDir)
            io.deleteTree(io.join(refsDir, TRASH))
            io.listDirs(refsDir).mapNotNull { dir -> runCatching { readReference(dir) }.getOrNull() }
        }
        references.clear()
        references.addAll(found.sortedBy { it.addedAt })
        selectedId = prefs.get(KEY_SELECTED)?.takeIf { id -> references.any { it.id == id } } ?: references.firstOrNull()?.id
    }

    private fun readReference(dir: String): Reference {
        val o = Json.parseToJsonElement(io.readText(io.join(dir, "ref.json")) ?: error("no ref.json")).jsonObject
        fun floats(key: String) = o[key]!!.jsonArray.map { it.jsonPrimitive.float }.toFloatArray()
        val box = floats("box")
        val face = Face(o["score"]!!.jsonPrimitive.float, Box(box[0], box[1], box[2], box[3]), floats("kps"), o["turn"]!!.jsonPrimitive.int)
        return Reference(
            id = io.fileName(dir), name = o["name"]!!.jsonPrimitive.content, photo = io.join(dir, "photo.png"),
            identity = FaceIdentity(floats("latent"), face), width = o["width"]!!.jsonPrimitive.int,
            height = o["height"]!!.jsonPrimitive.int, addedAt = o["addedAt"]!!.jsonPrimitive.long,
            // References from before originals were kept fall back to their stored copy.
            original = io.join(dir, if (o["original"]?.jsonPrimitive?.booleanOrNull == true) "original.png" else "photo.png"),
        )
    }

    private fun writeReference(dir: String, r: Reference, image: RgbImage, original: RgbImage) {
        io.ensureDir(dir)
        io.writePng(io.join(dir, "photo.png"), image)
        io.writePng(io.join(dir, "original.png"), original)
        fun arr(v: FloatArray) = JsonArray(v.map { JsonPrimitive(it) })
        val f = r.identity.face
        val json = buildJsonObject {
            put("name", r.name)
            put("width", r.width); put("height", r.height); put("addedAt", r.addedAt)
            put("score", f.score); put("turn", f.turn)
            put("box", arr(floatArrayOf(f.box.x0, f.box.y0, f.box.x1, f.box.y1)))
            put("kps", arr(f.kps))
            put("latent", arr(r.identity.latent))
            put("model", ModelCatalog.faceswap.id)
            put("original", true)
        }
        io.writeText(io.join(dir, "ref.json"), json.toString())
    }

    private fun msSince(t: TimeSource.Monotonic.ValueTimeMark) = t.elapsedNow().toDouble(DurationUnit.MILLISECONDS)

    /** Loads the models (FP32, [FP16]) unless they are; false when that could not happen. */
    private suspend fun ensureLoaded(): Boolean {
        if (backend.loaded) return true
        backend.unavailableReason?.let { error = it; return false }
        if (beforeLoad?.invoke(ModelCatalog.faceswap, FP16) == false) return false
        modelLoading = true
        stage = "load"
        try {
            val t0 = TimeSource.Monotonic.markNow()
            withContext(worker) { backend.load(FP16) {} }
            loadMs = backend.lastLoadMs.takeIf { it > 0 } ?: msSince(t0)
        } finally {
            modelLoading = false
            modelLoaded = backend.loaded
        }
        return backend.loaded
    }

    private fun launchWork(block: suspend () -> Unit): Job? {
        if (busy) return null
        busy = true
        error = null
        return scope.launch {
            job = coroutineContext[Job]
            try {
                block()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                error = e.message ?: e.toString()
            } finally {
                busy = false
                stage = null
                job = null
            }
        }.also { job = it }
    }

    fun loadModel(): Job? {
        if (modelLoaded || unavailableReason != null) return null
        return launchWork { ensureLoaded() }
    }

    fun unloadModel(): Job? {
        if (busy || !modelLoaded) return null
        return scope.launch { releaseModel() }
    }

    /** Frees the models (also before their files are deleted). False while running. */
    suspend fun releaseModel(): Boolean {
        if (busy) return false
        withContext(worker) { backend.close() }
        modelLoaded = backend.loaded
        return true
    }

    fun cancel() {
        job?.cancel()
    }

    // ---- references --------------------------------------------------------------------

    /** Reads each photo's largest face and keeps it as a reference; photos without a face are skipped (said so). */
    fun addReferences(paths: List<String>): Job? {
        if (paths.isEmpty() || !consented) return null
        val room = MAX_REFERENCES - references.size
        if (room <= 0) { say("refsFull", MAX_REFERENCES.toString()); return null }
        val take = paths.take(room)
        return launchWork {
            if (!ensureLoaded()) return@launchWork
            adding = take.size
            var skipped = 0
            var last: String? = null
            try {
                for (p in take) {
                    stage = "identity"
                    val original = withContext(fileWorker) { VisionViewModel.downscale(io.loadImage(p), PHOTO_SIDE) }
                    val stored = referenceFrom(io.fileName(p).substringBeforeLast('.'), original)
                    adding--
                    if (stored == null) { skipped++; continue }
                    last = stored.id
                }
            } finally {
                adding = 0
            }
            last?.let { select(it) }
            when {
                skipped > 0 -> say("refsSkipped", skipped.toString())
                paths.size > take.size -> say("refsFull", MAX_REFERENCES.toString())
            }
        }
    }

    /** The largest face of [original] as a new reference (stored with the original); null without a face. */
    private suspend fun referenceFrom(name: String, original: RgbImage): Reference? {
        val image = VisionViewModel.downscale(original, REF_SIDE)
        val id = withContext(worker) { backend.identity(image) }
        identityMs = backend.lastIdentityMs.takeIf { it > 0 }
        if (id == null) return null
        val ref = Reference(newId(), name, "", id, image.width, image.height, clock())
        val dir = io.join(refsDir, ref.id)
        withContext(fileWorker) { writeReference(dir, ref, image, original) }
        val stored = Reference(ref.id, ref.name, io.join(dir, "photo.png"), id, image.width, image.height, ref.addedAt,
            io.join(dir, "original.png"))
        references.add(stored)
        return stored
    }

    /**
     * Swaps the roles of the photo and the chosen reference: the photo's largest face becomes the
     * identity (a new reference, or the one the photo came from) and the reference's original becomes
     * the photo, swapped at once. Neither original changes, so a second press swaps back.
     */
    fun swapRoles(): Job? {
        val ref = selected ?: return null
        val img = photo ?: return null
        val path = photoPath ?: return null
        if (!consented) return null
        return launchWork {
            if (!ensureLoaded()) return@launchWork
            var back = references.firstOrNull { it.original == path }
            if (back == null) {
                if (references.size >= MAX_REFERENCES) { say("refsFull", MAX_REFERENCES.toString()); return@launchWork }
                stage = "identity"
                back = referenceFrom(io.fileName(path).substringBeforeLast('.'), img)
                if (back == null) { say("swapNoFace"); return@launchWork }
            }
            selectedId = back.id
            prefs.put(KEY_SELECTED, back.id)
            openPhotoNow(ref.original)
            if (enabled.isNotEmpty()) runSwap()
        }
    }

    /** Selects the identity to swap in; with auto-run on and a photo open, swaps right away. */
    fun select(id: String) {
        if (references.none { it.id == id }) return
        selectedId = id
        prefs.put(KEY_SELECTED, id)
        if (autoRun && photo != null && enabled.isNotEmpty() && modelLoaded && !busy) swap()
    }

    /** Takes the reference out (to the trash: the notice's Undo puts it back). */
    fun removeReference(id: String) {
        val idx = references.indexOfFirst { it.id == id }
        if (idx < 0 || busy) return
        val r = references.removeAt(idx)
        if (selectedId == id) selectedId = references.firstOrNull()?.id
        val from = io.join(refsDir, id)
        val trash = io.join(io.join(refsDir, TRASH), id)
        scope.launch(fileWorker) { io.ensureDir(io.join(refsDir, TRASH)); io.move(from, trash) }
        say("refRemoved", r.name) {
            scope.launch {
                withContext(fileWorker) { io.move(trash, from) }
                references.add(idx.coerceAtMost(references.size), r)
                if (selectedId == null) selectedId = r.id
            }
        }
    }

    // ---- the photo ---------------------------------------------------------------------

    /** Opens the photo whose faces are swapped and finds them. */
    fun openPhoto(path: String): Job? {
        if (!consented) return null
        return launchWork {
            if (!openPhotoNow(path)) return@launchWork
            if (autoRun && selected != null && enabled.isNotEmpty()) runSwap()
        }
    }

    /** Opens [path] as the photo and finds its faces; false when the models could not load. */
    private suspend fun openPhotoNow(path: String): Boolean {
        run {
            val img = withContext(fileWorker) { VisionViewModel.downscale(io.loadImage(path), PHOTO_SIDE) }
            photoPath = path
            photo = img
            savedNote = null
            faces = emptyList()
            enabled = emptySet()
            result = null
            resultRef = null
            stats = null
            showOriginal = false
            resetHistory()
            if (!ensureLoaded()) return false
            detect(img)
        }
        return true
    }

    private suspend fun detect(img: RgbImage) {
        stage = "detect"
        detecting = true
        try {
            val found = withContext(worker) { backend.detect(img) }
            detectMs = backend.lastDetectMs
            faces = found
            enabled = found.indices.filter { found[it].swappable }.toSet()
            if (found.isEmpty()) say("noFaces")
        } finally {
            detecting = false
        }
    }

    /** Turns a face on or off for the next swap. */
    fun toggleFace(i: Int) {
        if (i !in faces.indices || busy) return
        if (!faces[i].swappable) { say("faceSmall"); return }
        enabled = if (i in enabled) enabled - i else enabled + i
    }

    fun setAllFaces(on: Boolean) {
        if (busy) return
        enabled = if (on) faces.indices.filter { faces[it].swappable }.toSet() else emptySet()
    }

    /** Why swapping cannot start now (a key for the line under the button), or null when it can. */
    val blocker: String?
        get() = when {
            !consented -> "consent"
            unavailableReason != null -> "notInstalled"
            references.isEmpty() -> "noReference"
            photo == null -> "noPhoto"
            detecting -> null
            faces.isEmpty() -> "noFaces"
            enabled.isEmpty() -> "noneOn"
            else -> null
        }

    val canSwap: Boolean get() = blocker == null && !busy && selected != null && !detecting

    fun swap(): Job? {
        if (!canSwap) return null
        return launchWork { runSwap() }
    }

    private suspend fun runSwap() {
        val ref = selected ?: return
        val img = photo ?: return
        if (!ensureLoaded()) return
        stage = "swap"
        val chosen = faces.indices.filter { it in enabled }.map { faces[it] }
        val out = withContext(worker) { backend.swap(img, ref.identity.latent, chosen) }
        val next = Shown(out, backend.lastSwap, ref.name, ref.id to enabled)
        // The same reference on the same faces again: the same picture, so no new Undo step.
        if (result != null && resultKey == next.key) show(next) else changeShown(next)
    }

    /** Back to the photo as it was: one step of the history (Undo, or the notice, brings it back). */
    fun clearResult() {
        if (result == null || busy) return
        changeShown(Shown(null, null, null))
        say("resultCleared") { undo() }
    }

    /** Closes the photo (the stage's X): faces, result and history go; the notice reopens it all. */
    fun closePhoto() {
        val img = photo ?: return
        if (busy) return
        val path = photoPath
        val f = faces
        val on = enabled
        val was = shown()
        val undos = undoStack.toList()
        val redos = redoStack.toList()
        photo = null
        photoPath = null
        faces = emptyList()
        enabled = emptySet()
        show(Shown(null, null, null))
        resetHistory()
        say("photoClosed") {
            if (photo != null || busy) return@say
            photo = img; photoPath = path; faces = f; enabled = on
            show(was)
            undoStack.addAll(undos); redoStack.addAll(redos); historySeq++
        }
    }

    /** Writes the result as a PNG to [dir]; its path. */
    suspend fun saveResult(dir: String): String? {
        val r = result ?: return null
        val stamp = clock()
        val path = io.join(dir, "vai-faceswap-$stamp.png")
        withContext(fileWorker) {
            io.ensureDir(dir)
            io.writePng(path, r)
        }
        return path
    }

    fun clearNotice() { notice = null }

    companion object {
        const val MAX_REFERENCES = 30
        /** Undo steps kept (a result is up to PHOTO_SIDE² x 4 bytes, 16 MB). */
        const val HISTORY = 5
        /** FP32 everywhere, the phone included: on Xclipse FP16 the swapped face drifts from FP32
         *  (the same photo, 2 000 pixels off by more than 8 levels), and the user wants FP32. */
        const val FP16 = false
        /** Stored reference photos and the swapped photo: longest side, px (12 MP stays fast on the host). */
        const val REF_SIDE = 1024
        const val PHOTO_SIDE = 2048
        const val TRASH = ".trash"
        const val KEY_CONSENT = "faceswap.consent"
        const val KEY_AUTO = "faceswap.autoRun"
        const val KEY_SELECTED = "faceswap.selected"
    }
}
