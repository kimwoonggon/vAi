/*=============================================================================
  Written by   (contributor)
  Test         Text mode's example boxes (no GPU: a recording stand-in for
               the backend): a drag adds a box of the chosen polarity
               (normalized, clamped, tiny drags dropped), a tap selects the
               last-drawn box under it, ✕ / ↶ / Back take one away (the
               photo's history), clear, a new photo clears them; Segment hands segment(prompt, exemplars) the boxes in
               image pixels with their labels, with the text, alone (blank
               prompt) or not at all; without exemplar support nothing goes.
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.Box
import ai.vai.app.vision.Exemplar
import ai.vai.app.vision.RgbImage
import ai.vai.app.vision.SegResult
import ai.vai.app.vision.SegmentationBackend
import ai.vai.app.vision.StubSegmentationBackend
import ai.vai.app.vision.VisionViewModel
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import java.util.concurrent.Executors
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** The stub's synthetic masks, with exemplar support switched on and every call recorded. */
class RecordingExemplarBackend(override val supportsExemplars: Boolean = true) : SegmentationBackend {
    val stub = StubSegmentationBackend(maskSize = 64)
    val calls = java.util.Collections.synchronizedList(ArrayList<Pair<String, List<Exemplar>?>>())
    override val name = "recording-exemplars"
    override val isReal = false
    override val unavailableReason: String? = null
    override val supportsClicks get() = true
    @Volatile var encodes = 0
    override fun setImage(image: RgbImage) { encodes++; stub.setImage(image) }
    override fun segment(prompt: String): SegResult { calls += prompt to null; return stub.segment(prompt) }
    override fun segment(prompt: String, exemplars: List<Exemplar>): SegResult {
        calls += prompt to exemplars
        return stub.segment(prompt.ifBlank { "visual" })
    }
    override fun click(points: List<ai.vai.app.vision.ClickPoint>, box: Box?, multimask: Boolean, maskInput: FloatArray?) =
        stub.click(points, box, multimask, maskInput)
}

class VisionExemplarTest {
    private suspend fun until(cond: () -> Boolean) = withTimeout(10_000) { while (!cond()) delay(5) }

    private fun <T> withVm(backend: SegmentationBackend, block: suspend (VisionViewModel, suspend (() -> Unit) -> Unit) -> T) = runBlocking {
        val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val uiThread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val ui = CoroutineScope(SupervisorJob() + uiThread)
        val io = MemoryVisionIo(mapOf("/a.png" to MemoryVisionIo.gradient(320, 240), "/b.png" to MemoryVisionIo.gradient(200, 100)))
        val vm = VisionViewModel(backend, io, ui, worker, previewMax = 160)
        try {
            block(vm) { f -> withContext(uiThread) { f() } }
        } finally {
            worker.close(); uiThread.close()
        }
    }

    @Test
    fun boxToolDrawsSelectsDeletesAndClears() {
        withVm(RecordingExemplarBackend()) { vm, onUi ->
            vm.openImage("/a.png").join()
            assertTrue(vm.supportsExemplars)
            assertTrue(vm.exemplarPositive, "+ box is the default")
            onUi {
                // Dragged up-left and past the edge: normalized and clamped to the image.
                assertTrue(vm.addExemplar(Box(200f, 150f, 40f, -20f)))
                assertEquals(Exemplar(Box(40f, 0f, 200f, 150f), true), vm.exemplars.single())
                assertFalse(vm.addExemplar(Box(10f, 10f, 11f, 30f)), "a tiny drag is no box")
                vm.exemplarPositive = false
                assertTrue(vm.addExemplar(Box(100f, 100f, 300f, 230f)))
            }
            assertEquals(listOf(true, false), vm.exemplars.map { it.positive })
            onUi {
                // A tap where both overlap: the last drawn; outside every box: none.
                assertEquals(1, vm.selectExemplarAt(150f, 120f))
                assertEquals(0, vm.selectExemplarAt(50f, 20f))
                assertNull(vm.selectExemplarAt(10f, 220f))
                vm.selectExemplarAt(250f, 200f)
                vm.deleteExemplar(vm.selectedExemplar!!)
            }
            assertEquals(listOf(true), vm.exemplars.map { it.positive })
            assertNull(vm.selectedExemplar)
            onUi { vm.clearExemplars() }
            assertTrue(vm.exemplars.isEmpty())
            // A new photo starts without boxes.
            onUi { vm.addExemplar(Box(10f, 10f, 60f, 60f)) }
            vm.openImage("/b.png").join()
            assertTrue(vm.exemplars.isEmpty())
        }
    }

    @Test
    fun undoBackAndRestore() {
        withVm(RecordingExemplarBackend()) { vm, onUi ->
            vm.openImage("/a.png").join()
            val a = Box(10f, 10f, 60f, 60f); val b = Box(100f, 100f, 200f, 200f); val c = Box(220f, 20f, 300f, 90f)
            onUi {
                assertFalse(vm.backUndoes, "nothing drawn: Back leaves the tab")
                vm.addExemplar(a); vm.addExemplar(b); vm.exemplarPositive = false; vm.addExemplar(c)
                // ↶ / Back: one step per press; the snackbar is told (its action: the step again).
                assertTrue(vm.backUndoes)
                assertTrue(vm.back())
                assertEquals(listOf(a, b), vm.exemplars.map { it.box })
                assertEquals("boxUndone", vm.notice!!.kind)
                assertTrue(vm.noticeAction(vm.notice!!))
                assertEquals(listOf(a, b, c), vm.exemplars.map { it.box })
                assertFalse(vm.exemplars.last().positive)
                // Its ✕: a box from the middle; Undo puts it back at its place.
                vm.deleteExemplar(0)
                assertEquals(listOf(b, c), vm.exemplars.map { it.box })
                assertEquals("boxDeleted", vm.notice!!.kind)
                vm.noticeAction(vm.notice!!)
                assertEquals(listOf(a, b, c), vm.exemplars.map { it.box })
                // Clear all is one step, offered back.
                vm.clearExemplars()
                assertTrue(vm.exemplars.isEmpty())
                vm.noticeAction(vm.notice!!)
                assertEquals(listOf(a, b, c), vm.exemplars.map { it.box })
                // Back walks every step: three boxes drawn, then nothing.
                assertTrue(vm.undoExemplar()); assertTrue(vm.undoExemplar()); assertTrue(vm.back())
                assertTrue(vm.exemplars.isEmpty())
                assertFalse(vm.back(), "nothing left: Back falls through to the tabs")
                // ↷ walks forward again; a new step drops what ↷ had.
                assertTrue(vm.redo()); assertTrue(vm.redo())
                assertEquals(listOf(a, b), vm.exemplars.map { it.box })
                vm.addExemplar(c)
                assertFalse(vm.redo())
            }
        }
    }

    @Test
    fun historyKeepsThirtyStepsAcrossModes() {
        withVm(RecordingExemplarBackend()) { vm, onUi ->
            vm.openImage("/a.png").join()
            onUi { repeat(40) { vm.addExemplar(Box(it.toFloat(), 0f, it + 50f, 50f)) } }
            assertEquals(VisionViewModel.HISTORY, vm.undoDepth)
            assertTrue(VisionViewModel.HISTORY >= 20)
            onUi {
                repeat(VisionViewModel.HISTORY) { assertTrue(vm.undo()) }
                assertFalse(vm.undo())
                assertEquals(10, vm.exemplars.size, "the oldest steps fell off")
                // A step in Click mode after one in Text mode: undo switches back to the mode of the step.
                vm.changeInputMode(ai.vai.app.vision.InputMode.Click)
                vm.addPoint(50f, 50f, true)
            }
            until { !vm.clicking && vm.result != null }
            onUi {
                vm.changeInputMode(ai.vai.app.vision.InputMode.Text)
                vm.addExemplar(Box(5f, 5f, 90f, 90f))
                assertTrue(vm.undo()); assertEquals(10, vm.exemplars.size)
                assertTrue(vm.undo())
                assertEquals(ai.vai.app.vision.InputMode.Click, vm.inputMode)
                assertTrue(vm.points.isEmpty())
            }
        }
    }

    @Test
    fun clickHistoryCoversKeepCandidateAndClear() {
        val backend = RecordingExemplarBackend()
        withVm(backend) { vm, onUi ->
            vm.openImage("/a.png").join()
            onUi { vm.changeInputMode(ai.vai.app.vision.InputMode.Click); vm.addPoint(50f, 50f, true) }
            until { !vm.clicking && vm.clickResult != null }
            val first = vm.clickResult!!
            onUi {
                val k = (vm.candidate + 1) % first.iou.size
                vm.pickCandidate(k)
                assertEquals(k, vm.candidate)
                vm.keepObject()
                assertEquals(1, vm.kept.size)
                assertTrue(vm.points.isEmpty())
            }
            onUi { vm.addPoint(200f, 150f, true) }
            until { !vm.clicking && vm.clickResult != null }
            val runs = vm.clickRuns
            onUi {
                // ✕: points and kept objects go, as one step; its Undo brings them back without a model call.
                vm.clearClicks()
                assertTrue(vm.points.isEmpty() && vm.kept.isEmpty() && vm.result == null)
                assertEquals("cleared", vm.notice!!.kind)
                vm.noticeAction(vm.notice!!)
                assertEquals(1, vm.points.size); assertEquals(1, vm.kept.size)
                assertTrue(vm.result!!.instances.size == 2)
                // Back: the second point, the keep (the first object is current again, its candidate too), the candidate, the point.
                assertTrue(vm.back()); assertTrue(vm.points.isEmpty()); assertEquals(1, vm.kept.size)
                assertTrue(vm.back()); assertTrue(vm.kept.isEmpty()); assertEquals(1, vm.points.size)
                assertTrue(vm.clickResult === first)
                assertTrue(vm.back()); assertEquals(first.best, vm.candidate)
                assertTrue(vm.back()); assertTrue(vm.points.isEmpty() && vm.result == null)
                assertFalse(vm.back())
            }
            until { !vm.clicking }
            assertEquals(runs, vm.clickRuns, "every step restored its own mask")
        }
    }

    @Test
    fun closeAndReplaceAreUndoneWithEverything() {
        val backend = RecordingExemplarBackend()
        withVm(backend) { vm, onUi ->
            vm.openImage("/a.png").join()
            onUi { vm.prompt = "dog"; vm.addExemplar(Box(10f, 10f, 90f, 90f)); vm.run() }
            until { vm.result != null && !vm.busy }
            val textResult = vm.result!!
            onUi { vm.changeInputMode(ai.vai.app.vision.InputMode.Click); vm.addPoint(50f, 50f, true) }
            until { !vm.clicking && vm.clickResult != null }
            val clickResult = vm.result!!; val encodes = backend.encodes
            onUi { vm.closeImage() }
            assertNull(vm.image)
            assertEquals("photoClosed", vm.notice!!.kind)
            onUi { vm.noticeAction(vm.notice!!) }
            until { vm.image != null && !vm.busy }
            assertEquals("/a.png", vm.imagePath)
            assertEquals(ai.vai.app.vision.InputMode.Click, vm.inputMode)
            assertEquals(clickResult.instances.map { it.score }, vm.result!!.instances.map { it.score })
            assertEquals(1, vm.points.size); assertEquals(1, vm.exemplars.size); assertEquals("dog", vm.prompt)
            onUi { vm.changeInputMode(ai.vai.app.vision.InputMode.Text) }
            assertTrue(vm.result === textResult)
            onUi { vm.changeInputMode(ai.vai.app.vision.InputMode.Click) }
            assertEquals(encodes, backend.encodes, "the engine still had it: no encode")
            assertEquals(2, vm.undoDepth, "its history came back too (the box, the point)")
            // Replaced by another photo: Undo brings it back, encoded again (the engine has the other one).
            vm.openImage("/b.png").join()
            assertEquals("photoReplaced", vm.notice!!.kind)
            assertTrue(vm.points.isEmpty() && vm.result == null && vm.undoDepth == 0)
            val afterB = backend.encodes
            onUi { vm.noticeAction(vm.notice!!) }
            until { vm.imagePath == "/a.png" && !vm.busy }
            assertEquals(clickResult.instances.map { it.score }, vm.result!!.instances.map { it.score })
            assertEquals(afterB + 1, backend.encodes)
            // A click right after uses the restored photo.
            onUi { vm.addPoint(100f, 100f, true) }
            until { !vm.clicking && vm.points.size == 2 && vm.clickResult != null }
        }
    }

    @Test
    fun recentKeepsTheLastFivePhotos() {
        val backend = RecordingExemplarBackend()
        val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val uiThread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val ui = CoroutineScope(SupervisorJob() + uiThread)
        val paths = (1..7).map { "/p$it.png" }
        val io = MemoryVisionIo(paths.associateWith { MemoryVisionIo.gradient(100 + it.length, 80) })
        val vm = VisionViewModel(backend, io, ui, worker, previewMax = 64)
        runBlocking {
            try {
                for (p in paths) {
                    vm.openImage(p).join()
                    withContext(uiThread) { vm.addExemplar(Box(1f, 1f, 30f, 30f)) }
                }
                assertEquals(listOf("/p6.png", "/p5.png", "/p4.png", "/p3.png", "/p2.png"), vm.recent.map { it.path })
                assertTrue(vm.recent[0].image != null && vm.recent.drop(1).all { it.image == null }, "only the last keeps its pixels")
                withContext(uiThread) { vm.openRecent(2) }!!.join()
                assertEquals("/p4.png", vm.imagePath)
                assertEquals(1, vm.exemplars.size)
                assertEquals("/p7.png", vm.recent[0].path, "the photo left is first now")
                assertFalse(vm.recent.any { it.path == "/p4.png" })
            } finally {
                worker.close(); uiThread.close()
            }
        }
    }

    @Test
    fun backInClickModeUndoesTheLastInput() {
        withVm(RecordingExemplarBackend()) { vm, onUi ->
            vm.openImage("/a.png").join()
            onUi {
                vm.changeInputMode(ai.vai.app.vision.InputMode.Click)
                assertFalse(vm.backUndoes)
                vm.addPoint(50f, 50f, true); vm.addPoint(80f, 90f, false)
            }
            until { !vm.clicking }
            onUi { assertTrue(vm.back()) }
            assertEquals(1, vm.points.size)
            until { !vm.clicking }
            onUi { assertTrue(vm.back()) }
            onUi { assertFalse(vm.back()) }
            assertTrue(vm.points.isEmpty())
        }
    }

    @Test
    fun segmentGetsTheBoxesWithTheirLabels() {
        val backend = RecordingExemplarBackend()
        withVm(backend) { vm, onUi ->
            vm.openImage("/a.png").join()
            // Nothing to run: no text, no box.
            onUi { assertNull(vm.run()) }
            // Boxes alone: a blank prompt, the boxes in image pixels, labels from the polarity.
            onUi {
                vm.addExemplar(Box(20f, 30f, 120f, 200f))
                vm.exemplarPositive = false
                vm.addExemplar(Box(250f, 10f, 300f, 60f))
                vm.run()
            }
            until { vm.result != null && !vm.busy }
            val (p1, ex1) = backend.calls.last()
            assertEquals("", p1)
            assertEquals(listOf(Exemplar(Box(20f, 30f, 120f, 200f), true), Exemplar(Box(250f, 10f, 300f, 60f), false)), ex1)
            assertTrue(vm.result!!.instances.all { it.label == VisionViewModel.EXEMPLAR_LABEL }, "no concept name for boxes alone")
            // Text and boxes together.
            onUi { vm.prompt = " dog "; vm.run() }
            until { backend.calls.size == 2 && !vm.busy }
            assertEquals("dog" to ex1, backend.calls.last())
            assertTrue(vm.result!!.instances.none { it.label == VisionViewModel.EXEMPLAR_LABEL })
            // Text alone: the plain path.
            onUi { vm.clearExemplars(); vm.run() }
            until { backend.calls.size == 3 && !vm.busy }
            assertEquals("dog" to null, backend.calls.last())
        }
    }

    @Test
    fun withoutExemplarSupportBoxesAreNotSent() {
        val backend = RecordingExemplarBackend(supportsExemplars = false)
        withVm(backend) { vm, onUi ->
            vm.openImage("/a.png").join()
            onUi {
                vm.addExemplar(Box(20f, 30f, 120f, 200f))
                assertNull(vm.run(), "boxes alone need exemplar support")
                vm.prompt = "dog"
                vm.run()
            }
            until { backend.calls.size == 1 && !vm.busy }
            assertEquals("dog" to null, backend.calls.single())
        }
    }
}
