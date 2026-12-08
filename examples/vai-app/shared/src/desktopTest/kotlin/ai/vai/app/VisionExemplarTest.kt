/*=============================================================================
  Written by   (contributor)
  Test         Text mode's example boxes (no GPU: a recording stand-in for
               the backend): a drag adds a box of the chosen polarity
               (normalized, clamped, tiny drags dropped), a tap selects the
               last-drawn box under it, ✕ / ↶ / Back take one away with a
               one-level restore, clear, a new photo clears them; Segment hands segment(prompt, exemplars) the boxes in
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
    override fun setImage(image: RgbImage) = stub.setImage(image)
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
                // ↶ / Back: the last box, one per press; each removal is counted (the snackbar).
                assertTrue(vm.backUndoes)
                assertTrue(vm.back())
                assertEquals(listOf(a, b), vm.exemplars.map { it.box })
                assertEquals(1, vm.exemplarRemovals)
                // Restore puts it back; only one level.
                assertTrue(vm.restoreExemplar())
                assertEquals(listOf(a, b, c), vm.exemplars.map { it.box })
                assertFalse(vm.exemplars.last().positive)
                assertFalse(vm.restoreExemplar())
                // Its ✕: a box from the middle, restored at its place.
                vm.deleteExemplar(0)
                assertEquals(listOf(b, c), vm.exemplars.map { it.box })
                vm.restoreExemplar()
                assertEquals(listOf(a, b, c), vm.exemplars.map { it.box })
                assertTrue(vm.undoExemplar()); assertTrue(vm.undoExemplar()); assertTrue(vm.back())
                assertTrue(vm.exemplars.isEmpty())
                assertFalse(vm.back(), "no box left: Back falls through to the tabs")
                assertFalse(vm.undoExemplar())
                // Clear all is not offered back.
                vm.addExemplar(a); vm.clearExemplars()
                assertFalse(vm.restoreExemplar())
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
