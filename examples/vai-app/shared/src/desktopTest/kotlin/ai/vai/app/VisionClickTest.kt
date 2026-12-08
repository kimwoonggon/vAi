/*=============================================================================
  Written by   (contributor)
  Test         Click mode of the Vision tab (no GPU: the stub's click head,
               recorded): one point gives 3 candidates (pick one: no model
               call), more input refines the shown mask, Undo re-runs on what
               is left without refining, rapid input coalesces (the latest
               wins, two calls for six points), Keep starts a new object,
               a box replaces the box, a new photo clears it all, and each
               input mode keeps its own result.
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.Box
import ai.vai.app.vision.ClickPoint
import ai.vai.app.vision.ClickTool
import ai.vai.app.vision.ClickResult
import ai.vai.app.vision.InputMode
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
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class VisionClickTest {
    private class Call(val points: List<ClickPoint>, val box: Box?, val multimask: Boolean, val refined: Boolean)

    private class RecordingBackend : SegmentationBackend {
        val stub = StubSegmentationBackend(maskSize = 64)
        val calls = java.util.Collections.synchronizedList(ArrayList<Call>())
        @Volatile var gate = CountDownLatch(0)
        val entered = java.util.concurrent.Semaphore(0)
        override val name = "recording"
        override val isReal = false
        override val unavailableReason: String? = null
        override val supportsClicks = true
        override fun setImage(image: RgbImage) = stub.setImage(image)
        override fun segment(prompt: String): SegResult = stub.segment(prompt)
        override fun click(points: List<ClickPoint>, box: Box?, multimask: Boolean, maskInput: FloatArray?): ClickResult {
            calls += Call(points, box, multimask, maskInput != null)
            entered.release()
            gate.await(10, TimeUnit.SECONDS)
            return stub.click(points, box, multimask, maskInput)
        }
    }

    private suspend fun until(what: String, cond: () -> Boolean) = withTimeout(10_000) {
        while (!cond()) delay(5)
    }

    @Test
    fun clicksCandidatesUndoKeepAndCoalescing() = runBlocking<Unit> {
        val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val uiThread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val ui = CoroutineScope(SupervisorJob() + uiThread)
        val backend = RecordingBackend()
        val io = MemoryVisionIo(mapOf("/a.png" to MemoryVisionIo.gradient(320, 240), "/b.png" to MemoryVisionIo.gradient(200, 100)))
        val vm = VisionViewModel(backend, io, ui, worker, previewMax = 160)
        suspend fun onUi(block: () -> Unit) = withContext(uiThread) { block() }
        suspend fun idle() = until("click idle") { !vm.clicking }
        try {
            vm.openImage("/a.png").join()
            // The text result stays with the text mode.
            onUi { vm.prompt = "dog" }
            onUi { vm.run() }
            until("text result") { vm.result?.prompt == "dog" && !vm.busy }
            val textResult = vm.result
            onUi { vm.changeInputMode(InputMode.Click) }
            assertNull(vm.result, "click mode starts empty")

            // One point: 3 candidates, SAM's best shown; picking another runs nothing.
            onUi { vm.addPoint(100f, 80f, positive = true) }
            idle()
            assertEquals(1, backend.calls.size)
            assertTrue(backend.calls[0].multimask && !backend.calls[0].refined)
            assertEquals(3, vm.clickResult!!.iou.size)
            assertEquals(vm.clickResult!!.best, vm.candidate)
            assertEquals(1, vm.result!!.instances.size)
            onUi { vm.pickCandidate(2) }
            assertEquals(2, vm.candidate)
            assertEquals(1, backend.calls.size, "picking a candidate is host-only")

            // A second (negative) point: one mask, refined by the shown one.
            onUi { vm.addPoint(200f, 150f, positive = false) }
            idle()
            assertEquals(2, backend.calls.size)
            with(backend.calls[1]) { assertEquals(2, points.size); assertTrue(!multimask && refined) }
            assertEquals(1, vm.clickResult!!.iou.size)

            // Undo: the step before comes back as it was (its mask, its candidate), with no model call.
            val oneCall = backend.calls.size
            onUi { vm.undoClick() }
            idle()
            assertEquals(1, vm.points.size)
            assertEquals(3, vm.clickResult!!.iou.size)
            assertEquals(2, vm.candidate)
            assertEquals(oneCall, backend.calls.size, "a restored step runs nothing")
            onUi { vm.undoClick() }   // the candidate pick
            assertEquals(vm.clickResult!!.best, vm.candidate)
            onUi { vm.undoClick() }   // the first point
            assertNull(vm.result, "nothing placed: nothing shown")
            // ↷: the point again, its mask kept with the step.
            onUi { vm.redo() }
            idle()
            assertEquals(oneCall, backend.calls.size, "its mask was kept")
            onUi { vm.undoClick() }
            assertNull(vm.result)

            // Rapid input while a call runs: one more call with all of it, only its answer shown.
            backend.gate = CountDownLatch(1)
            onUi { vm.addPoint(50f, 50f, true) }
            assertTrue(backend.entered.tryAcquire(3, 5, TimeUnit.SECONDS))   // the 3 calls so far
            onUi { repeat(5) { vm.addPoint(60f + it * 10, 60f, true) } }
            backend.gate.countDown()
            idle()
            assertEquals(4, backend.calls.size, "6 rapid points: 2 calls")
            assertEquals(6, backend.calls.last().points.size)
            assertEquals(1, vm.clickResult!!.iou.size)

            // A box, then another box: replaced, not added.
            onUi { vm.setBox(Box(10f, 10f, 120f, 90f)) }
            idle()
            onUi { vm.setBox(Box(150f, 100f, 20f, 30f)) }   // dragged up-left: normalized
            idle()
            assertEquals(Box(20f, 30f, 150f, 100f), backend.calls.last().box)

            // Keep as object: a second object starts from nothing.
            onUi { vm.keepObject() }
            assertEquals(1, vm.kept.size)
            assertEquals(0, vm.points.size)
            assertNull(vm.clickBox)
            onUi { vm.addPoint(250f, 200f, true) }
            idle()
            assertEquals(1, backend.calls.last().points.size)
            assertEquals(2, vm.result!!.instances.size, "the kept object and the current one")
            assertEquals(2, vm.shown.size)

            // Back to text: its result again; then click again: the objects again.
            onUi { vm.changeInputMode(InputMode.Text) }
            assertEquals(textResult, vm.result)
            onUi { vm.changeInputMode(InputMode.Click) }
            assertEquals(2, vm.result!!.instances.size)

            // A new photo clears every click and object.
            vm.openImage("/b.png").join()
            assertEquals(0, vm.points.size)
            assertEquals(0, vm.kept.size)
            assertNull(vm.result)
            assertNotNull(vm.image)
        } finally {
            worker.close()
            uiThread.close()
        }
    }

    @Test
    fun tapFollowsTheSelectedTool() = runBlocking<Unit> {
        val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val uiThread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val ui = CoroutineScope(SupervisorJob() + uiThread)
        val backend = RecordingBackend()
        val vm = VisionViewModel(backend, MemoryVisionIo(mapOf("/a.png" to MemoryVisionIo.gradient(320, 240))), ui, worker, previewMax = 160)
        suspend fun onUi(block: () -> Unit) = withContext(uiThread) { block() }
        suspend fun idle() = until("click idle") { !vm.clicking }
        try {
            vm.openImage("/a.png").join()
            onUi { vm.changeInputMode(InputMode.Click) }
            assertEquals(ClickTool.Positive, vm.clickTool)
            onUi { vm.tap(100f, 80f) }; idle()
            // The - tool: a tap is a negative point, refining the shown mask.
            onUi { vm.clickTool = ClickTool.Negative; vm.tap(120f, 90f) }; idle()
            assertEquals(listOf(true, false), vm.points.map { it.positive })
            assertTrue(backend.calls.last().refined)
            // The box tool: a plain tap places nothing; a long-press / right-click is still negative.
            var placed = true
            onUi { vm.clickTool = ClickTool.Box; placed = vm.tap(10f, 10f) }
            assertTrue(!placed)
            assertEquals(2, vm.points.size)
            onUi { vm.clickTool = ClickTool.Positive; vm.tap(30f, 30f, negative = true) }; idle()
            assertEquals(listOf(true, false, false), vm.points.map { it.positive })
            // Undo takes back the last point; Clear empties everything.
            onUi { vm.undoClick() }; idle()
            assertEquals(2, vm.points.size)
            onUi { vm.clearClicks() }
            assertEquals(0, vm.points.size)
            assertNull(vm.result)
        } finally {
            worker.close()
            uiThread.close()
        }
    }
}
