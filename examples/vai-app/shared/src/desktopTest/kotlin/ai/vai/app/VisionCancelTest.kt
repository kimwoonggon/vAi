/*=============================================================================
  Written by   (contributor)
  Test         Cancel in the Vision tab's single view: while the image encode
               (or a prompt) blocks the worker, Cancel frees the UI at once;
               a cancelled encode leaves no image to prompt on, a cancelled
               prompt keeps the last result, and the next call still runs
               (queued behind the one that was cancelled).
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.RgbImage
import ai.vai.app.vision.SegResult
import ai.vai.app.vision.SegmentationBackend
import ai.vai.app.vision.StubSegmentationBackend
import ai.vai.app.vision.VisionViewModel
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class VisionCancelTest {
    /** The stub, but setImage / segment wait for a gate the test opens. */
    private class GatedBackend : SegmentationBackend {
        val stub = StubSegmentationBackend()
        @Volatile var gate = CountDownLatch(0)
        val entered = CountDownLatch(1)
        @Volatile var stops = 0
        override val name = "gated"
        override val isReal = false
        override val unavailableReason: String? = null
        override fun setImage(image: RgbImage) { entered.countDown(); gate.await(10, TimeUnit.SECONDS); stub.setImage(image) }
        override fun segment(prompt: String): SegResult { gate.await(10, TimeUnit.SECONDS); return stub.segment(prompt) }
        override fun requestStop() { stops++ }
    }

    private suspend fun until(what: String, cond: () -> Boolean) = withTimeout(10_000) {
        while (!cond()) delay(10)
    }

    @Test
    fun cancelFreesTheUiAndTheNextCallStillRuns() = runBlocking {
        val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val ui = CoroutineScope(SupervisorJob() + Dispatchers.Default)
        val backend = GatedBackend()
        val io = MemoryVisionIo(mapOf("/a.png" to MemoryVisionIo.gradient(320, 240), "/b.png" to MemoryVisionIo.gradient(200, 100)))
        val vm = VisionViewModel(backend, io, ui, worker, previewMax = 128)
        try {
            // A cancelled encode: busy ends at once although the worker is still blocked.
            backend.gate = CountDownLatch(1)
            vm.openImage("/a.png")
            assertTrue(backend.entered.await(5, TimeUnit.SECONDS))
            until("busy") { vm.busy }
            assertEquals("image", vm.stage)
            vm.cancel()
            until("idle after cancel") { !vm.busy }
            assertEquals(1, backend.stops)
            assertNull(vm.image, "a cancelled encode leaves nothing to prompt on")
            assertNull(vm.run())
            assertEquals("cancelled", vm.status)

            // The next image queues behind the cancelled pass and then works.
            vm.openImage("/b.png")
            backend.gate.countDown()
            until("b encoded") { !vm.busy && vm.image != null }
            assertEquals(200, vm.image!!.width)
            vm.prompt = "dog"
            vm.run()
            until("dog") { !vm.busy && vm.result != null }
            val first = vm.result!!

            // A cancelled prompt keeps the last result.
            backend.gate = CountDownLatch(1)
            vm.prompt = "cat"
            assertNotNull(vm.run())
            until("busy") { vm.busy }
            vm.cancel()
            until("idle") { !vm.busy }
            assertEquals(first, vm.result)
            assertEquals("cancelled", vm.status)
            backend.gate.countDown()
            vm.run()
            until("cat") { !vm.busy && vm.result?.prompt == "cat" }
            assertFalse(vm.busy)
            assertNull(vm.error)
        } finally {
            backend.gate.countDown()
            ui.cancel()
            worker.close()
        }
    }
}
