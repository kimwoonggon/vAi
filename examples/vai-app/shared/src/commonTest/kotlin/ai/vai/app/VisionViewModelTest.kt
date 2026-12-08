/*=============================================================================
  Written by   (contributor)
  Test         The Vision tab's view-model on the stub backend: one model run
               per (image, prompt); sliders and toggles re-filter on the host
               only; export writes an overlay and JSON whose RLE decodes back
               to the shown masks; batch runs, cancels and reopens rows
               without re-running.
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.PostProcess
import ai.vai.app.vision.Rle
import ai.vai.app.vision.StubSegmentationBackend
import ai.vai.app.vision.VisionMode
import ai.vai.app.vision.VisionViewModel
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class VisionViewModelTest {
    private val images = mapOf(
        "/img/a.png" to MemoryVisionIo.gradient(320, 240),
        "/img/b.png" to MemoryVisionIo.gradient(200, 300),
        "/img/c.png" to MemoryVisionIo.gradient(64, 64),
        "/big.png" to MemoryVisionIo.gradient(2000, 1000),
    )

    private fun TestScope.vm(backend: StubSegmentationBackend = StubSegmentationBackend(), io: MemoryVisionIo = MemoryVisionIo(images)) =
        VisionViewModel(backend, io, this, StandardTestDispatcher(testScheduler), previewMax = 256)

    /** A backend that starts unloaded and announces the encode's two stages (as SAM 3.1 does). */
    private class LazyBackend(private val inner: StubSegmentationBackend = StubSegmentationBackend()) :
        ai.vai.app.vision.SegmentationBackend by inner {
        var isLoaded = false
        var loads = 0
        var encodes = 0
        val stages = mutableListOf<String>()
        override val loaded get() = isLoaded
        var failLoad: String? = null
        override fun load(fp16: Boolean, onProgress: (String) -> Unit) {
            failLoad?.let { throw IllegalStateException(it) }
            if (!isLoaded) { loads++; isLoaded = true }
        }
        override fun setImage(image: ai.vai.app.vision.RgbImage) = setImage(image) {}
        override fun setImage(image: ai.vai.app.vision.RgbImage, onStage: (String) -> Unit) {
            check(isLoaded) { "encode without the model" }
            onStage("resize"); stages += "resize"; onStage("vit_fpn"); stages += "vit_fpn"
            encodes++; inner.setImage(image)
        }
        override fun close() { isLoaded = false }
    }

    @Test
    fun aLoadWithoutAPhotoWarmsTheEncoderUpAndTheFirstPhotoIsStillEncoded() = runTest {
        val b = LazyBackend()
        val vm = VisionViewModel(b, MemoryVisionIo(images), this, StandardTestDispatcher(testScheduler), previewMax = 256)
        vm.loadModel(); advanceUntilIdle()
        assertTrue(vm.modelLoaded)
        assertEquals(1, b.encodes, "one warm-up encode (the GPU pipelines) as part of the load")
        assertNotNull(vm.loadMs); assertNotNull(vm.warmupMs)
        assertNull(vm.loadStep)
        vm.openImage("/img/a.png"); advanceUntilIdle()
        assertEquals(2, b.encodes, "the photo itself is encoded, not taken for the warm-up frame")
        // A photo already shown: its own encode is the warm-up, no extra one.
        val b2 = LazyBackend()
        val vm2 = VisionViewModel(b2, MemoryVisionIo(images), this, StandardTestDispatcher(testScheduler), previewMax = 256)
        vm2.openImage("/img/a.png"); advanceUntilIdle()
        vm2.loadModel(); advanceUntilIdle()
        assertEquals(1, b2.encodes)
        assertNull(vm2.warmupMs)
    }

    @Test
    fun nothingRunsUntilTheModelIsLoadedThenTheShownPhotoIsEncoded() = runTest {
        val b = LazyBackend()
        val vm = VisionViewModel(b, MemoryVisionIo(images), this, StandardTestDispatcher(testScheduler), previewMax = 256)
        assertTrue(!vm.modelLoaded)
        vm.openImage("/img/a.png"); advanceUntilIdle()
        assertTrue(vm.image != null, "the photo is shown without the model")
        assertEquals(0, b.loads); assertEquals(0, b.encodes)
        vm.prompt = "dog"
        assertNull(vm.run(), "no implicit load on a prompt")
        assertEquals("needsModel", vm.status)
        vm.loadModel(); advanceUntilIdle()
        assertTrue(vm.modelLoaded && vm.loadMs != null)
        assertEquals(1, b.loads)
        assertEquals(1, b.encodes, "loading encodes the photo already shown")
        assertEquals(listOf("resize", "vit_fpn"), b.stages)
        assertNull(vm.encodeStage)
        vm.run(); advanceUntilIdle()
        assertEquals(1, b.encodes, "the prompt reuses the encode")
        assertTrue(vm.result != null)
        // Opening another photo once loaded encodes it at once.
        vm.openImage("/img/b.png"); advanceUntilIdle()
        assertEquals(2, b.encodes)
        // Unload: the photo stays, nothing runs until the next load.
        vm.unloadModel(); advanceUntilIdle()
        assertTrue(!vm.modelLoaded && vm.image != null)
        assertNull(vm.run())
        vm.loadModel(); advanceUntilIdle()
        assertEquals(3, b.encodes)
    }

    @Test
    fun aFailedLoadIsAnErrorStateNotACrash() = runTest {
        val b = LazyBackend().apply { failLoad = "SAM 3.1 files incomplete" }
        val vm = VisionViewModel(b, MemoryVisionIo(images), this, StandardTestDispatcher(testScheduler), previewMax = 256)
        vm.openImage("/img/a.png"); advanceUntilIdle()
        vm.loadModel(); advanceUntilIdle()
        assertEquals("SAM 3.1 files incomplete", vm.error)
        assertTrue(!vm.modelLoaded && !vm.modelLoading && !vm.busy)
        b.failLoad = null
        vm.loadModel(); advanceUntilIdle()
        assertTrue(vm.modelLoaded)
        assertNull(vm.error)
    }

    @Test
    fun timingsShowTheImageEncodeWithTheFirstPromptOnly() = runTest {
        val vm = vm()
        vm.openImage("/img/a.png"); advanceUntilIdle()
        assertNull(vm.timings)
        vm.prompt = "dog"
        vm.run(); advanceUntilIdle()
        val first = vm.timings!!
        assertTrue(first.imageMs != null && first.promptMs != null && first.clickMs == null)
        assertNull(first.loadMs, "the stub is always loaded")
        vm.prompt = "cat"
        vm.run(); advanceUntilIdle()
        val second = vm.timings!!
        assertNull(second.imageMs, "the image was encoded once, for the first prompt")
        assertTrue(second.promptMs != null)
        vm.closeImage()
        assertNull(vm.timings)
    }

    @Test
    fun runOnceThenSlidersReFilterWithoutRerunning() = runTest {
        val backend = StubSegmentationBackend()
        val vm = vm(backend)
        vm.openImage("/img/a.png"); advanceUntilIdle()
        assertEquals(1, backend.setImageCalls)
        vm.prompt = "dog"
        vm.run(); advanceUntilIdle()
        assertNull(vm.error)
        assertEquals(1, vm.runs)
        assertEquals(1, backend.segmentCalls)
        val all = vm.result!!.instances.size
        assertTrue(all >= 3)

        vm.changeConfidence(0f)
        assertEquals(all, vm.candidates.size)
        vm.changeConfidence(0.6f)
        val few = vm.candidates.size
        assertTrue(few in 1 until all, "confidence 0.6 keeps $few of $all")
        assertTrue(vm.candidates.all { it.score >= 0.6f })

        val area = vm.shown.sumOf { it.mask.area }
        vm.changeMaskThreshold(0.9f)
        assertTrue(vm.shown.sumOf { it.mask.area } < area, "a higher mask threshold shrinks the masks")
        vm.changeMaskThreshold(0.1f)
        assertTrue(vm.shown.sumOf { it.mask.area } > area)

        assertEquals(1, backend.segmentCalls, "sliders must not re-run the model")
        assertEquals(1, vm.runs)
    }

    @Test
    fun previewIsDownscaledAndBoxesFollow() = runTest {
        val vm = vm()
        vm.openImage("/big.png"); advanceUntilIdle()
        assertEquals(256, vm.preview!!.width)
        assertEquals(128, vm.preview!!.height)
        vm.prompt = "cat"; vm.run(); advanceUntilIdle()
        vm.changeConfidence(0f)
        val r = vm.result!!
        for (s in vm.shown) {
            val full = r.instances.first { it.id == s.instance.id }.box
            assertEquals(full.x0 * 256 / 2000, s.instance.box.x0, 1e-3f)
            assertEquals(256, s.mask.width)
            assertEquals(128, s.mask.height)
        }
        assertEquals(256 * 128, vm.overlay!!.size)
    }

    @Test
    fun togglesHideAndShow() = runTest {
        val vm = vm()
        vm.openImage("/img/a.png"); advanceUntilIdle()
        vm.prompt = "cup"; vm.run(); advanceUntilIdle()
        vm.changeConfidence(0f)
        val n = vm.shown.size
        val first = vm.candidates.first().id
        vm.toggle(first)
        assertEquals(n - 1, vm.shown.size)
        assertTrue(vm.shown.none { it.instance.id == first })
        vm.toggle(first)
        assertEquals(n, vm.shown.size)
        vm.showAll(false)
        assertEquals(0, vm.shown.size)
        assertEquals(n, vm.candidates.size)
        vm.showAll(true)
        assertEquals(n, vm.shown.size)
    }

    @Test
    fun exportWritesOverlayAndRleThatDecodesToTheMasks() = runTest {
        val io = MemoryVisionIo(images)
        val vm = vm(io = io)
        vm.openImage("/img/a.png"); advanceUntilIdle()
        vm.prompt = "person"; vm.run(); advanceUntilIdle()
        vm.changeConfidence(0.4f)
        vm.toggle(vm.candidates.last().id)
        vm.export("/out"); advanceUntilIdle()
        assertEquals(listOf("/out/a_overlay.png", "/out/a.json"), vm.lastExport)
        val (argb, w, h) = io.pngs.getValue("/out/a_overlay.png")
        assertEquals(320 to 240, w to h)
        assertNotEquals(images.getValue("/img/a.png").argb.toList(), argb.toList(), "the overlay changes pixels")

        val json = Json.parseToJsonElement(io.written.getValue("/out/a.json")).jsonObject
        assertEquals("person", json["prompt"]!!.jsonPrimitive.content)
        assertEquals(0.4f, json["thresholds"]!!.jsonObject["confidence"]!!.jsonPrimitive.float)
        val inst = json["instances"]!!.jsonArray
        assertEquals(vm.shown.size, inst.size, "export holds what is shown (toggled-off left out)")
        val r = vm.result!!
        for (e in inst) {
            val o = e.jsonObject
            val id = o["id"]!!.jsonPrimitive.int
            val seg = o["segmentation"]!!.jsonObject
            val size = seg["size"]!!.jsonArray.map { it.jsonPrimitive.int }
            assertEquals(listOf(240, 320), size, "COCO size is [h, w]")
            val decoded = Rle.decode(Rle.fromCocoString(seg["counts"]!!.jsonPrimitive.content), 320, 240)
            val expected = PostProcess.binarize(r.instances.first { it.id == id }.mask, 320, 240, vm.maskThreshold)
            assertContentEquals(expected.bits, decoded.bits)
            assertEquals(expected.area, o["area"]!!.jsonPrimitive.int)
            assertEquals(4, o["bbox_xyxy"]!!.jsonArray.size)
        }
        assertEquals(inst.size, io.labels.getValue("/out/a_overlay.png").size)
    }

    @Test
    fun batchRunsEveryImageAndReopensWithoutRerunning() = runTest {
        val backend = StubSegmentationBackend()
        val io = MemoryVisionIo(images)
        val vm = vm(backend, io)
        vm.openFolder("/img"); advanceUntilIdle()
        assertEquals(VisionMode.Batch, vm.mode)
        assertEquals(listOf("/img/a.png", "/img/b.png", "/img/c.png"), vm.batch.map { it.path })
        vm.prompt = "tree"
        vm.runBatch("/out"); advanceUntilIdle()
        assertEquals(3, vm.batchDone)
        assertTrue(vm.batch.all { it.state == "done" && it.result != null })
        assertEquals(3, backend.segmentCalls)
        assertEquals(setOf("/out/a.json", "/out/b.json", "/out/c.json"), io.written.keys)

        vm.openBatchItem(1); advanceUntilIdle()
        assertEquals(VisionMode.Single, vm.mode)
        assertEquals("/img/b.png", vm.imagePath)
        assertEquals(vm.batch[1].result, vm.result)
        assertEquals(3, backend.segmentCalls, "opening a row reuses its result")
        // Every row keeps its own timings (no load row: the stub is always loaded); a reopened row shows them.
        val t = vm.batch.map { it.timings!! }
        assertTrue(t.all { it.loadMs == null })
        assertTrue(t.all { it.imageMs != null && it.promptMs != null && it.totalMs >= 0.0 })
        assertEquals(vm.batch[1].timings, vm.timings)
    }

    @Test
    fun batchCancelStopsAfterTheCurrentImage() = runTest {
        lateinit var vm: VisionViewModel
        val backend = CancellingBackend(StubSegmentationBackend()) { vm.cancelBatch() }
        vm = VisionViewModel(backend, MemoryVisionIo(images), this, StandardTestDispatcher(testScheduler))
        vm.openFolder("/img"); advanceUntilIdle()
        vm.prompt = "x"
        vm.runBatch(); advanceUntilIdle()
        assertEquals(listOf("done", "cancelled", "cancelled"), vm.batch.map { it.state })
        assertEquals(1, backend.calls)
        assertTrue(!vm.busy)
    }

    @Test
    fun badImageReportsAnErrorAndNothingRuns() = runTest {
        val vm = vm()
        vm.openImage("/missing.png"); advanceUntilIdle()
        assertTrue(vm.error!!.contains("no image"))
        vm.prompt = "x"
        assertNull(vm.run())
    }
}

/** Calls [onFirst] during the first segment (a cancel pressed while an image runs). */
class CancellingBackend(private val inner: StubSegmentationBackend, private val onFirst: () -> Unit) :
    ai.vai.app.vision.SegmentationBackend by inner {
    var calls = 0
    override fun segment(prompt: String): ai.vai.app.vision.SegResult {
        calls++
        if (calls == 1) onFirst()
        return inner.segment(prompt)
    }
}
