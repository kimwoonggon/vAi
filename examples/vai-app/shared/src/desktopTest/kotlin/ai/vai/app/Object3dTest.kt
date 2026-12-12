/*=============================================================================
  Written by   (contributor)
  Test         The 3D feature without a GPU or Python: the job's log parsed
               (a recorded run of tools/sam3d_reference_job.py, with the
               official code's own lines between), the orbit camera, and the
               view model with a scripted backend and a counting renderer:
               progress, Cancel, the viewer opening on the result, drag /
               wheel / double-click, half-size frames while dragging, and
               conflated requests (a burst of drags draws few frames).
=============================================================================*/

package ai.vai.app

import ai.vai.app.object3d.Obj3dCancelled
import ai.vai.app.object3d.Obj3dProgress
import ai.vai.app.object3d.Obj3dResult
import ai.vai.app.object3d.Obj3dStage
import ai.vai.app.object3d.Object3dIo
import ai.vai.app.object3d.Object3dViewModel
import ai.vai.app.object3d.ObjectTo3d
import ai.vai.app.object3d.OrbitCamera
import ai.vai.app.object3d.ReferenceHarnessBackend
import ai.vai.app.object3d.Sam3dLog
import ai.vai.app.object3d.SplatBackground
import ai.vai.app.object3d.SplatBounds
import ai.vai.app.object3d.SplatRenderer
import ai.vai.app.object3d.SplatScene
import ai.vai.app.vision.RgbImage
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
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

/** A recorded run (2 + 2 steps), the official code's loguru lines and warnings in between. */
val RECORDED_SAM3D_LOG = """
[vai3d] stage load
2026-12-09 00:02:11.402 +09:00 | INFO     | sam3d_objects.pipeline.inference_pipeline:set_attention_backend:17 - GPU name is CPU
/opt/venv/lib/python3.11/site-packages/moge/model/v1.py:171: UserWarning: The following deprecated/invalid arguments are ignored: {'output_mask': True, 'split_head': True}
2026-12-09 00:02:25.880 +09:00 | INFO     | sam3d_objects.model.io:load_model_from_checkpoint:158 - Loading checkpoint from /w/ss_generator.ckpt
[vai3d] stage condition
2026-12-09 00:03:02.115 +09:00 | INFO     | sam3d_objects.pipeline.inference_pipeline:get_condition_input:633 - Running condition embedder ...
2026-12-09 00:03:04.950 +09:00 | INFO     | sam3d_objects.pipeline.inference_pipeline:get_condition_input:637 - Condition embedder finishes!
[vai3d] shape 1/2
[vai3d] shape 2/2
2026-12-09 00:03:40.001 +09:00 | INFO     | sam3d_objects.pipeline.inference_pipeline:sample_slat:744 - Sampling sparse latent: inference_steps=2, strength=1, interval=[0, 500], rescale_t=1
[vai3d] texture 1/2
[vai3d] texture 2/2
[vai3d] stage gaussians
[vai3d] ply /tmp/job/object.ply
[vai3d] done {"ply": "/tmp/job/object.ply", "gaussians": 612416, "voxels": 19138, "total_seconds": 171.4}
""".trimIndent()

class Object3dTest {
    @Test
    fun parsesTheRecordedLog() {
        val events = RECORDED_SAM3D_LOG.lines().mapNotNull { Sam3dLog.parse(it) }
        val progress = events.filterIsInstance<Sam3dLog.Progress>().map { it.progress }
        assertEquals(listOf(
            Obj3dProgress(Obj3dStage.Load), Obj3dProgress(Obj3dStage.Condition), Obj3dProgress(Obj3dStage.Condition),
            Obj3dProgress(Obj3dStage.Shape, 1, 2), Obj3dProgress(Obj3dStage.Shape, 2, 2),
            Obj3dProgress(Obj3dStage.Texture, 1, 2), Obj3dProgress(Obj3dStage.Texture, 2, 2),
            Obj3dProgress(Obj3dStage.Gaussians),
        ), progress)
        assertEquals("/tmp/job/object.ply", events.filterIsInstance<Sam3dLog.Ply>().single().path)
        assertTrue("\"gaussians\": 612416" in events.filterIsInstance<Sam3dLog.Done>().single().json)
        assertEquals(Sam3dLog.Error("RuntimeError: out of memory"), Sam3dLog.parse("[vai3d] error RuntimeError: out of memory"))
        assertNull(Sam3dLog.parse("[vai3d] shape x/25"))
        assertNull(Sam3dLog.parse("[ss ss25] total 1.0s"))
    }

    @Test
    fun orbitCamera() {
        val b = SplatBounds(10, floatArrayOf(0f, 0f, 0f), floatArrayOf(2f, 2f, 2f), floatArrayOf(1f, 1f, 1f), 1.732f)
        val c = OrbitCamera.framing(b)
        // The first view: from +x, 15 degrees up, z up; the centre projects to the image centre.
        val m = c.matrix(200, 100)
        fun project(p: FloatArray): Pair<Float, Float> {
            val x = m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3]
            val y = m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7]
            val z = m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]
            return (m[16] * x / z + m[18]) to (m[17] * y / z + m[19])
        }
        val (cx, cy) = project(b.center)
        assertEquals(100f, cx, 0.01f); assertEquals(50f, cy, 0.01f)
        val (_, above) = project(floatArrayOf(1f, 1f, 1.5f))
        assertTrue(above < 50f, "z up is image up")
        assertTrue(c.eye()[0] > 1f + c.currentDistance * 0.9f, "the eye is on +x")
        assertEquals(m[16], m[17]); assertEquals(0.5f * 100 / kotlin.math.tan(Math.toRadians(20.0)).toFloat(), m[16], 0.01f)
        // A SAM 3D object (the shoe's box): about the origin, 2.0 away, like the reference renders.
        val shoe = OrbitCamera.framing(SplatBounds(609568, floatArrayOf(-0.25f, -0.5f, -0.3f), floatArrayOf(0.25f, 0.5f, 0.3f),
            floatArrayOf(0f, 0f, 0f), 0.63f))
        assertEquals(OrbitCamera.SAM3D_DISTANCE, shoe.currentDistance, 1e-4f)
        assertTrue(shoe.center.all { it == 0f })

        // Drag: yaw by half a turn per view height; pitch stays off the poles.
        val turned = c.drag(50f, 0f, 100f)
        assertEquals(-90f, turned.yawDeg, 0.01f)
        assertEquals(OrbitCamera.MAX_PITCH, c.drag(0f, 10_000f, 100f).pitchDeg)
        assertEquals(180f, c.drag(-100f, 0f, 100f).yawDeg.let { if (it < 0) it + 360f else it }, 0.01f)
        // Wheel: farther, nearer, within reach.
        assertTrue(c.zoom(1f).currentDistance > c.currentDistance)
        assertEquals(c.fitDistance * 0.15f, c.zoom(-1000f).currentDistance, 1e-4f)
        assertEquals(c.fitDistance * 8f, c.zoom(1000f).currentDistance, 1e-3f)
        // Double-click: back to the first view.
        assertEquals(c, turned.zoom(3f).drag(0f, 30f, 100f).reset())
    }

    private class ScriptedBackend : ObjectTo3d {
        override val name = "scripted"
        override val labelKey = "obj3d.backend.reference"
        override var unavailableReason: String? = null
        val gate = CountDownLatch(1)
        @Volatile var cancelled = false
        var inputs = mutableListOf<String>()
        override fun run(rgbaPng: String, workDir: String, onProgress: (Obj3dProgress) -> Unit, onLog: (String) -> Unit): Obj3dResult {
            inputs += rgbaPng
            for (line in RECORDED_SAM3D_LOG.lines().take(11)) Sam3dLog.parse(line)?.let { if (it is Sam3dLog.Progress) onProgress(it.progress) }
            gate.await(10, TimeUnit.SECONDS)
            if (cancelled) throw Obj3dCancelled()
            return Obj3dResult("$workDir/object.ply", 612416, 171.4, "{}")
        }
        override fun cancel() { cancelled = true; gate.countDown() }
    }

    class CountingRenderer : SplatRenderer {
        val sizes = java.util.Collections.synchronizedList(mutableListOf<Pair<Int, Int>>())
        @Volatile var slow = 0L
        var closed = 0
        override fun load(plyPath: String): SplatScene = object : SplatScene {
            override val bounds = SplatBounds(1000, floatArrayOf(-1f, -1f, -1f), floatArrayOf(1f, 1f, 1f), floatArrayOf(0f, 0f, 0f), 1.732f)
            override fun render(camera: FloatArray, width: Int, height: Int, background: SplatBackground): IntArray {
                if (slow > 0) Thread.sleep(slow)
                sizes += width to height
                return IntArray(width * height) { if (background == SplatBackground.Black) 0xFF000000.toInt() else -1 }
            }
            override val lastMs = 1.0
            override fun close() { closed++ }
        }
    }

    private class MemoryIo : Object3dIo {
        val written = mutableListOf<Pair<String, Int>>()
        override fun workRoot() = "/work"
        override fun join(dir: String, name: String) = "$dir/$name"
        override fun ensureDir(dir: String) {}
        override fun writeRgbaPng(path: String, argb: IntArray, mask: BooleanArray, width: Int, height: Int) { written += path to mask.count { it } }
        val copies = mutableListOf<Pair<String, String>>()
        /** Files the "job folder" has (copying anything else fails, as on disk). */
        var present = setOf<String>()
        override fun copyFile(from: String, to: String) { check(from in present) { "no $from" }; copies += from to to }
    }

    private suspend fun until(cond: () -> Boolean) = withTimeout(10_000) { while (!cond()) delay(5) }

    private fun withVm(backend: ObjectTo3d, renderer: SplatRenderer, block: suspend (Object3dViewModel, MemoryIo, suspend (() -> Unit) -> Unit) -> Unit) = runBlocking {
        val worker = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val jobs = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val uiThread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val io = MemoryIo()
        val vm = Object3dViewModel(backend, renderer, io, CoroutineScope(SupervisorJob() + uiThread), worker, jobs) { "job-1" }
        try { block(vm, io) { f -> withContext(uiThread) { f() } } } finally { worker.close(); jobs.close(); uiThread.close() }
    }

    private val photo = RgbImage(4, 3, IntArray(12) { -1 })
    private val mask = BooleanArray(12) { it in 4..7 }

    @Test
    fun jobProgressThenTheViewer() {
        val backend = ScriptedBackend()
        val renderer = CountingRenderer()
        withVm(backend, renderer) { vm, io, onUi ->
            onUi { assertNotNull(vm.start(photo, mask)) }
            until { vm.progress?.stage == Obj3dStage.Texture }
            assertEquals(Object3dViewModel.Phase.Running, vm.phase)
            assertEquals(Obj3dProgress(Obj3dStage.Texture, 1, 2), vm.progress)
            assertNotNull(vm.started)
            assertEquals(listOf("/work/job-1/input.png" to 4), io.written, "the photo with its mask, in the job's folder")
            onUi { assertNull(vm.start(photo, mask), "one job at a time") }
            backend.gate.countDown()
            until { vm.phase == Object3dViewModel.Phase.Done && vm.bounds != null }
            assertEquals("/work/job-1/object.ply", vm.result!!.plyPath)
            assertTrue(vm.viewerOpen)
            assertNull(vm.started)
            assertNotNull(vm.elapsedSeconds)
        }
    }

    @Test
    fun cancelStopsTheJob() {
        val backend = ScriptedBackend()
        withVm(backend, CountingRenderer()) { vm, _, onUi ->
            onUi { vm.start(photo, mask) }
            until { vm.progress?.stage == Obj3dStage.Texture }
            onUi { vm.cancel() }
            until { vm.phase == Object3dViewModel.Phase.Cancelled }
            assertTrue(backend.cancelled)
            assertNull(vm.result)
            assertTrue(!vm.viewerOpen)
            // Unavailable: says why, starts nothing.
            backend.unavailableReason = "no python"
            onUi { assertNull(vm.start(photo, mask)) }
            assertEquals(Object3dViewModel.Phase.Failed, vm.phase)
            assertEquals("no python", vm.error)
        }
    }

    @Test
    fun aSavedPlyTakesItsInputAndResultAlong() {
        withVm(ScriptedBackend(), CountingRenderer()) { vm, io, _ ->
            io.present = setOf("/work/job-7/object.ply", "/work/job-7/input.png", "/work/job-7/result.json")
            vm.openViewer("/work/job-7/object.ply").join()
            assertEquals("sam3d-job-7.ply", vm.saveName())
            vm.savePly("/out/sam3d-job-7.ply") { p -> "Gallery/" + p.substringAfterLast('/') }!!.join()
            assertEquals(listOf("/out/sam3d-job-7.ply", "/out/sam3d-job-7-input.png", "/out/sam3d-job-7.json"), io.copies.map { it.second })
            assertEquals("Gallery/sam3d-job-7.ply, Gallery/sam3d-job-7-input.png, Gallery/sam3d-job-7.json", vm.saved)
            // A PLY opened on its own (no job beside it): just the PLY, under the path it was saved at.
            io.copies.clear(); io.present = setOf("/sd/a.ply")
            vm.openViewer("/sd/a.ply").join()
            vm.savePly("/out/a.ply")!!.join()
            assertEquals(listOf("/out/a.ply"), io.copies.map { it.second })
            assertEquals("/out/a.ply", vm.saved)
        }
    }

    @Test
    fun viewerInteraction() {
        val renderer = CountingRenderer()
        withVm(ScriptedBackend(), renderer) { vm, _, onUi ->
            vm.openViewer("/x.ply").join()
            val first = vm.camera!!
            onUi { vm.resize(800, 600) }
            until { vm.frame?.width == 800 }
            assertEquals(600, vm.frame!!.height)

            // Dragging: half-size frames; the end of the drag draws one at full size.
            onUi { vm.dragBy(40f, 0f) }
            until { vm.frame?.width == 400 }
            assertTrue(abs(vm.camera!!.yawDeg - (first.yawDeg - 40f * 180f / 600f)) < 0.01f)
            onUi { vm.dragEnd() }
            until { vm.frame?.width == 800 }

            // A burst of drags while frames are slow: conflated, far fewer frames than drags.
            renderer.slow = 40
            val before = renderer.sizes.size
            onUi { repeat(50) { vm.dragBy(2f, 1f) } }
            delay(50)
            onUi { repeat(50) { vm.dragBy(2f, 1f) } }
            delay(300)
            val drawn = renderer.sizes.size - before
            assertTrue(drawn in 1..6, "conflated: $drawn frames for 100 drags")
            renderer.slow = 0
            onUi { vm.dragEnd() }

            // Wheel, background, double-click.
            onUi { vm.zoomBy(2f) }
            assertTrue(vm.camera!!.currentDistance > first.currentDistance)
            onUi { vm.changeBackground(SplatBackground.Black) }
            until { vm.frame?.argb?.get(0) == 0xFF000000.toInt() }
            onUi { vm.resetView() }
            assertEquals(first, vm.camera)

            onUi { vm.closeViewer() }
            until { renderer.closed == 1 }
            assertNull(vm.frame)
        }
    }

    @Test fun referenceScheduleDefaultsToFastAndHonoursSettings() {
        val home = java.io.File(System.getProperty("java.io.tmpdir"), "vai-sched-" + System.nanoTime()).apply { mkdirs() }
        try {
            fun backend(vararg kv: Pair<String, String>) = ReferenceHarnessBackend(home) { k -> kv.toMap()[k] }
            assertEquals(ReferenceHarnessBackend.Schedule(4, true, 12), backend().schedule)
            assertEquals(ReferenceHarnessBackend.Schedule(25, false, 25), backend("VAI_SAM3D_QUALITY" to "official").schedule)
            assertEquals(ReferenceHarnessBackend.Schedule(8, false, 8), backend("VAI_SAM3D_STEPS" to "8").schedule)
            java.io.File(home, "sam3d.properties").writeText("quality=official\n")
            assertEquals(ReferenceHarnessBackend.Schedule(25, false, 25), backend().schedule)
        } finally { home.deleteRecursively() }
    }

    @Test fun vaiBackendReportsWhatIsMissing() {
        val home = java.io.File(System.getProperty("java.io.tmpdir"), "vai-vaibk-" + System.nanoTime()).apply { mkdirs() }
        try {
            val b = ai.vai.app.object3d.VaiSam3dBackend(home) { k -> if (k == "VAI_SAM3D_RUN") "/nonexistent/bin/sam3d-objects-run" else null }
            assertTrue(!b.installed)
            assertTrue(b.unavailableReason!!.contains("sam3d-objects-run"))
            assertEquals("obj3d.backend.vaiTorchFront", b.labelKey)
        } finally { home.deleteRecursively() }
    }

    @Test fun vaiBackendNeedsNoPythonWithTheVaiFrontEnd() {
        val home = java.io.File(System.getProperty("java.io.tmpdir"), "vai-vaifront-" + System.nanoTime()).apply { mkdirs() }
        try {
            val bin = java.io.File(home, "repo/build-release/bin").apply { mkdirs() }
            for (n in listOf("sam3d-objects-run", "sam3d-preprocess-run"))
                java.io.File(bin, n).apply { writeText("#!/bin/sh\n"); setExecutable(true) }
            java.io.File(home, "repo/data/ckpts/sam3d-objects").mkdirs()
            java.io.File(home, "repo/data/ckpts/moge-vitl").mkdirs()
            val b = ai.vai.app.object3d.VaiSam3dBackend(home) { k ->
                when (k) {
                    "VAI_SAM3D_RUN" -> java.io.File(bin, "sam3d-objects-run").path
                    "VAI_SAM3D_PYTHON" -> "/nonexistent/python"
                    else -> null
                }
            }
            assertTrue(b.installed)
            assertTrue(b.vaiFrontEnd)
            assertEquals(null, b.unavailableReason)
            assertEquals("obj3d.backend.vai", b.labelKey)
        } finally { home.deleteRecursively() }
    }

    @Test fun `a pinch zooms, two fingers pan, a double tap puts both back`() {
        val c = OrbitCamera(floatArrayOf(0f, 0f, 0f), 0.5f)
        val d0 = c.currentDistance
        assertEquals(d0 / 2f, c.pinch(2f).currentDistance, 1e-4f, "fingers twice as far apart: half the distance")
        assertEquals(c.fitDistance * 0.15f, c.pinch(1000f).currentDistance, 1e-4f, "kept within reach")
        // From +x looking at the origin (yaw 0): the view's right is -y... whatever it is, a pan moves
        // the centre across the view, not along it, and by the distance the fingers' move covers there.
        val m = c.matrix(1000, 1000)
        val forward = floatArrayOf(m[8], m[9], m[10])
        val p = c.pan(100f, 0f, 1000f)
        val moved = p.center
        val along = moved[0] * forward[0] + moved[1] * forward[1] + moved[2] * forward[2]
        assertEquals(0f, along, 1e-5f, "pan stays in the view plane")
        val len = kotlin.math.sqrt(moved[0] * moved[0] + moved[1] * moved[1] + moved[2] * moved[2])
        val expected = 2f * d0 * kotlin.math.tan(20f * kotlin.math.PI.toFloat() / 180f) * 100f / 1000f
        assertEquals(expected, len, 1e-4f, "100 px of 1000 px: a tenth of the view's width at the centre")
        // The object follows the fingers: the old centre now projects right of the view's middle.
        val pm = p.matrix(1000, 1000)
        val x = pm[3]; val z = pm[11]   // the origin in camera space (x, z)
        assertTrue(pm[16] * x / z > 0f, "the object moved right with the fingers")
        val back = p.pinch(1.5f).reset()
        assertTrue(back.center.contentEquals(c.center) && back.distance == null, "double tap: the first view")
    }
}
