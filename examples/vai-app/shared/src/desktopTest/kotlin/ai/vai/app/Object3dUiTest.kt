/*=============================================================================
  Written by   (contributor)
  Test         The 3D feature on the desktop screen, with vAi's real splat
               renderer (libvai_app) and a scripted reconstruction that ends
               on a synthetic cloud: the Vision panel's card (the interim
               label, "3D로 만들기" once a mask is shown, the job's stage,
               elapsed time and Cancel), then the viewer (drag orbits, the
               wheel zooms, a double-click resets, the background toggle).
               And the camera window with a fake vai-camera: live frames,
               the shutter, a refused permission.
               Screenshots: <resultDir>/screenshots/30_* - 33_*.
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.ChatViewModel
import ai.vai.app.desktop.CameraMessages
import ai.vai.app.desktop.CameraPanel
import ai.vai.app.desktop.DesktopCamera
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.diag.DiagnosticsSource
import ai.vai.app.engine.VaiNative
import ai.vai.app.i18n.Lang
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import ai.vai.app.object3d.DesktopObject3dIo
import ai.vai.app.object3d.NativeSplatRenderer
import ai.vai.app.object3d.Obj3dCancelled
import ai.vai.app.object3d.Obj3dProgress
import ai.vai.app.object3d.Obj3dResult
import ai.vai.app.object3d.Object3dViewModel
import ai.vai.app.object3d.ObjectTo3d
import ai.vai.app.object3d.Sam3dLog
import ai.vai.app.object3d.SplatBackground
import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import ai.vai.app.ui.Tab
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.StubSegmentationBackend
import ai.vai.app.vision.VisionViewModel
import androidx.compose.ui.geometry.Offset
import ai.vai.app.object3d.OrbitCamera
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.doubleClick
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performMouseInput
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import androidx.compose.ui.test.swipe
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import org.junit.Assume.assumeTrue
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.PipedInputStream
import java.io.PipedOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

/** Plays the recorded log's progress, waits for [gate], ends on [ply]. */
class ScriptedObjectTo3d(private val ply: String) : ObjectTo3d {
    override val name = "scripted"
    override val labelKey = "obj3d.backend.reference"
    override val unavailableReason: String? = null
    val gate = CountDownLatch(1)
    @Volatile var cancelled = false
    override fun run(rgbaPng: String, workDir: String, onProgress: (Obj3dProgress) -> Unit, onLog: (String) -> Unit): Obj3dResult {
        for (line in RECORDED_SAM3D_LOG.lines().take(11)) {
            onLog(line)
            Sam3dLog.parse(line)?.let { if (it is Sam3dLog.Progress) onProgress(it.progress) }
        }
        gate.await(60, TimeUnit.SECONDS)
        if (cancelled) throw Obj3dCancelled()
        return Obj3dResult(ply, 20000, 171.4, "{}")
    }
    override fun cancel() { cancelled = true; gate.countDown() }
}

@OptIn(ExperimentalTestApi::class)
class Object3dUiTest {
    private val ui = TestEnv.uiScope("ui-3d")
    private val worker = TestEnv.workerDispatcher("engine-3d")

    private fun state(o: Object3dViewModel) = AppState(
        vision = VisionViewModel(StubSegmentationBackend(), DesktopVisionIo(), ui, worker),
        vlm = ChatViewModel(Task.VLM, ScriptedProvider(reply = "", pieces = 1), ui, worker),
        llm = ChatViewModel(Task.LLM, ScriptedProvider(reply = "", pieces = 1), ui, worker),
        models = ModelsViewModel(FakeStore(), ui, Dispatchers.IO),
        diagnostics = DiagnosticsViewModel(DiagnosticsSource { emptyList() }, ui, worker),
        object3d = o,
        initialTab = Tab.Vision, initialLang = Lang.KO,
    )

    /**
     * A real SAM 3D object in the viewer (-Pvai.splatPly=PLY, e.g. the harness's shoe): opened
     * with "PLY 열기" before any photo, drawn by vAi, turned with the mouse; a view after the
     * first is only a new camera (no session built). Shots 36 (first view) and 37 (turned).
     */
    @Test
    fun realObjectInTheViewer() = runDesktopComposeUiTest(1280, 820) {
        val ply = System.getProperty("vai.splatPly")?.takeIf { it.isNotBlank() }
        assumeTrue("-Pvai.splatPly=PLY", ply != null)
        assumeTrue("libvai_app not built: ${VaiNative.loadError}", VaiNative.available)
        val o = Object3dViewModel(ScriptedObjectTo3d(ply!!), NativeSplatRenderer, DesktopObject3dIo(File(TestEnv.resultDir, "sam3d-jobs")), ui, worker, Dispatchers.IO)
        setContent { App(state(o), FakePlatform(file = ply)) }
        waitForIdle()
        onNodeWithTag("obj3d_open_ply").performClick()
        waitUntil(timeoutMillis = 60_000) { o.viewerError != null || (o.viewerOpen && o.frame != null && o.frame!!.width >= 512) }
        assertEquals(null, o.viewerError)
        Thread.sleep(300); waitForIdle()
        assertEquals(OrbitCamera.SAM3D_DISTANCE, o.camera!!.currentDistance, 1e-3f, "SAM 3D framing")
        println("real ply: ${o.bounds?.count} Gaussians, first frame ${o.frame!!.width}x${o.frame!!.height} ${o.frame!!.ms} ms")
        shot("36_real_object_viewer")

        // Turn it about 135 degrees with the mouse (yaw: 180 degrees per view height of drag).
        val built = (o.scene as NativeSplatRenderer.Stats).stats()[1]
        onNodeWithTag("obj3d_canvas").performMouseInput {
            val step = height * 135f / 180f / 6f
            moveTo(center); press()
            for (i in 1..6) moveTo(center + Offset(-step * i, 0f))
            release()
        }
        waitUntil(timeoutMillis = 30_000) { o.frame != null && !o.dragging && o.frame!!.width >= 512 }
        Thread.sleep(300); waitForIdle()
        val st = (o.scene as NativeSplatRenderer.Stats).stats()
        println("real ply: turned to yaw ${o.camera!!.yawDeg}, frames ${o.frames}, last ${o.frame!!.ms} ms, " +
            "sessions built ${st[1]} (was $built), gpu ${st[4]} ms, host ${st[5]} ms")
        assertTrue(st[1] - built <= 1.0, "dragging rebuilt per frame: ${st[1] - built}")   // at most the half-size one
        shot("37_real_object_viewer_turned")
    }

    @Test
    fun autoMakeFromThePhotosCentre() = runDesktopComposeUiTest(1280, 820) {
        assumeTrue("libvai_app not built: ${VaiNative.loadError}", VaiNative.available)
        val ply = File(TestEnv.resultDir, "synthetic-3d-auto.ply").apply { parentFile.mkdirs() }
        SyntheticCloud(n = 2000).writePly(ply)
        val backend = ScriptedObjectTo3d(ply.path)
        val o = Object3dViewModel(backend, NativeSplatRenderer, DesktopObject3dIo(File(TestEnv.resultDir, "sam3d-jobs-auto")), ui, worker, Dispatchers.IO)
        val s = state(o)
        val vm = s.vision
        setContent { App(s, FakePlatform(images = listOf(TestEnv.dogJpg.path))) }

        // No photo yet: one press picks a photo, takes the object in its middle and starts the job.
        onNodeWithTag("obj3d_make").assertTextContains("사진으로 3D 만들기")
        onNodeWithTag("obj3d_make").performClick()
        waitUntil(timeoutMillis = 120_000) { o.running || vm.error != null }
        assertEquals(null, vm.error)
        assertTrue(vm.objectMask() != null, "an object was picked at the centre")
        shot("32_obj3d_auto_running")
        backend.gate.countDown()
        waitUntil(timeoutMillis = 30_000) { !o.running }
    }

    @Test
    fun aBadPhotoSaysSoAndKeepsTheAppUp() = runDesktopComposeUiTest(1280, 820) {
        assumeTrue("libvai_app not built: ${VaiNative.loadError}", VaiNative.available)
        val bad = File(TestEnv.resultDir, "not-an-image.png").apply { parentFile.mkdirs(); writeText("this is not a picture") }
        val backend = ScriptedObjectTo3d(File(TestEnv.resultDir, "none.ply").path)
        val o = Object3dViewModel(backend, NativeSplatRenderer, DesktopObject3dIo(File(TestEnv.resultDir, "sam3d-jobs-bad")), ui, worker, Dispatchers.IO)
        val s = state(o)
        setContent { App(s, FakePlatform(images = listOf(bad.path))) }
        onNodeWithTag("tab_Object3d").performClick()
        onNodeWithTag("obj3d_tab_open").performClick()
        waitUntil(timeoutMillis = 30_000) { o.photoError != null }
        waitForIdle()
        onNodeWithTag("obj3d_tab_error").assertIsDisplayed()
        onNodeWithTag("obj3d_tab_open").assertIsEnabled()
        assertTrue(!o.running)
        shot("35_obj3d_tab_bad_photo")
    }

    @Test
    fun theTabTakesACutoutAtOnce() = runDesktopComposeUiTest(1280, 820) {
        assumeTrue("libvai_app not built: ${VaiNative.loadError}", VaiNative.available)
        // A cutout: the dog photo with only a centre square opaque.
        val src = ImageIO.read(TestEnv.dogJpg)
        val cut = java.awt.image.BufferedImage(src.width, src.height, java.awt.image.BufferedImage.TYPE_INT_ARGB)
        for (y in 0 until src.height) for (x in 0 until src.width) {
            val inside = x in src.width / 4 until 3 * src.width / 4 && y in src.height / 4 until 3 * src.height / 4
            cut.setRGB(x, y, (src.getRGB(x, y) and 0xFFFFFF) or (if (inside) 0xFF shl 24 else 0))
        }
        val png = File(TestEnv.resultDir, "cutout.png").apply { parentFile.mkdirs() }
        ImageIO.write(cut, "png", png)
        val ply = File(TestEnv.resultDir, "synthetic-3d-cut.ply"); SyntheticCloud(n = 2000).writePly(ply)
        val backend = ScriptedObjectTo3d(ply.path)
        val o = Object3dViewModel(backend, NativeSplatRenderer, DesktopObject3dIo(File(TestEnv.resultDir, "sam3d-jobs-cut")), ui, worker, Dispatchers.IO)
        val s = state(o)
        setContent { App(s, FakePlatform(images = listOf(png.path))) }
        onNodeWithTag("tab_Object3d").performClick()
        onNodeWithTag("obj3d_tab_open").performClick()
        waitUntil(timeoutMillis = 30_000) { o.running || o.photoError != null }
        assertEquals(null, o.photoError)
        val m = o.photoMask()!!
        assertEquals(cut.width * cut.height / 4, m.count { it }, "the cutout's alpha is the object")
        waitForIdle()
        shot("34_obj3d_tab_cutout_running")
        backend.gate.countDown()
        waitUntil(timeoutMillis = 60_000) { o.viewerOpen || o.viewerError != null }
        assertEquals(null, o.viewerError)
    }

    @Test
    fun theTabTakesADraggedBox() = runDesktopComposeUiTest(1280, 820) {
        assumeTrue("libvai_app not built: ${VaiNative.loadError}", VaiNative.available)
        val ply = File(TestEnv.resultDir, "synthetic-3d-box.ply").apply { parentFile.mkdirs() }
        SyntheticCloud(n = 2000).writePly(ply)
        val backend = ScriptedObjectTo3d(ply.path)
        val o = Object3dViewModel(backend, NativeSplatRenderer, DesktopObject3dIo(File(TestEnv.resultDir, "sam3d-jobs-box")), ui, worker, Dispatchers.IO)
        val s = state(o)
        setContent { App(s, FakePlatform(images = listOf(TestEnv.dogJpg.path))) }
        onNodeWithTag("tab_Object3d").performClick()
        onNodeWithTag("obj3d_tab_title").assertTextContains("SAM 3D Objects")
        shot("33_obj3d_tab_empty")
        onNodeWithTag("obj3d_tab_open").performClick()
        waitUntil(timeoutMillis = 30_000) { o.photo != null }
        waitForIdle()
        assertTrue(!o.running, "a plain photo waits for a box")
        onNodeWithTag("obj3d_tab_make").assertIsNotEnabled()
        onNodeWithTag("obj3d_tab_photo").performMouseInput {
            moveTo(center - Offset(120f, 120f)); press(); moveTo(center); moveTo(center + Offset(120f, 140f)); release()
        }
        waitForIdle()
        assertTrue(o.box != null, "the drag made a box")
        onNodeWithTag("obj3d_tab_make").assertIsEnabled()
        shot("34_obj3d_tab_box")
        onNodeWithTag("obj3d_tab_make").performClick()
        waitUntil(timeoutMillis = 30_000) { o.running }
        backend.gate.countDown()
        waitUntil(timeoutMillis = 60_000) { o.viewerOpen || o.viewerError != null }
        assertEquals(null, o.viewerError)
    }

    @Test
    fun cardJobAndViewer() = runDesktopComposeUiTest(1280, 820) {
        assumeTrue("libvai_app not built: ${VaiNative.loadError}", VaiNative.available)
        val ply = File(TestEnv.resultDir, "synthetic-3d.ply").apply { parentFile.mkdirs() }
        SyntheticCloud(n = 20000).writePly(ply)
        val backend = ScriptedObjectTo3d(ply.path)
        val o = Object3dViewModel(backend, NativeSplatRenderer, DesktopObject3dIo(File(TestEnv.resultDir, "sam3d-jobs")), ui, worker, Dispatchers.IO)
        val s = state(o)
        val vm = s.vision
        setContent { App(s, FakePlatform(images = listOf(TestEnv.dogJpg.path))) }

        // A photo without a mask: one press would take the object in the middle (see autoMakeFromThePhotosCentre).
        onNodeWithTag("vision_open").performClick()
        waitFor(what = "image") { vm.preview != null && !vm.busy }
        waitForIdle()
        onNodeWithTag("obj3d_backend_label").assertTextContains("임시: PyTorch CPU (느림) · vAi 이식 중")
        onNodeWithTag("obj3d_make").assertIsEnabled()
        onNodeWithTag("vision_prompt").performTextInput("dog")
        onNodeWithTag("vision_run").performClick()
        waitFor(what = "result") { vm.result != null && !vm.busy }
        waitForIdle()
        onNodeWithTag("obj3d_make").assertIsEnabled()
        shot("30_obj3d_card")

        // The job: stage, step, elapsed time, Cancel.
        onNodeWithTag("obj3d_make").performClick()
        waitFor(what = "texture") { o.progress?.stage == ai.vai.app.object3d.Obj3dStage.Texture }
        waitForIdle()
        onNodeWithTag("obj3d_stage").assertTextContains("텍스처 1/2")
        onNodeWithTag("obj3d_cancel").assertIsDisplayed()
        shot("31_obj3d_running")
        val input = File(TestEnv.resultDir, "sam3d-jobs").walkTopDown().first { it.name == "input.png" }
        val png = ImageIO.read(input)
        assertEquals(vm.image!!.width, png.width)
        assertTrue(png.colorModel.hasAlpha(), "the mask is the alpha")

        // Done: the viewer opens on the cloud, drawn by vAi.
        backend.gate.countDown()
        waitUntil(timeoutMillis = 30_000) { o.viewerError != null || (o.viewerOpen && o.frame != null) }
        assertEquals(null, o.viewerError)
        waitUntil(timeoutMillis = 30_000) { o.frame!!.width >= 512 }
        waitForIdle()
        onNodeWithTag("obj3d_viewer").assertIsDisplayed()
        onNodeWithTag("obj3d_info").assertTextContains("Gaussian 20000개", substring = true)
        shot("32_obj3d_viewer")

        val cam0 = o.camera!!
        onNodeWithTag("obj3d_canvas").performMouseInput {
            moveTo(center); press(); moveTo(center + Offset(120f, 40f)); moveTo(center + Offset(240f, 60f)); release()
        }
        waitForIdle()
        assertNotEquals(cam0.yawDeg, o.camera!!.yawDeg, "drag orbits")
        assertTrue(o.camera!!.pitchDeg > cam0.pitchDeg)
        onNodeWithTag("obj3d_canvas").performMouseInput { scroll(-3f) }
        waitForIdle()
        assertTrue(o.camera!!.currentDistance < cam0.currentDistance, "wheel up: nearer")
        onNodeWithTag("obj3d_bg_Checker").performClick()
        waitUntil(timeoutMillis = 30_000) { o.frame != null && !o.dragging && o.background == SplatBackground.Checker }
        Thread.sleep(300); waitForIdle()
        waitForIdle()
        shot("33_obj3d_viewer_turned_checker")
        onNodeWithTag("obj3d_canvas").performMouseInput { doubleClick(center) }
        waitForIdle()
        assertEquals(cam0, o.camera, "double-click: the first view")
        onNodeWithTag("obj3d_close").performClick()
        waitForIdle()
        assertTrue(!o.viewerOpen)
        onNodeWithTag("obj3d_done").assertExists()
        onNodeWithTag("obj3d_view").assertExists()
    }

    /** A fake vai-camera: ready, gradient frames, and a shot written where asked. */
    private class FakeHelper(val status: String) {
        val toApp = PipedOutputStream(); val appReads = PipedInputStream(toApp, 1 shl 20)
        val fromApp = PipedInputStream(1 shl 16); val appWrites = PipedOutputStream(fromApp)
        @Volatile var running = true

        fun frame(k: Int): ByteArray {
            val img = BufferedImage(640, 360, BufferedImage.TYPE_INT_RGB)
            for (y in 0 until 360) for (x in 0 until 640) img.setRGB(x, y, ((x + k * 8) and 255 shl 16) or ((y * 255 / 360) shl 8) or 160)
            return ByteArrayOutputStream().also { ImageIO.write(img, "jpg", it) }.toByteArray()
        }

        fun endpoint(): DesktopCamera.Endpoint {
            Thread {
                runCatching {
                    toApp.write(CameraMessages.encode('S', status.toByteArray())); toApp.flush()
                    if (!status.startsWith("ready")) { toApp.close(); return@Thread }
                    Thread {
                        val r = fromApp.bufferedReader()
                        while (running) {
                            val line = r.readLine() ?: break
                            if (line.startsWith("shot ")) {
                                val path = line.removePrefix("shot ")
                                File(path).writeBytes(frame(0))
                                synchronized(toApp) { toApp.write(CameraMessages.encode('P', path.toByteArray())); toApp.flush() }
                            }
                        }
                    }.apply { isDaemon = true; start() }
                    var k = 0
                    while (running && k < 40) {
                        synchronized(toApp) { toApp.write(CameraMessages.encode('F', frame(k++))); toApp.flush() }
                        Thread.sleep(30)
                    }
                }
            }.apply { isDaemon = true; start() }
            return DesktopCamera.Endpoint(appReads, appWrites) { running = false }
        }
    }

    @Test
    fun cameraMessages() {
        val bytes = CameraMessages.encode('S', "ready 1920x1080".toByteArray()) + CameraMessages.encode('F', byteArrayOf(1, 2, 3))
        val input = java.io.DataInputStream(bytes.inputStream())
        val a = CameraMessages.read(input)!!; val b = CameraMessages.read(input)!!
        assertEquals('S', a.kind); assertEquals("ready 1920x1080", a.text)
        assertEquals('F', b.kind); assertEquals(listOf<Byte>(1, 2, 3), b.payload.toList())
        assertEquals(null, CameraMessages.read(input))
        assertEquals(DesktopCamera.Status.Live("1920x1080"), DesktopCamera.parseStatus("ready 1920x1080"))
        assertEquals(DesktopCamera.Status.Denied, DesktopCamera.parseStatus("denied"))
        assertEquals(DesktopCamera.Status.Failed("busy"), DesktopCamera.parseStatus("error busy"))
    }

    @Test
    fun cameraWindowLiveAndShot() = runDesktopComposeUiTest(960, 720) {
        val helper = FakeHelper("ready 1920x1080")
        val dir = File(TestEnv.resultDir, "camera-test").apply { deleteRecursively(); mkdirs() }
        val camera = DesktopCamera(launch = { helper.endpoint() }, photoDir = dir)
        var taken: String? = null
        setContent {
            val scope = androidx.compose.runtime.rememberCoroutineScope()
            androidx.compose.runtime.LaunchedEffect(Unit) { camera.start { b -> scope.launch { b() } } }
            CameraPanel(camera, onPhoto = { taken = it }, onCancel = {})
        }
        waitFor(what = "frames") { camera.frames >= 3 }
        waitForIdle()
        onNodeWithTag("camera_preview").assertIsDisplayed()
        shot("34_camera_live")
        onNodeWithTag("camera_shutter").performClick()
        waitFor(what = "photo") { taken != null }
        assertTrue(File(taken!!).length() > 0 && File(taken!!).parentFile == dir, "the photo is saved where the app said")
        camera.stop()
    }

    @Test
    fun cameraDenied() = runDesktopComposeUiTest(960, 720) {
        val camera = DesktopCamera(launch = { FakeHelper("denied").endpoint() }, photoDir = File(TestEnv.resultDir, "camera-test"))
        setContent {
            val scope = androidx.compose.runtime.rememberCoroutineScope()
            androidx.compose.runtime.LaunchedEffect(Unit) { camera.start { b -> scope.launch { b() } } }
            CameraPanel(camera, onPhoto = {}, onCancel = {})
        }
        waitFor(what = "denied") { camera.status == DesktopCamera.Status.Denied }
        waitForIdle()
        onNodeWithTag("camera_denied").assertTextContains("시스템 설정", substring = true)
        shot("35_camera_denied")
    }
}
