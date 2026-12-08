/*=============================================================================
  Written by   (contributor)
  Test         SAM 3.1 click mode in the real Vision tab (real weights, GPU):
               dog.jpg opened, Click mode, then four cases placed with the
               tool selector and the mouse on the image (+ / − point tool
               then a tap, box tool then a drag): nose point, blanket
               point, box around the dog, nose + a negative paw. Each: a
               screenshot, and the best mask at image size (PNG, 0 / 255)
               with its IoU and time, so
               tools/sam3_click_compare.py can hold it against demo-sam3.
               Runs only with -Pvai.click=OUT_DIR.
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.ChatViewModel
import ai.vai.app.desktop.DesktopPaths
import ai.vai.app.diag.DesktopDiagnostics
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.engine.NativeTextEngineProvider
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import ai.vai.app.ui.Tab
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.Fit
import ai.vai.app.vision.NativeSam3Backend
import ai.vai.app.vision.PostProcess
import ai.vai.app.vision.VisionViewModel
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.MouseButton
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performMouseInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.junit.Assume.assumeTrue
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertNull
import kotlin.time.Duration.Companion.minutes

class Sam3ClickUiTest {
    private val outDir = System.getProperty("vai.click")?.let(::File)

    /** A case: points (x, y, positive) and a box, in dog.jpg's pixels. */
    private class Case(val name: String, val points: List<Triple<Float, Float, Boolean>>, val box: FloatArray? = null)

    private val cases = listOf(
        Case("nose", listOf(Triple(320f, 267f, true))),
        Case("blanket", listOf(Triple(560f, 520f, true))),
        Case("box_dog", emptyList(), floatArrayOf(140f, 30f, 505f, 635f)),
        Case("nose_neg_paw", listOf(Triple(320f, 267f, true), Triple(200f, 586f, false))),
    )

    @OptIn(ExperimentalTestApi::class)
    @Test
    fun clicksOnDog() {
        assumeTrue("click UI run off (-Pvai.click=DIR)", outDir != null)
        val out = outDir!!.apply { mkdirs() }
        val store = FileModelStore(DesktopPaths.models)
        val ui = TestEnv.uiScope("ui-click")
        val worker = TestEnv.workerDispatcher("engine-click")
        val backend = NativeSam3Backend(store.dir(ModelCatalog.sam3))
        val io = DesktopVisionIo()
        val vm = VisionViewModel(backend, io, ui, worker)
        val provider = NativeTextEngineProvider(store)
        val s = AppState(
            vision = vm,
            vlm = ChatViewModel(Task.VLM, provider, ui, worker),
            llm = ChatViewModel(Task.LLM, provider, ui, worker),
            models = ModelsViewModel(store, ui, Dispatchers.IO),
            diagnostics = DiagnosticsViewModel(DesktopDiagnostics(), ui, worker),
            initialTab = Tab.Vision,
        )
        val report = ArrayList<kotlinx.serialization.json.JsonObject>()
        try {
            runDesktopComposeUiTest(1280, 900, testTimeout = 20.minutes) {
                val platform = FakePlatform(images = listOf(TestEnv.dogJpg.path))
                setContent { App(s, platform) }
                onNodeWithTag("vision_load").performClick()
                waitFor(300_000, "SAM 3.1 loaded") { vm.modelLoaded && !vm.busy }
                onNodeWithTag("vision_open").performClick()
                waitFor(300_000, "dog encoded") { vm.image != null && !vm.busy }
                assertNull(vm.error)
                val img = vm.image!!
                io.writeOverlayPng(File(out, "dog.png").path, img.argb, img.width, img.height, emptyList())
                onNodeWithTag("vision_input_Click").performClick()
                waitForIdle()

                val canvas = onNodeWithTag("vision_click_canvas")
                val size = canvas.fetchSemanticsNode().size
                val preview = vm.preview!!
                fun view(x: Float, y: Float): Offset {
                    val fit = Fit.of(preview.width, preview.height, size.width.toFloat(), size.height.toFloat())
                    val k = preview.width.toFloat() / img.width
                    val b = fit.toView(ai.vai.app.vision.Box(x * k, y * k, x * k, y * k))
                    return Offset(b.x0, b.y0)
                }

                for (c in cases) {
                    if (vm.points.isNotEmpty() || vm.clickBox != null || vm.kept.isNotEmpty()) {
                        onNodeWithTag("vision_click_clear").performClick()
                        waitForIdle()
                    }
                    val before = vm.clickRuns
                    var expected = 0
                    c.box?.let { b ->
                        onNodeWithTag("vision_tool_Box").performClick()
                        waitForIdle()
                        canvas.performMouseInput {
                            moveTo(view(b[0], b[1])); press(MouseButton.Primary)
                            moveTo(view((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)); moveTo(view(b[2], b[3]))
                            release(MouseButton.Primary)
                        }
                        expected++
                        waitFor(120_000, "${c.name}: box") { vm.clickRuns >= before + expected && !vm.clicking }
                    }
                    for ((x, y, positive) in c.points) {
                        // The tool selector: + point or − point, then a plain tap.
                        onNodeWithTag(if (positive) "vision_tool_Positive" else "vision_tool_Negative").performClick()
                        waitForIdle()
                        canvas.performMouseInput { moveTo(view(x, y)); press(MouseButton.Primary); release(MouseButton.Primary) }
                        expected++
                        waitFor(120_000, "${c.name}: point") { vm.clickRuns >= before + expected && !vm.clicking }
                    }
                    assertNull(vm.error, c.name)
                    waitForIdle()
                    shot("click_${c.name}").copyTo(File(out, "click_${c.name}.png"), overwrite = true)
                    val r = vm.clickResult!!
                    val k = vm.candidate
                    val m = PostProcess.binarize(r.mask(k), img.width, img.height, 0.5f)
                    val bi = BufferedImage(img.width, img.height, BufferedImage.TYPE_BYTE_GRAY)
                    for (y in 0 until img.height) for (x in 0 until img.width) bi.raster.setSample(x, y, 0, if (m[x, y]) 255 else 0)
                    ImageIO.write(bi, "png", File(out, "app_${c.name}_mask.png"))
                    report += buildJsonObject {
                        put("case", c.name)
                        put("points", JsonArray(vm.points.map { p -> JsonArray(listOf(JsonPrimitive(p.x), JsonPrimitive(p.y), JsonPrimitive(if (p.positive) 1 else 0))) }))
                        vm.clickBox?.let { b -> put("box", JsonArray(listOf(b.x0, b.y0, b.x1, b.y1).map { JsonPrimitive(it) })) }
                        put("candidates", r.iou.size); put("candidate", k); put("iou", r.iou[k])
                        put("ms", r.millis); put("calls", vm.clickRuns - before)
                        put("pixels", (0 until img.width * img.height).count { m.bits[it] })
                    }
                    File(out, "app-clicks.json").writeText(JsonArray(report).toString())
                }
            }
        } finally {
            VaiNative.stop(true)
            runBlocking(worker) { backend.close() }
            worker.close()
        }
    }
}
