/*=============================================================================
  Written by   (contributor)
  Test         The whole desktop pipeline once, for real: the app's screen
               with SAM 3.1 on vAi (the installed model) finds the object by
               text, "3D로 만들기" runs SAM 3D Objects (on vAi via
               sam3d-objects-run when built, else the PyTorch CPU reference;
               -Pvai.sam3dBackend=reference forces the latter),
               and the viewer draws the result with vAi's splat renderer.
               Off unless asked:

    ./gradlew :shared:desktopTest --tests '*Sam3dEndToEndTest*' \
        -Pvai.sam3dE2e=IMAGE [-Pvai.sam3dPrompt=dog] \
        -Pvai.sam3d.dinov2=DIR -Pvai.sam3d.official=DIR [-Pvai.sam3d.steps=25] \
        -Pvai.resultDir=OUT

  OUT/screenshots/40_* - 42_*, OUT/sam3d-jobs/<job>/ (input.png, object.ply,
  result.json, job.log) and OUT/e2e-turn.gif.
=============================================================================*/

package ai.vai.app

import ai.vai.app.desktop.DesktopPaths
import ai.vai.app.diag.DiagnosticsSource
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.chat.ChatViewModel
import ai.vai.app.i18n.Lang
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import ai.vai.app.object3d.DesktopObject3dIo
import ai.vai.app.object3d.NativeSplatRenderer
import ai.vai.app.object3d.Object3dViewModel
import ai.vai.app.object3d.ReferenceHarnessBackend
import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import ai.vai.app.ui.Tab
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.NativeSam3Backend
import ai.vai.app.vision.VisionViewModel
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performMouseInput
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import kotlinx.coroutines.Dispatchers
import org.junit.Assume.assumeTrue
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue
import kotlin.time.Duration.Companion.minutes

@OptIn(ExperimentalTestApi::class)
class Sam3dEndToEndTest {
    @Test
    fun photoToObjectToViewer() {
        val image = System.getProperty("vai.sam3dE2e")?.takeIf { it.isNotBlank() }
        assumeTrue("-Pvai.sam3dE2e=IMAGE", image != null)
        val prompt = System.getProperty("vai.sam3dPrompt")?.takeIf { it.isNotBlank() } ?: "dog"
        val out = TestEnv.resultDir
        val ui = TestEnv.uiScope("ui-e2e")
        val worker = TestEnv.workerDispatcher("engine-e2e")
        val store = FileModelStore(DesktopPaths.models)
        // vAi (sam3d-objects-run) when built, unless -Pvai.sam3dBackend=reference.
        val backend: ai.vai.app.object3d.ObjectTo3d = ai.vai.app.object3d.VaiSam3dBackend(out)
            .takeIf { it.installed && System.getProperty("vai.sam3dBackend") != "reference" } ?: ReferenceHarnessBackend(out)
        assertNull(backend.unavailableReason)
        val o = Object3dViewModel(backend, NativeSplatRenderer, DesktopObject3dIo(File(out, "sam3d-jobs")), ui, worker, Dispatchers.IO)
        val s = AppState(
            vision = VisionViewModel(NativeSam3Backend(store.dir(ModelCatalog.sam3)), DesktopVisionIo(), ui, worker),
            vlm = ChatViewModel(Task.VLM, ScriptedProvider(reply = "", pieces = 1), ui, worker),
            llm = ChatViewModel(Task.LLM, ScriptedProvider(reply = "", pieces = 1), ui, worker),
            models = ModelsViewModel(store, ui, Dispatchers.IO),
            diagnostics = DiagnosticsViewModel(DiagnosticsSource { emptyList() }, ui, worker),
            object3d = o,
            initialTab = Tab.Vision, initialLang = Lang.KO,
        )
        val vm = s.vision
        runDesktopComposeUiTest(1280, 820, testTimeout = 150.minutes) {
            setContent { App(s, FakePlatform(images = listOf(image!!), export = out.path)) }
            if (prompt == "box") {
                // The 3D tab alone (no SAM 3.1): open the photo, drag a box over its middle 80 %, Make 3D.
                onNodeWithTag("tab_Object3d").performClick()
                onNodeWithTag("obj3d_tab_open").performClick()
                waitFor(120_000, "photo") { o.photo != null || o.photoError != null }
                assertNull(o.photoError)
                waitForIdle()
                onNodeWithTag("obj3d_tab_photo").performMouseInput {
                    moveTo(Offset(width * 0.5f, height * 0.5f)); press()
                    moveTo(Offset(width * 0.5f - 10f, height * 0.5f - 10f)); moveTo(Offset(width * 0.2f, height * 0.08f))
                    moveTo(Offset(width * 0.21f, height * 0.09f)); release()
                }
                waitForIdle()
                // Then the other corner: a fresh drag from the top-left corner to the bottom-right.
                val img = o.photo!!.image
                runOnIdle { o.box = ai.vai.app.vision.Box(img.width * 0.1f, img.height * 0.1f, img.width * 0.9f, img.height * 0.98f) }
                waitForIdle()
                shot("40_e2e_segmented")
                onNodeWithTag("obj3d_tab_make").performClick()
            } else {
                // The 3D tab with SAM 3.1: load it, find the object by text, Make 3D with its masks.
                onNodeWithTag("tab_Object3d").performClick()
                onNodeWithTag("obj3d_pick_Sam").performClick()
                onNodeWithTag("obj3d_tab_open").performClick()
                waitFor(120_000, "photo") { (o.photo != null && vm.preview != null) || o.photoError != null }
                assertNull(o.photoError)
                waitForIdle()
                onNodeWithTag("vision_load").performClick()
                waitFor(600_000, "SAM 3.1 load") { vm.modelLoaded }
                waitForIdle()
                onNodeWithTag("vision_prompt").performTextInput(prompt)
                waitFor(300_000, "encode") { !vm.busy }
                onNodeWithTag("vision_run").performClick()
                waitFor(300_000, "segment") { !vm.busy && vm.objectMask() != null }
                waitForIdle()
                // The best mask only: the 3D object is one thing.
                val best = vm.candidates.maxBy { it.score }
                runOnIdle { vm.candidates.filter { it.id != best.id }.forEach { vm.toggle(it.id) } }
                waitForIdle()
                shot("40_e2e_segmented")
                val samArea = vm.objectMask()!!.area
                println("SAM 3.1 '$prompt': ${vm.candidates.size} masks, kept ${best.label} ${best.score}, $samArea px")
                assertTrue(!o.running, "nothing started before Make")
                onNodeWithTag("obj3d_tab_make").performClick()
                // The job's alpha is SAM 3.1's mask.
                waitFor(60_000, "job input") { File(out, "sam3d-jobs").walkTopDown().any { it.name == "input.png" && it.length() > 0 } }
                Thread.sleep(500)
                val png = javax.imageio.ImageIO.read(File(out, "sam3d-jobs").walkTopDown().first { it.name == "input.png" })
                var alpha = 0
                for (y in 0 until png.height) for (x in 0 until png.width) if ((png.getRGB(x, y) ushr 24) >= 128) alpha++
                assertEquals(samArea, alpha, "the job's alpha is SAM 3.1's mask")
            }
            val t0 = System.currentTimeMillis()
            var lastStage = ""
            var runningShot = false
            waitFor(140 * 60_000L, "SAM 3D") {
                val p = o.progress
                val now = "${p?.stage} ${p?.step}/${p?.total}"
                if (now != lastStage) { lastStage = now; println("e2e ${(System.currentTimeMillis() - t0) / 1000}s: $now") }
                if (!runningShot && p?.stage == ai.vai.app.object3d.Obj3dStage.Texture) { runningShot = true; runCatching { shot("41_e2e_running") } }
                o.phase != Object3dViewModel.Phase.Running
            }
            assertEquals(Object3dViewModel.Phase.Done, o.phase, o.error)
            println("e2e: ${o.result}")
            waitUntil(timeoutMillis = 60_000) { o.viewerError != null || (o.viewerOpen && o.frame != null && o.frame!!.width >= 512) }
            assertNull(o.viewerError)
            Thread.sleep(500); waitForIdle()
            shot("42_e2e_viewer")
            onNodeWithTag("obj3d_canvas").performMouseInput {
                moveTo(center); press(); moveTo(center + Offset(150f, 30f)); moveTo(center + Offset(300f, 50f)); release()
            }
            Thread.sleep(800); waitForIdle()
            shot("43_e2e_viewer_turned")
            o.saveTurnGif(File(out, "e2e-turn.gif").path)?.let { j -> waitFor(120_000, "gif") { !j.isActive } }
        }
    }
}
