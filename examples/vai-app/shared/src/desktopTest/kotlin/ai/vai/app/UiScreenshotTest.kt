/*=============================================================================
  Written by   (contributor)
  Test         Desktop UI tests, one per tab, driving the real screens through
               Compose's test API (clicks, text input) with fake engines where
               a model would run, and a screenshot at each step into
               <vai.resultDir>/screenshots/ for the HTML report:
                 Vision       open (picker), concept, run, sliders, toggle,
                              export (files checked), batch on a folder, English
                 VLM / LLM    attach, type, send, the streamed reply
                 Models       cards, delete -> confirmation dialog -> gone
                 Diagnostics  the real libvai_app device rows when it loads
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.ChatViewModel
import ai.vai.app.diag.DesktopDiagnostics
import ai.vai.app.diag.DiagRow
import ai.vai.app.diag.DiagSection
import ai.vai.app.diag.DiagnosticsSource
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.engine.VaiNative
import ai.vai.app.i18n.Lang
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import ai.vai.app.ui.Tab
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.StubSegmentationBackend
import ai.vai.app.vision.VisionMode
import ai.vai.app.vision.VisionViewModel
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

@OptIn(ExperimentalTestApi::class)
class UiScreenshotTest {
    private val ui = TestEnv.uiScope("ui")
    private val worker = TestEnv.workerDispatcher("engine")
    private val backend = StubSegmentationBackend()
    private val provider = ScriptedProvider(reply = "", pieces = 6)
    private val store = FakeStore().apply {
        bytes[ModelCatalog.gemma3_1b.id] = ModelCatalog.gemma3_1b.downloadBytes
        bytes[ModelCatalog.qwen3vl_2b.id] = ModelCatalog.qwen3vl_2b.downloadBytes / 3
    }
    private val diagnostics: DiagnosticsSource =
        if (VaiNative.available) DesktopDiagnostics()
        else DiagnosticsSource { listOf(DiagSection("vAi native", listOf(DiagRow("libvai_app", VaiNative.loadError!!, false)))) }

    private fun state(tab: Tab, lang: Lang = Lang.KO) = AppState(
        vision = VisionViewModel(backend, DesktopVisionIo(), ui, worker),
        vlm = ChatViewModel(Task.VLM, provider, ui, worker),
        llm = ChatViewModel(Task.LLM, provider, ui, worker),
        models = ModelsViewModel(store, ui, Dispatchers.IO),
        diagnostics = DiagnosticsViewModel(diagnostics, ui, worker),
        initialTab = tab, initialLang = lang,
    )

    @Test
    fun visionTab() = runDesktopComposeUiTest(1360, 880) {
        val platform = FakePlatform(images = listOf(TestEnv.dogJpg.path))
        val s = state(Tab.Vision)
        setContent { App(s, platform) }
        onNodeWithTag("vision_stub_badge").assertIsDisplayed()
        shot("01_vision_empty")

        onNodeWithTag("vision_open").performClick()
        waitFor(what = "image") { s.vision.preview != null }
        onNodeWithTag("vision_prompt").performTextInput("dog")
        waitForIdle()
        onNodeWithTag("vision_run").performClick()
        waitFor(what = "result") { s.vision.result != null && !s.vision.busy }
        waitForIdle()
        assertEquals(1, s.vision.runs)
        assertTrue(s.vision.shown.isNotEmpty())
        shot("02_vision_result")

        // Sliders and toggles: host only.
        ui.onUi { s.vision.changeConfidence(0.25f) }
        waitForIdle()
        val first = s.vision.candidates.first().id
        onNodeWithTag("vision_instance_$first").performScrollTo().performClick()
        waitForIdle()
        assertTrue(s.vision.shown.none { it.instance.id == first })
        assertEquals(1, s.vision.runs, "sliders and toggles did not re-run the model")
        shot("03_vision_threshold_toggle")

        onNodeWithTag("vision_export").performScrollTo().performClick()
        waitFor(what = "export") { s.vision.lastExport.size == 2 }
        for (f in s.vision.lastExport) assertTrue(File(f).length() > 0, f)

        // Batch on a folder of the repo's sample images.
        val folder = File(TestEnv.resultDir, "batch-input").apply { mkdirs() }
        for (src in listOf(TestEnv.dogJpg, TestEnv.camHigh, File(TestEnv.repoRoot, "data/images/cam_left_wrist.jpg")))
            src.copyTo(File(folder, src.name), overwrite = true)
        platform.folder = folder.path
        onNodeWithTag("vision_open_folder").performScrollTo().performClick()
        waitFor(what = "folder") { s.vision.mode == VisionMode.Batch && s.vision.batch.size == 3 }
        waitForIdle()
        onNodeWithTag("vision_batch_run").performScrollTo().performClick()
        waitFor(what = "batch") { s.vision.batchDone == 3 && !s.vision.busy }
        shot("04_vision_batch")

        s.lang = Lang.EN
        s.vision.openBatchItem(0)
        waitFor(what = "reopen") { s.vision.mode == VisionMode.Single }
        shot("05_vision_english")
    }

    @Test
    fun vlmTab() = runDesktopComposeUiTest(1360, 880) {
        provider.reply = "사진에는 잔디 위에 앉아 있는 개 한 마리가 있습니다. A dog sits on the grass."
        val platform = FakePlatform(images = listOf(TestEnv.dogJpg.path))
        val s = state(Tab.Vlm)
        setContent { App(s, platform) }
        shot("06_vlm_empty")
        onNodeWithTag("chat_attach").performClick()
        waitForIdle()
        assertEquals(listOf(TestEnv.dogJpg.path), s.vlm.attachments.toList())
        onNodeWithTag("chat_input").performTextInput("이 사진을 한 문장으로 설명해 줘.")
        onNodeWithTag("chat_send").performClick()
        waitFor(what = "reply") { s.vlm.messages.size == 2 && !s.vlm.generating }
        waitForIdle()
        assertEquals(provider.reply, s.vlm.messages[1].text)
        assertEquals(listOf(TestEnv.dogJpg.path), provider.engines.last().turns.single().second)
        shot("07_vlm_reply")
    }

    @Test
    fun llmTab() = runDesktopComposeUiTest(1360, 880) {
        provider.reply = "The capital of France is Paris. 프랑스의 수도는 파리입니다."
        val s = state(Tab.Llm)
        setContent { App(s, FakePlatform()) }
        onNodeWithTag("chat_input").performTextInput("What is the capital of France?")
        onNodeWithTag("chat_send").performClick()
        waitFor(what = "reply") { s.llm.messages.size == 2 && !s.llm.generating }
        onNodeWithTag("chat_input").performTextInput("한국어로도 말해 줘.")
        onNodeWithTag("chat_send").performClick()
        waitFor(what = "second reply") { s.llm.messages.size == 4 && !s.llm.generating }
        waitForIdle()
        onNodeWithTag("chat_ready").assertIsDisplayed()
        shot("08_llm_chat")
        onNodeWithTag("chat_new").performClick()
        waitFor(what = "cleared and reset") { s.llm.messages.isEmpty() && provider.engines.last().resets == 1 }
    }

    @Test
    fun modelsTab() = runDesktopComposeUiTest(1360, 1400) {
        val s = state(Tab.Models)
        setContent { App(s, FakePlatform()) }
        waitFor(what = "states") { s.models.states.size == ModelCatalog.all.size }
        waitForIdle()
        // The two dropdowns: category LLM, then Gemma 3 1B (one compact card for it).
        onNodeWithTag("models_category").performClick()
        onNodeWithTag("models_category_LLM").performClick()
        waitForIdle()
        onNodeWithTag("models_pick_picker").performClick()
        onNodeWithTag("models_pick_gemma3-1b").performClick()
        waitForIdle()
        onNodeWithTag("model_card_gemma3-1b").assertIsDisplayed()
        onNodeWithTag("model_gated_gemma3-1b").assertIsDisplayed()
        shot("09_models")
        onNodeWithTag("model_details_gemma3-1b").performClick()
        waitForIdle()
        shot("09b_models_details")
        onNodeWithTag("models_category").performClick()
        onNodeWithTag("models_category_VLA").performClick()
        waitForIdle()
        onNodeWithTag("model_pending_vla-adapter").assertIsDisplayed()
        shot("09c_models_vla")
        onNodeWithTag("models_category").performClick()
        onNodeWithTag("models_category_LLM").performClick()
        waitForIdle()
        onNodeWithTag("models_pick_picker").performClick()
        onNodeWithTag("models_pick_gemma3-1b").performClick()
        waitForIdle()
        onNodeWithTag("models_delete_gemma3-1b").performScrollTo().performClick()
        waitForIdle()
        onNodeWithTag("models_delete_confirm").assertIsDisplayed()
        shot("10_models_delete_confirm")
        onNodeWithTag("models_delete_confirm").performClick()
        waitFor(what = "deleted") { store.deleted == listOf("gemma3-1b") }
    }

    @Test
    fun diagnosticsTab() = runDesktopComposeUiTest(1360, 1400) {
        val s = state(Tab.Diagnostics)
        setContent { App(s, FakePlatform()) }
        waitFor(timeoutMs = 60_000, what = "diagnostics") { s.diagnostics.sections.isNotEmpty() && !s.diagnostics.loading }
        waitForIdle()
        if (VaiNative.available) onNodeWithText("Vulkan").assertIsDisplayed()
        shot("11_diagnostics")
    }
}

/** Runs [block] on the scope's thread and waits for it. */
internal fun <T> kotlinx.coroutines.CoroutineScope.onUi(block: () -> T): T {
    val q = java.util.concurrent.SynchronousQueue<Any?>()
    launch { q.put(block()) }
    @Suppress("UNCHECKED_CAST")
    return q.take() as T
}
