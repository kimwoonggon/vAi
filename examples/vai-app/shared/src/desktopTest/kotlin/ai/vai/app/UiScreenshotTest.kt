/*=============================================================================
  Written by   (contributor)
  Test         Desktop UI tests, one per tab, driving the real screens through
               Compose's test API (clicks, text input) with fake engines where
               a model would run, and a screenshot at each step into
               <vai.resultDir>/screenshots/ for the HTML report:
                 Vision       open (picker), concept, run, sliders, toggle,
                              export (files checked), batch on a folder, English;
                              on a phone: empty photo + sheet, + / − / box tools,
                              Text mode's + / − example boxes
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
import androidx.compose.ui.test.performTouchInput
import androidx.compose.ui.test.assertContentDescriptionEquals
import androidx.compose.ui.test.click
import androidx.compose.ui.test.longClick
import androidx.compose.ui.test.swipe
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.test.onAllNodesWithTag
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.runDesktopComposeUiTest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import androidx.compose.ui.unit.dp
import kotlin.test.assertNotNull
import kotlin.test.assertNull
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

    private fun state(tab: Tab, lang: Lang = Lang.KO, asr: ai.vai.app.asr.AsrEngineProvider? = null,
                      vision: ai.vai.app.vision.SegmentationBackend = backend) = AppState(
        vision = VisionViewModel(vision, DesktopVisionIo(), ui, worker),
        vlm = ChatViewModel(Task.VLM, provider, ui, worker),
        llm = ChatViewModel(Task.LLM, provider, ui, worker),
        models = ModelsViewModel(store, ui, Dispatchers.IO),
        diagnostics = DiagnosticsViewModel(diagnostics, ui, worker),
        asr = ai.vai.app.asr.AsrViewModel(asr ?: ai.vai.app.asr.CatalogAsrProvider(store), ai.vai.app.asr.NoAudioInput, ui, worker,
            readAudio = { speechLike() }),
        initialTab = tab, initialLang = lang,
    )

    /** 0.5 s quiet, 1.6 s loud tone, 1 s quiet, 1.2 s tone, 1 s quiet: two "sentences" to the energy VAD. */
    private fun speechLike(): FloatArray {
        val r = ai.vai.app.asr.ASR_SAMPLE_RATE
        fun tone(s: Double) = FloatArray((s * r).toInt()) { (0.3 * kotlin.math.sin(2 * Math.PI * 300 * it / r)).toFloat() }
        fun quiet(s: Double) = FloatArray((s * r).toInt())
        return quiet(0.5) + tone(1.6) + quiet(1.0) + tone(1.2) + quiet(1.0)
    }

    @Test
    fun asrTab() = runDesktopComposeUiTest(412, 860) {
        // A user build without the engines: "not installed", the mic disabled, never fake text.
        val pending = state(Tab.Asr)
        setContent { App(pending, FakePlatform()) }
        waitForIdle()
        onNodeWithTag("asr_not_installed").assertIsDisplayed()
        onNodeWithTag("asr_mic").assertIsNotEnabled()
        shot("12_asr_not_installed")
    }

    @Test
    fun asrTabWithTheStub() = runDesktopComposeUiTest(412, 860) {
        val engine = ai.vai.app.asr.StubAsr(tokenDelayMs = 20, sleep = { Thread.sleep(it) })
        val s = state(Tab.Asr, asr = ai.vai.app.asr.StubAsrProvider(asr = { engine }))
        setContent { App(s, FakePlatform()) }
        onNodeWithTag("asr_stub_badge").assertIsDisplayed()
        onNodeWithTag("asr_empty").assertIsDisplayed()
        s.asr!!.transcribeFile("speech.wav", paced = true)
        waitFor(what = "partial") { s.asr!!.partial != null }
        waitForIdle()
        shot("12b_asr_partial")
        waitFor(what = "two final lines") { s.asr!!.lines.size == 2 && !s.asr!!.recording }
        waitForIdle()
        onNodeWithTag("asr_line_1").assertIsDisplayed()
        assertTrue(onAllNodesWithTag("asr_stats").fetchSemanticsNodes().size == 2)
        shot("12c_asr_final")
        onNodeWithTag("asr_settings_toggle").performClick()
        waitForIdle()
        onNodeWithTag("asr_lang_ko").performClick()
        onNodeWithTag("asr_silence_400").performClick()
        waitForIdle()
        shot("12d_asr_settings")
        assertEquals("ko", s.asr!!.language); assertEquals(400, s.asr!!.silenceMs)
    }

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
        onNodeWithTag("vision_batch_run").performClick()
        waitFor(what = "batch") { s.vision.batchDone == 3 && !s.vision.busy }
        shot("04_vision_batch")

        s.lang = Lang.EN
        s.vision.openBatchItem(0)
        waitFor(what = "reopen") { s.vision.mode == VisionMode.Single }
        shot("05_vision_english")
    }

    /** The Vision tab on a phone-sized window: empty, the add sheet, Text, Click with + / − points, a box, thresholds. */
    @Test
    fun visionPhone() = runDesktopComposeUiTest(390, 844) {
        val files = FakePlatform(images = listOf(TestEnv.dogJpg.path))
        val platform = object : ai.vai.app.ui.PlatformUi by files { override val canCapture = true }
        val s = state(Tab.Vision)
        val vm = s.vision
        setContent { App(s, platform) }
        onNodeWithTag("vision_empty").assertIsDisplayed()
        onNodeWithTag("vision_camera").assertIsDisplayed()
        shot("13_vision_phone_empty")

        // The empty photo is tappable: Photos / Camera / batch in a sheet.
        onNodeWithTag("vision_empty").performClick()
        waitForIdle()
        onNodeWithTag("vision_sheet_camera").assertExists()
        shot("14_vision_phone_add_sheet")
        onNodeWithTag("vision_sheet_library").performClick()
        waitFor(what = "image") { vm.preview != null && !vm.busy }
        waitForIdle()

        // Text: the concept, Segment; the example boxes are there but disabled.
        onNodeWithTag("vision_exemplar_pos").assertIsNotEnabled()
        onNodeWithTag("vision_prompt").performTextInput("dog")
        onNodeWithTag("vision_run").performClick()
        waitFor(what = "result") { vm.result != null && !vm.busy }
        waitForIdle()
        shot("15_vision_phone_text")

        // Click: + point by a tap, − point with the − tool, a long-press is always −.
        onNodeWithTag("vision_input_Click").performClick()
        waitForIdle()
        val canvas = onNodeWithTag("vision_click_canvas")
        canvas.performTouchInput { click(Offset(width * 0.48f, height * 0.40f)) }
        waitFor(what = "+ point") { vm.points.size == 1 && !vm.clicking }
        onNodeWithTag("vision_tool_Negative").performClick()
        waitForIdle()
        canvas.performTouchInput { click(Offset(width * 0.20f, height * 0.62f)) }
        waitFor(what = "- point") { vm.points.size == 2 && !vm.clicking }
        onNodeWithTag("vision_tool_Positive").performClick()
        waitForIdle()
        canvas.performTouchInput { click(Offset(width * 0.52f, height * 0.72f)) }
        waitFor(what = "2nd + point") { vm.points.size == 3 && !vm.clicking }
        assertEquals(listOf(true, false, true), vm.points.map { it.positive })
        waitForIdle()
        shot("16_vision_phone_click")
        canvas.performTouchInput { longClick(Offset(width * 0.80f, height * 0.30f)) }
        waitFor(what = "long-press") { vm.points.size == 4 && !vm.clicking }
        assertEquals(false, vm.points.last().positive, "a long-press is a - point with any tool")
        onNodeWithTag("vision_click_undo").performClick()
        waitFor(what = "undo") { vm.points.size == 3 && !vm.clicking }

        // Click mode is points only: no box tool, and a drag places nothing.
        onNodeWithTag("vision_tool_Box").assertDoesNotExist()
        canvas.performTouchInput { swipe(Offset(width * 0.25f, height * 0.10f), Offset(width * 0.75f, height * 0.90f), 300) }
        waitForIdle()
        assertEquals(3, vm.points.size); assertNull(vm.clickBox)
        // The photo's ✕ in Click mode: a tap just left of its target is still a point.
        onNodeWithTag("vision_photo_close").assertIsDisplayed()
        canvas.performTouchInput { click(Offset(width - 52.dp.toPx(), 24.dp.toPx())) }
        waitFor(what = "point by the close button") { vm.points.size == 4 && !vm.clicking }
        assertNotNull(vm.preview)
        onNodeWithTag("vision_click_undo").performClick()
        waitFor(what = "undo") { vm.points.size == 3 && !vm.clicking }
        waitForIdle()
        shot("17_vision_phone_click_tools")

        // ✕ clears, as one step: the snackbar brings everything back.
        mainClock.autoAdvance = false
        onNodeWithTag("vision_click_clear").performClick()
        mainClock.advanceTimeBy(500)
        assertTrue(vm.points.isEmpty())
        onNodeWithText("지웠어요").assertIsDisplayed()
        shot("17b_vision_phone_cleared")
        onNodeWithText("되돌리기").performClick()
        mainClock.advanceTimeBy(500)
        mainClock.autoAdvance = true
        waitForIdle()
        assertEquals(3, vm.points.size)

        // 보기: the masks only (no markers, labels, timing); a tap places nothing; the chip leaves it.
        onNodeWithTag("vision_view_toggle").performClick()
        waitForIdle()
        onNodeWithTag("vision_view_chip").assertIsDisplayed()
        onNodeWithTag("vision_photo_close").assertIsDisplayed()
        onNodeWithTag("vision_timings").assertDoesNotExist()
        onNodeWithTag("vision_view_canvas").performTouchInput { click(Offset(width * 0.5f, height * 0.5f)) }
        waitForIdle()
        assertEquals(3, vm.points.size, "view mode: a tap places nothing")
        shot("17c_vision_phone_click_view")
        onNodeWithTag("vision_view_chip").performClick()
        waitForIdle()
        onNodeWithTag("vision_click_canvas").assertExists()
        onNodeWithTag("vision_timings").assertIsDisplayed()

        // Thresholds: folded; open, +0.05.
        onNodeWithTag("vision_thresholds_toggle").performScrollTo().performClick()
        waitForIdle()
        onNodeWithTag("vision_confidence_up").performScrollTo().performClick()
        waitForIdle()
        assertEquals(0.55f, vm.confidence, 0.001f)
        shot("18_vision_phone_thresholds")

        // Change photo: the sheet with Close.
        onNodeWithTag("vision_change_photo").performClick()
        waitForIdle()
        onNodeWithTag("vision_close_image").assertExists()
        shot("19_vision_phone_change_sheet")
        mainClock.autoAdvance = false
        onNodeWithTag("vision_close_image").performClick()
        mainClock.advanceTimeBy(800)
        assertNull(vm.preview)
        onNodeWithText("사진을 닫았어요").assertIsDisplayed()
        shot("19b_vision_phone_closed")
        onNodeWithText("되돌리기").performClick()
        mainClock.advanceTimeBy(500)
        mainClock.autoAdvance = true
        waitFor(what = "restored") { vm.preview != null && !vm.busy }
        assertEquals(3, vm.points.size, "the photo came back with its points")

        // Closed again: 최근 in the add sheet brings it back with its results.
        onNodeWithTag("vision_change_photo").performClick()
        waitForIdle()
        onNodeWithTag("vision_close_image").performClick()
        waitFor(what = "closed") { vm.preview == null }
        waitForIdle()
        onNodeWithTag("vision_empty").performClick()
        waitForIdle()
        onNodeWithTag("vision_recent_0").assertExists()
        onNodeWithText("클릭 3개").assertExists()
        shot("19c_vision_phone_recent")
        onNodeWithTag("vision_recent_0").performClick()
        waitFor(what = "recent") { vm.preview != null && !vm.busy }
        assertEquals(3, vm.points.size)
    }

    /** Text mode with example boxes on a phone: a + and a − box by drag, select and delete, boxes alone, then with text. */
    @Test
    fun visionPhoneExemplars() = runDesktopComposeUiTest(390, 844) {
        val exemplars = RecordingExemplarBackend()
        val s = state(Tab.Vision, vision = exemplars)
        val vm = s.vision
        setContent { App(s, FakePlatform(images = listOf(TestEnv.dogJpg.path))) }
        onNodeWithTag("vision_open").performClick()
        waitFor(what = "image") { vm.preview != null && !vm.busy }
        waitForIdle()
        onNodeWithTag("vision_exemplar_pos").assertIsEnabled()
        onNodeWithTag("vision_run").assertIsNotEnabled()
        onNodeWithTag("vision_exemplar_hint").assertIsDisplayed()
        assertTrue(vm.exemplarPositive, "+ box is the tool at first")
        val canvas = onNodeWithTag("vision_box_canvas")
        // A sliver (under 16 dp across) is not a box.
        canvas.performTouchInput { swipe(Offset(width * 0.50f, height * 0.20f), Offset(width * 0.50f + 6f, height * 0.80f), 200) }
        waitForIdle()
        assertTrue(vm.exemplars.isEmpty(), "a sliver is dropped")
        canvas.performTouchInput { swipe(Offset(width * 0.30f, height * 0.08f), Offset(width * 0.70f, height * 0.95f), 300) }
        waitForIdle()
        onNodeWithTag("vision_exemplar_neg").performClick()
        waitForIdle()
        canvas.performTouchInput { swipe(Offset(width * 0.03f, height * 0.50f), Offset(width * 0.26f, height * 0.72f), 300) }
        waitForIdle()
        assertEquals(listOf(true, false), vm.exemplars.map { it.positive })
        val img = vm.image!!
        for (e in vm.exemplars) assertTrue(e.box.x0 >= 0f && e.box.x1 <= img.width && e.box.y0 >= 0f && e.box.y1 <= img.height, "image pixels: ${e.box}")
        shot("20_vision_phone_exemplars")

        // Tap a box: its ✕ shows on the corner; the ✕ deletes it, the snackbar brings it back.
        canvas.performTouchInput { swipe(Offset(width * 0.75f, height * 0.10f), Offset(width * 0.95f, height * 0.30f), 300) }
        waitForIdle()
        assertEquals(3, vm.exemplars.size)
        canvas.performTouchInput { click(Offset(width * 0.85f, height * 0.20f)) }
        waitForIdle()
        assertEquals(2, vm.selectedExemplar)
        shot("21_vision_phone_exemplar_selected")
        mainClock.autoAdvance = false
        onNodeWithTag("vision_exemplar_delete").performClick()
        mainClock.advanceTimeBy(500)
        assertEquals(2, vm.exemplars.size)
        onNodeWithText("박스를 지웠어요").assertIsDisplayed()
        shot("21b_vision_phone_exemplar_removed")
        onNodeWithText("되돌리기").performClick()
        mainClock.advanceTimeBy(500)
        mainClock.autoAdvance = true
        waitForIdle()
        assertEquals(3, vm.exemplars.size, "restored")
        // ↶: the last box goes again; Back logic: the next one.
        onNodeWithTag("vision_exemplar_undo").performClick()
        waitForIdle()
        assertEquals(2, vm.exemplars.size)
        // A tap off every box lets the selection go.
        canvas.performTouchInput { click(Offset(width * 0.50f, height * 0.04f)) }
        waitForIdle()

        // Boxes alone run (no text), then text + boxes.
        onNodeWithTag("vision_run").performClick()
        waitFor(what = "boxes-only result") { vm.result != null && !vm.busy }
        assertEquals("" to vm.exemplars.toList(), exemplars.calls.last())
        waitForIdle()
        shot("22_vision_phone_exemplars_result")
        // 보기 in Text mode: the masks only; a drag draws nothing; holding shows the photo alone.
        onNodeWithTag("vision_view_toggle").performClick()
        waitForIdle()
        onNodeWithTag("vision_exemplar_delete").assertDoesNotExist()
        onNodeWithTag("vision_view_canvas").performTouchInput { swipe(Offset(width * 0.1f, height * 0.1f), Offset(width * 0.6f, height * 0.6f), 300) }
        waitForIdle()
        assertEquals(2, vm.exemplars.size, "view mode: a drag draws nothing")
        shot("22b_vision_phone_text_view")
        onNodeWithTag("vision_view_canvas").performTouchInput { down(center) }
        waitForIdle()
        shot("22c_vision_phone_text_view_peek")
        onNodeWithTag("vision_view_canvas").performTouchInput { up() }
        onNodeWithTag("vision_view_toggle").performClick()
        waitForIdle()
        onNodeWithTag("vision_box_canvas").assertExists()
        onNodeWithTag("vision_prompt").performTextInput("dog")
        onNodeWithTag("vision_run").performClick()
        waitFor(what = "text + boxes") { exemplars.calls.size == 2 && !vm.busy }
        assertEquals("dog", exemplars.calls.last().first)
        assertEquals(2, exemplars.calls.last().second!!.size)
        onNodeWithTag("vision_exemplar_clear").performClick()
        waitForIdle()
        assertTrue(vm.exemplars.isEmpty())

        // The photo's ✕ (top-right): a drag starting just outside its 44 dp target still draws a box.
        onNodeWithTag("vision_photo_close").assertIsDisplayed().assertContentDescriptionEquals("사진 닫기")
        canvas.performTouchInput {
            swipe(Offset(width - 50.dp.toPx(), 10.dp.toPx()), Offset(width * 0.55f, height * 0.60f), 300)
        }
        waitForIdle()
        assertEquals(1, vm.exemplars.size, "a drag next to the close button is a box")
        val drawn = vm.exemplars.single().box
        assertTrue(drawn.x1 > vm.image!!.width * 0.8f, "it starts by the corner: $drawn")
        shot("24_vision_phone_text_close_button")
        // In view mode it stays (with the 보기 chip only); a tap on it closes the photo, Undo brings it back.
        onNodeWithTag("vision_view_toggle").performClick()
        waitForIdle()
        onNodeWithTag("vision_photo_close").assertIsDisplayed()
        shot("24b_vision_phone_text_view_close_button")
        mainClock.autoAdvance = false
        onNodeWithTag("vision_photo_close").performClick()
        mainClock.advanceTimeBy(800)
        assertNull(vm.preview)
        assertTrue(vm.exemplars.isEmpty())
        onNodeWithText("사진을 닫았어요").assertIsDisplayed()
        onNodeWithText("되돌리기").performClick()
        mainClock.advanceTimeBy(500)
        mainClock.autoAdvance = true
        waitFor(what = "restored") { vm.preview != null && !vm.busy }
        assertEquals(1, vm.exemplars.size, "the box came back with the photo")
        runOnIdle { vm.viewOnly = false }
    }

    /** The phone header at 360 / 384 dp and font scale 1.0 / 1.3 / 1.5: one-line title, the box row, a usable photo. */
    @Test
    fun visionPhoneFontScales() {
        for (w in listOf(360, 384)) for (fs in listOf(1.0f, 1.3f, 1.5f)) runDesktopComposeUiTest(w, 800) {
            val s = state(Tab.Vision, vision = RecordingExemplarBackend())
            val vm = s.vision
            setContent {
                val d = androidx.compose.ui.platform.LocalDensity.current
                androidx.compose.runtime.CompositionLocalProvider(
                    androidx.compose.ui.platform.LocalDensity provides androidx.compose.ui.unit.Density(d.density, fs)) {
                    App(s, FakePlatform(images = listOf(TestEnv.dogJpg.path)))
                }
            }
            onNodeWithTag("vision_open").performClick()
            waitFor(what = "image") { vm.preview != null && !vm.busy }
            waitForIdle()
            val canvas = onNodeWithTag("vision_box_canvas")
            canvas.performTouchInput { swipe(Offset(width * 0.30f, height * 0.10f), Offset(width * 0.70f, height * 0.95f), 200) }
            onNodeWithTag("vision_exemplar_neg").performClick()
            canvas.performTouchInput { swipe(Offset(width * 0.03f, height * 0.50f), Offset(width * 0.26f, height * 0.75f), 200) }
            waitForIdle()
            assertEquals(2, vm.exemplars.size, "$w dp x$fs")
            val density = density.density
            val title = onNodeWithTag("vision_title").fetchSemanticsNode().size.height / density
            assertTrue(title < 32f * fs * 1.4f, "$w dp x$fs: the title is one line ($title dp)")
            onNodeWithTag("vision_exemplar_pos").assertIsDisplayed()
            onNodeWithTag("vision_run").assertIsDisplayed()
            val photo = onNodeWithTag("vision_canvas").fetchSemanticsNode().size.height / density
            if (fs <= 1.3f) assertTrue(photo >= 200f, "$w dp x$fs: photo $photo dp")
            shot("23_vision_w${w}_fs${(fs * 10).toInt()}")
        }
    }

    /** System Back walks the tabs visited (each once), then has nothing left. */
    @Test
    fun backWalksTheTabHistory() {
        val s = state(Tab.Vision)
        assertTrue(!s.canGoBack)
        s.tab = Tab.Vlm; s.tab = Tab.Models; s.tab = Tab.Vlm
        assertTrue(s.goBack()); assertEquals(Tab.Models, s.tab)
        assertTrue(s.goBack()); assertEquals(Tab.Vision, s.tab)
        assertTrue(!s.goBack()); assertEquals(Tab.Vision, s.tab)
        s.tab = Tab.Vision
        assertTrue(!s.canGoBack, "the same tab again is no step")
    }

    @Test
    fun vlmTab() = runDesktopComposeUiTest(1360, 880) {
        provider.reply = "사진에는 잔디 위에 앉아 있는 개 한 마리가 있습니다. A dog sits on the grass."
        val platform = FakePlatform(images = listOf(TestEnv.dogJpg.path))
        val s = state(Tab.Vlm)
        setContent { App(s, platform) }
        shot("06_vlm_empty")
        // An example chip fills the field; the bar folds the settings away until the gear opens them.
        onNodeWithTag("chat_example_1").performClick()
        assertEquals("Describe this photo.", s.vlm.input)
        s.vlm.input = ""
        onNodeWithTag("chat_model_chip").assertIsDisplayed()
        onNodeWithTag("chat_status").assertIsDisplayed()
        onNodeWithTag("chat_fp16").assertDoesNotExist()
        onNodeWithTag("chat_attach").performClick()
        waitForIdle()
        assertEquals(listOf(TestEnv.dogJpg.path), s.vlm.attachments.toList())
        s.vlm.load(); waitFor(what = "vlm load") { s.vlm.isLoaded }
        onNodeWithTag("chat_input").performTextInput("이 사진을 한 문장으로 설명해 줘.")
        onNodeWithTag("chat_send").performClick()
        waitFor(what = "reply") { s.vlm.messages.size == 2 && !s.vlm.generating }
        waitForIdle()
        assertEquals(provider.reply, s.vlm.messages[1].text)
        assertEquals(listOf(TestEnv.dogJpg.path), provider.engines.last().turns.single().second)
        onNodeWithTag("chat_stats").assertIsDisplayed()
        onNodeWithTag("chat_thumb_0").performClick()
        waitForIdle()
        onNodeWithTag("chat_image_viewer").assertExists()
        onNodeWithTag("chat_image_close").performClick()
        waitForIdle()
        shot("07_vlm_reply")
    }

    @Test
    fun llmTab() = runDesktopComposeUiTest(1360, 880) {
        provider.reply = "The capital of France is Paris. 프랑스의 수도는 파리입니다."
        val s = state(Tab.Llm)
        setContent { App(s, FakePlatform()) }
        s.llm.load(); waitFor(what = "llm load") { s.llm.isLoaded }
        onNodeWithTag("chat_input").performTextInput("What is the capital of France?")
        onNodeWithTag("chat_send").performClick()
        waitFor(what = "reply") { s.llm.messages.size == 2 && !s.llm.generating }
        onNodeWithTag("chat_input").performTextInput("한국어로도 말해 줘.")
        onNodeWithTag("chat_send").performClick()
        waitFor(what = "second reply") { s.llm.messages.size == 4 && !s.llm.generating }
        waitForIdle()
        onNodeWithTag("chat_status").assertIsDisplayed()
        shot("08_llm_chat")
        // The settings are folded away by default; the gear opens them (a side panel on a wide window).
        onNodeWithTag("chat_settings_toggle").performClick()
        waitForIdle()
        onNodeWithTag("chat_ready").assertIsDisplayed()
        shot("08b_llm_settings")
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
