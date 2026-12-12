/*=============================================================================
  Written by   (contributor)
  Test         The Face swap tab on the desktop screen with a fake backend
               (faces where SCRFD finds them in team.jpg): the consent dialog
               blocks until it is ticked; a reference added from the album
               shows as a tile; the photo shows its nine faces numbered, a tap
               on one leaves it out (the button counts it); the swap shows the
               result with the "AI generated" badge and its time; Clear and
               Undo; the phone layout. Screenshots: <resultDir>/screenshots/
               60_* - 64_*.
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.ChatViewModel
import ai.vai.app.diag.DiagnosticsSource
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.faceswap.FaceSwapViewModel
import ai.vai.app.faceswap.JvmFaceSwapIo
import ai.vai.app.i18n.Lang
import ai.vai.app.model.MemoryPrefs
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import ai.vai.app.ui.Tab
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.StubSegmentationBackend
import ai.vai.app.vision.VisionViewModel
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.assertTextContains
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.runDesktopComposeUiTest
import kotlinx.coroutines.Dispatchers
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

@OptIn(ExperimentalTestApi::class)
class FaceSwapUiTest {
    private val ui = TestEnv.uiScope("ui-faceswap")
    private val worker = TestEnv.workerDispatcher("engine-faceswap")
    // The real samples with -Pvai.faceswapDir (for screenshots that show faces), else flat colours.
    private val samples = File(System.getProperty("vai.faceswapDir") ?: File(TestEnv.repoRoot, "data/ckpts/faceswap").path, "samples")
    private val src = File(TestEnv.resultDir, "faceswap-ui/src.png")
    private val team = File(TestEnv.resultDir, "faceswap-ui/team.png")

    /** Synthetic photos when the samples are not here: a 512 portrait and a 1920 x 1280 group. */
    private fun photos() {
        src.parentFile.mkdirs()
        val io = DesktopVisionIo()
        val s = File(samples, "src.png")
        val t = File(samples, "team.jpg")
        if (s.isFile && t.isFile) {
            io.writeOverlayPng(src.path, io.loadImage(s.path).argb, 512, 512, emptyList())
            val img = io.loadImage(t.path)
            io.writeOverlayPng(team.path, img.argb, img.width, img.height, emptyList())
        } else {
            io.writeOverlayPng(src.path, IntArray(512 * 512) { 0xFF886644.toInt() }, 512, 512, emptyList())
            io.writeOverlayPng(team.path, IntArray(1920 * 1280) { 0xFF557799.toInt() }, 1920, 1280, emptyList())
        }
    }

    // Where SCRFD found team.jpg's faces (demo-faceswap --detect), as squares.
    private val teamFaces = listOf(1250f to 403f, 282f to 434f, 1593f to 438f, 748f to 344f, 1430f to 435f,
        426f to 425f, 1078f to 375f, 894f to 307f, 568f to 397f).map { (x, y) -> fakeFace(x, y, 64f) }

    private fun state(vm: FaceSwapViewModel) = AppState(
        vision = VisionViewModel(StubSegmentationBackend(), DesktopVisionIo(), ui, worker),
        vlm = ChatViewModel(Task.VLM, ScriptedProvider(reply = "", pieces = 1), ui, worker),
        llm = ChatViewModel(Task.LLM, ScriptedProvider(reply = "", pieces = 1), ui, worker),
        models = ModelsViewModel(FakeStore(), ui, Dispatchers.IO),
        diagnostics = DiagnosticsViewModel(DiagnosticsSource { emptyList() }, ui, worker),
        faceswap = vm,
        initialTab = Tab.FaceSwap, initialLang = Lang.KO,
    )

    private fun vm(prefs: MemoryPrefs, refs: File) = FaceSwapViewModel(
        FakeFaceSwapBackend(facesByWidth = mapOf(1920 to teamFaces)), JvmFaceSwapIo(DesktopVisionIo()), ui, worker,
        Dispatchers.IO, refs.path, prefs,
    )

    @Test
    fun consentReferencePhotoSwap() = runDesktopComposeUiTest(1280, 820) {
        photos()
        val refs = File(TestEnv.resultDir, "faceswap-ui/refs").apply { deleteRecursively() }
        val prefs = MemoryPrefs().apply { put(FaceSwapViewModel.KEY_AUTO, "0") }
        val v = vm(prefs, refs)
        val platform = FakePlatform(images = listOf(src.path))
        setContent { App(state(v), platform) }

        // Consent first: Start stays off until the box is ticked.
        onNodeWithTag("faceswap_consent").assertIsDisplayed()
        onNodeWithTag("faceswap_consent_ok").assertIsNotEnabled()
        shot("60_faceswap_consent")
        onNodeWithTag("faceswap_consent_check").performClick()
        onNodeWithTag("faceswap_consent_ok").assertIsEnabled().performClick()
        waitForIdle()
        assertTrue(v.consented)
        assertEquals("1", prefs.get(FaceSwapViewModel.KEY_CONSENT))
        onNodeWithTag("faceswap_line").assertTextContains("참조 얼굴을 추가하세요")

        // A reference from the album.
        onNodeWithTag("faceswap_ref_add").performClick()
        onNodeWithTag("faceswap_add_album").performClick()
        waitUntil(timeoutMillis = 10_000) { v.references.size == 1 && !v.busy }
        onNodeWithTag("faceswap_refs_count").assertTextContains("1 / 30")
        onNodeWithTag("faceswap_ref_${v.references[0].id}").assertIsDisplayed()

        // The photo: nine faces, each numbered; one tap leaves one out.
        platform.images = listOf(team.path)
        onNodeWithTag("faceswap_photo_album").performClick()
        waitUntil(timeoutMillis = 10_000) { v.faces.size == 9 && !v.busy }
        onNodeWithTag("faceswap_swap").assertTextContains("9명 중 9명 바꾸기")
        shot("61_faceswap_faces")
        v.toggleFace(4)
        waitForIdle()
        onNodeWithTag("faceswap_swap").assertTextContains("9명 중 8명 바꾸기")

        // The swap: the result, marked, timed.
        onNodeWithTag("faceswap_swap").performClick()
        waitUntil(timeoutMillis = 10_000) { v.result != null && !v.busy }
        onNodeWithTag("faceswap_ai_badge").assertIsDisplayed()
        onNodeWithTag("faceswap_time").assertIsDisplayed()
        onNodeWithTag("faceswap_timing").assertTextContains("얼굴 8개", substring = true)
        shot("62_faceswap_result")

        // Clear, then Undo on the snackbar.
        onNodeWithTag("faceswap_clear").performClick()
        waitForIdle()
        assertEquals(null, v.result)
        onNodeWithText("실행 취소").performClick()
        waitUntil(timeoutMillis = 5_000) { v.result != null }
        waitUntil(timeoutMillis = 10_000) { onAllNodesWithText("실행 취소").fetchSemanticsNodes().isEmpty() }
        onNodeWithTag("faceswap_save").performClick()
        waitUntil(timeoutMillis = 10_000) { v.savedNote != null }
        assertTrue(File(v.savedNote!!).isFile)
        onNodeWithTag("faceswap_line").assertTextContains("저장됨", substring = true)

        // Undo / redo: back to the photo, then the result again.
        val swapped = v.result
        onNodeWithTag("faceswap_undo").assertIsEnabled().performClick()
        waitForIdle()
        assertEquals(null, v.result)
        onNodeWithTag("faceswap_redo").assertIsEnabled().performClick()
        waitForIdle()
        assertEquals(swapped, v.result)
        shot("65_faceswap_undo_redo")

        // Show the original: the photo as opened, badged; again: the result, the result kept.
        onNodeWithTag("faceswap_show_original").assertIsEnabled().performClick()
        waitForIdle()
        assertTrue(v.showOriginal)
        onNodeWithText("원본").assertIsDisplayed()
        onNodeWithTag("faceswap_ai_badge").assertDoesNotExist()
        shot("66_faceswap_original")
        onNodeWithTag("faceswap_show_original").performClick()
        waitForIdle()
        assertFalse(v.showOriginal)
        assertEquals(swapped, v.result)
        onNodeWithTag("faceswap_ai_badge").assertIsDisplayed()

        // The X closes the photo; Undo on the snackbar reopens it with its result.
        onNodeWithTag("faceswap_photo_close").assertIsDisplayed().performClick()
        waitForIdle()
        assertEquals(null, v.photo)
        onNodeWithTag("faceswap_photo_album").assertIsDisplayed()
        onNodeWithText("실행 취소").performClick()
        waitUntil(timeoutMillis = 5_000) { v.photo != null }
        assertEquals(swapped, v.result)
    }

    @Test
    fun phoneLayout() = runDesktopComposeUiTest(400, 860) {
        photos()
        val refs = File(TestEnv.resultDir, "faceswap-ui/refs-phone").apply { deleteRecursively() }
        val prefs = MemoryPrefs().apply { put(FaceSwapViewModel.KEY_CONSENT, "1"); put(FaceSwapViewModel.KEY_AUTO, "1") }
        val v = vm(prefs, refs)
        val platform = FakePlatform(images = listOf(src.path))
        setContent { App(state(v), platform) }
        shot("63_faceswap_phone_empty")
        v.addReferences(listOf(src.path))
        waitUntil(timeoutMillis = 10_000) { v.references.size == 1 && !v.busy }
        v.openPhoto(team.path)
        // Auto-run: the photo swaps as soon as its faces are found.
        waitUntil(timeoutMillis = 10_000) { v.result != null && !v.busy }
        onNodeWithTag("faceswap_stage").assertIsDisplayed()
        onNodeWithTag("faceswap_swap").assertIsDisplayed()
        onNodeWithTag("faceswap_ai_badge").assertIsDisplayed()
        shot("64_faceswap_phone_result")
    }
}
