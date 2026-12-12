/*=============================================================================
  Written by   (contributor)
  Test         The "not enough memory" dialog's states on a real registry with
               two fake tabs: the least recently used model pre-checked, a
               running one marked and, once checked, the confirm turns into
               "cancel the run, unload and load"; Unload and load answers with
               the checked models; the sheet lists the models with Unload.
=============================================================================*/

package ai.vai.app

import ai.vai.app.i18n.Lang
import ai.vai.app.i18n.LocalLang
import ai.vai.app.model.ModelCatalog
import ai.vai.app.residency.Held
import ai.vai.app.residency.MemNow
import ai.vai.app.residency.ModelResidency
import ai.vai.app.residency.Slot
import ai.vai.app.residency.SlotControl
import ai.vai.app.ui.ResidencyOverlays
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.runDesktopComposeUiTest
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ResidencyDialogTest {
    private class Tab(override val slot: Slot) : SlotControl {
        var held by mutableStateOf<Held?>(null)
        var running by mutableStateOf(false)
        var unloads = 0
        override fun held() = held
        override fun busy() = running
        override fun cancelRun() { running = false }
        override suspend fun unload(): Boolean { unloads++; held = null; return true }
    }

    @OptIn(ExperimentalTestApi::class)
    @Test
    fun dialogStates() = runDesktopComposeUiTest(900, 900) {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        var t = 0.0
        val r = ModelResidency(scope, memNow = { MemNow(10_000.0, Double.NaN, 300.0) }, gpuBudgetMb = 4500.0, clock = { t })
        val asr = Tab(Slot.Asr); val vision = Tab(Slot.Vision)
        try {
            setContent { CompositionLocalProvider(LocalLang provides Lang.KO) { ResidencyOverlays(r) } }
            runOnIdle { r.attach(asr); r.attach(vision) }
            waitForIdle()
            runOnIdle { t = 1.0; asr.held = Held(ModelCatalog.qwen3asr_06b, true) }
            waitForIdle()
            runOnIdle { t = 2.0; vision.held = Held(ModelCatalog.sam3, true) }   // estimates: ~1.8 + ~2 GB
            waitUntil(timeoutMillis = 5_000) { r.residents.size == 2 }
            val gemma = ModelCatalog.byId("gemma3-1b")!!
            var result: Boolean? = null
            runOnIdle { scope.launchAsk { result = r.beforeLoad(Slot.Llm, gemma, true) } }
            waitUntil(timeoutMillis = 5_000) { r.request != null }
            onNodeWithTag("residency_dialog").assertIsDisplayed()
            onNodeWithText("메모리가 부족합니다").assertIsDisplayed()
            assertTrue(Slot.Asr in r.request!!.suggested, "the least recently used is pre-checked")
            onNodeWithTag("residency_load_anyway").assertIsDisplayed()
            onNodeWithTag("residency_cancel").assertIsDisplayed()
            onNodeWithText("내리고 불러오기").assertIsDisplayed()
            // Answer: unload the pre-checked ones and load.
            onNodeWithTag("residency_unload_and_load").performClick()
            waitUntil(timeoutMillis = 5_000) { result != null }
            assertEquals(true, result)
            assertEquals(1, asr.unloads)
            runOnIdle { if (vision.held == null) vision.held = Held(ModelCatalog.sam3, true) }   // (it may have been checked too)
            waitUntil(timeoutMillis = 5_000) { r.residents.any { it.slot == Slot.Vision } }
            // A running model, checked by the user: the confirm says the run is cancelled first.
            runOnIdle { vision.running = true }
            waitUntil(timeoutMillis = 5_000) { r.residents.firstOrNull { it.slot == Slot.Vision }?.busy == true }
            result = null
            runOnIdle { scope.launchAsk { result = r.beforeLoad(Slot.Llm, gemma, true) } }
            waitUntil(timeoutMillis = 5_000) { r.request != null }
            onNodeWithTag("residency_check_Vision").performClick()
            onNodeWithTag("residency_busy_warning").assertIsDisplayed()
            onNodeWithText("실행 취소 후 내리고 불러오기").assertIsDisplayed()
            onNodeWithTag("residency_cancel").performClick()
            waitUntil(timeoutMillis = 5_000) { result != null }
            assertEquals(false, result)
            // The sheet: each model with Unload.
            runOnIdle { r.sheetOpen = true }
            waitForIdle()
            onNodeWithTag("residency_unload_Vision").assertIsDisplayed()
        } finally {
            scope.cancel()
        }
    }

    private fun CoroutineScope.launchAsk(block: suspend () -> Unit) { async { block() } }

    /** A model card and a tab's header: "메모리에서 내리기" while it is held, gone once it is unloaded. */
    @OptIn(ExperimentalTestApi::class)
    @Test
    fun unloadFromTheModelCardAndTheTab() = runDesktopComposeUiTest(900, 600) {
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)
        val r = ModelResidency(scope, memNow = { MemNow(10_000.0, Double.NaN, 300.0) }, gpuBudgetMb = 4500.0)
        val asr = Tab(Slot.Asr)
        try {
            setContent {
                CompositionLocalProvider(LocalLang provides Lang.KO, ai.vai.app.ui.LocalResidency provides r) {
                    androidx.compose.foundation.layout.Column {
                        ai.vai.app.ui.ResidentOnCard(ModelCatalog.qwen3asr_06b.id)
                        ai.vai.app.ui.UnloadSlotButton(Slot.Asr)
                    }
                }
            }
            runOnIdle { r.attach(asr) }
            waitForIdle()
            onNodeWithText("메모리에서 내리기").assertDoesNotExist()
            runOnIdle { asr.held = Held(ModelCatalog.qwen3asr_06b, true) }
            waitUntil(timeoutMillis = 5_000) { r.residents.size == 1 }
            onNodeWithTag("unload_Asr").assertIsDisplayed()
            onNodeWithTag("model_unload_${ModelCatalog.qwen3asr_06b.id}_Asr").assertIsDisplayed().performClick()
            waitUntil(timeoutMillis = 5_000) { r.residents.isEmpty() }
            assertEquals(1, asr.unloads)
            onNodeWithTag("unload_Asr").assertDoesNotExist()
        } finally {
            scope.cancel()
        }
    }
}
