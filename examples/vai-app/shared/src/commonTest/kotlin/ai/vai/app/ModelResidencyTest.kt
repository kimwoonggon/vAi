/*=============================================================================
  Written by   (contributor)
  Test         The model registry on fake tabs and a scripted memory: it
               follows loads and unloads with their footprint (GPU delta,
               RSS delta, estimate; a measured one preferred next time),
               decides whether a load fits, pre-picks the least recently used
               idle models that free enough, asks and acts on the answer,
               unloads on its own by the setting, cancels a run before
               unloading it, and frees idle models under memory pressure.
=============================================================================*/

package ai.vai.app

import ai.vai.app.model.MemoryPrefs
import ai.vai.app.model.ModelCatalog
import ai.vai.app.residency.Decision
import ai.vai.app.residency.Held
import ai.vai.app.residency.MemNow
import ai.vai.app.residency.ModelResidency
import ai.vai.app.residency.Policy
import ai.vai.app.residency.Slot
import ai.vai.app.residency.SlotControl
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshots.Snapshot
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.async
import kotlinx.coroutines.cancelChildren
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class ModelResidencyTest {
    private class Tab(override val slot: Slot, private val mem: Mem) : SlotControl {
        var held by mutableStateOf<Held?>(null)
        var running by mutableStateOf(false)
        var cancels = 0
        var unloads = 0
        var mb = 0.0
        override fun held() = held
        override fun busy() = running
        override fun cancelRun() { cancels++; running = false }
        override suspend fun unload(): Boolean { unloads++; held = null; mem.gpu -= mb; return true }
        fun load(h: Held, footprint: Double) { mb = footprint; mem.gpu += footprint; held = h }
    }

    private class Mem(var avail: Double = 10_000.0, var gpu: Double = 0.0, var rss: Double = 300.0) {
        fun now() = MemNow(avail, gpu, rss)
    }

    private var t = 0.0
    private fun TestScope.setup(mem: Mem, policy: Policy = Policy.Ask, gpuBudget: Double = 4500.0): Triple<ModelResidency, Map<Slot, Tab>, MemoryPrefs> {
        val prefs = MemoryPrefs()
        val r = ModelResidency(this, memNow = { mem.now() }, prefs = prefs, reserveMb = 1536.0,
            gpuBudgetMb = gpuBudget, clock = { t })
        r.changePolicy(policy)
        val tabs = Slot.entries.associateWith { Tab(it, mem) }
        tabs.values.forEach { r.attach(it) }
        return Triple(r, tabs, prefs)
    }

    private fun backgroundScopeOf(s: TestScope) = s.backgroundScope

    private fun TestScope.settle() { Snapshot.sendApplyNotifications(); advanceUntilIdle() }

    private val sam = ModelCatalog.sam3
    private val gemma = ModelCatalog.byId("gemma3-1b")!!
    private val asr = ModelCatalog.qwen3asr_06b

    /** A load through the registry, as a tab does it: ask, then load with [footprint] MB. */
    private suspend fun TestScope.load(r: ModelResidency, tab: Tab, spec: ai.vai.app.model.ModelSpec, footprint: Double): Boolean {
        val ok = r.beforeLoad(tab.slot, spec, true)
        if (ok) { tab.load(Held(spec, true), footprint); settle() }
        return ok
    }

    @Test
    fun followsLoadsWithTheMeasuredFootprintAndPrefersItNextTime() = runTest {
        val mem = Mem()
        val (r, tabs, prefs) = setup(mem)
        t = 1.0
        assertTrue(load(r, tabs.getValue(Slot.Vision), sam, 3100.0))
        val res = r.residents.single()
        assertEquals(Slot.Vision, res.slot); assertEquals(3100.0, res.footprintMb); assertEquals("gpu", res.source)
        assertEquals("3100.0", prefs.get("residency.mb.sam3.16"))
        assertEquals(3100.0, r.needMb(sam, true), "measured, not the catalog's estimate")
        tabs.getValue(Slot.Vision).held = null; settle()
        assertTrue(r.residents.isEmpty())
        // No GPU number (an emulator): the resident set's growth, when it is a real one.
        mem.gpu = Double.NaN
        val llm = tabs.getValue(Slot.Llm)
        assertTrue(r.beforeLoad(Slot.Llm, gemma, true))
        mem.rss += 2100.0
        llm.held = Held(gemma, true); settle()
        assertEquals("rss", r.residents.single().source)
        assertEquals(2100.0, r.residents.single().footprintMb)
        coroutineContext.cancelChildren()
    }

    @Test
    fun aLoadThatFitsIsSilentOneThatDoesNotAsksWithTheLeastRecentlyUsedChecked() = runTest {
        val mem = Mem()
        val (r, tabs, _) = setup(mem)
        t = 1.0; load(r, tabs.getValue(Slot.Asr), asr, 2000.0)
        t = 2.0; load(r, tabs.getValue(Slot.Vision), sam, 1800.0)   // 3800 of 4500 used
        assertNull(r.request)
        // Gemma (about 2.5 GB) does not fit in the 700 MB left: the question, ASR (older) pre-checked.
        t = 3.0
        val q = async { r.beforeLoad(Slot.Llm, gemma, true) }
        settle()
        val req = assertNotNull(r.request)
        assertEquals(setOf(Slot.Asr), req.suggested)
        assertEquals(setOf(Slot.Asr, Slot.Vision), req.others.map { it.slot }.toSet())
        assertTrue(req.shortMb > 0)
        r.answer(Decision.UnloadThenLoad(req.suggested))
        settle()
        assertTrue(q.await())
        assertEquals(1, tabs.getValue(Slot.Asr).unloads)
        assertEquals(0, tabs.getValue(Slot.Vision).unloads)
        assertNull(r.request)
        coroutineContext.cancelChildren()
    }

    @Test
    fun cancelAndLoadAnyway() = runTest {
        val mem = Mem()
        val (r, tabs, _) = setup(mem)
        load(r, tabs.getValue(Slot.Vision), sam, 4000.0)
        val q1 = async { r.beforeLoad(Slot.Llm, gemma, true) }
        settle(); r.answer(Decision.Cancel); settle()
        assertFalse(q1.await())
        val q2 = async { r.beforeLoad(Slot.Llm, gemma, true) }
        settle(); r.answer(Decision.LoadAnyway); settle()
        assertTrue(q2.await())
        assertEquals(0, tabs.getValue(Slot.Vision).unloads)
        coroutineContext.cancelChildren()
    }

    @Test
    fun theSystemReserveCountsToo() = runTest {
        val mem = Mem(avail = 3000.0)   // 3000 - 1536 reserve = 1464 MB free, GPU budget wide open
        val (r, _, _) = setup(mem, gpuBudget = Double.POSITIVE_INFINITY)
        assertTrue(r.freeMb(Slot.Llm, mem.now()) < r.needMb(gemma, true))
        val q = async { r.beforeLoad(Slot.Llm, gemma, true) }
        settle()
        assertNotNull(r.request)
        assertTrue(r.request!!.suggested.isEmpty(), "nothing loaded to unload")
        r.answer(Decision.Cancel); settle(); q.await()
        coroutineContext.cancelChildren()
    }

    @Test
    fun whenNeededUnloadsTheLeastRecentlyUsedItselfAndSaysSo() = runTest {
        val mem = Mem()
        val (r, tabs, _) = setup(mem, Policy.WhenNeeded)
        t = 1.0; load(r, tabs.getValue(Slot.Asr), asr, 2000.0)
        t = 2.0; load(r, tabs.getValue(Slot.Vision), sam, 1800.0)
        t = 3.0
        assertTrue(load(r, tabs.getValue(Slot.Llm), gemma, 2500.0))
        assertNull(r.request, "no question")
        assertEquals(1, tabs.getValue(Slot.Asr).unloads)
        assertEquals("residency.notice.auto", r.notice)
        assertEquals(setOf(Slot.Vision, Slot.Llm), r.residents.map { it.slot }.toSet())
        coroutineContext.cancelChildren()
    }

    @Test
    fun keepOneUnloadsEveryOtherModel() = runTest {
        val mem = Mem()
        val (r, tabs, _) = setup(mem, Policy.KeepOne)
        load(r, tabs.getValue(Slot.Asr), asr, 100.0)
        load(r, tabs.getValue(Slot.Llm), gemma, 100.0)
        assertEquals(listOf(Slot.Llm), r.residents.map { it.slot })
        coroutineContext.cancelChildren()
    }

    @Test
    fun aRunningModelIsNeverPickedAndIsCancelledBeforeItIsUnloaded() = runTest {
        val mem = Mem()
        val (r, tabs, _) = setup(mem)
        val vision = tabs.getValue(Slot.Vision)
        t = 1.0; load(r, vision, sam, 4000.0)
        vision.running = true; settle()
        assertTrue(r.residents.single().busy)
        assertTrue(r.suggest(Slot.Llm, 1000.0).isEmpty(), "a running model is not pre-checked")
        val q = async { r.beforeLoad(Slot.Llm, gemma, true) }
        settle()
        assertTrue(r.request!!.suggested.isEmpty())
        r.answer(Decision.UnloadThenLoad(setOf(Slot.Vision)))   // the user chose it anyway
        settle()
        assertTrue(q.await())
        assertEquals(1, vision.cancels, "its run was cancelled first")
        assertEquals(1, vision.unloads)
        coroutineContext.cancelChildren()
    }

    @Test
    fun memoryPressureFreesIdleModelsButTheRunningOne() = runTest {
        val mem = Mem()
        val (r, tabs, _) = setup(mem, Policy.Off)
        t = 1.0; load(r, tabs.getValue(Slot.Asr), asr, 500.0)
        t = 2.0; load(r, tabs.getValue(Slot.Vision), sam, 500.0)
        t = 3.0; load(r, tabs.getValue(Slot.Llm), gemma, 500.0)
        tabs.getValue(Slot.Llm).running = true; settle()
        // Critical while running: the idle least recently used go, the most recent idle one stays.
        r.trim(all = false); settle()
        assertEquals(1, tabs.getValue(Slot.Asr).unloads)
        assertEquals(0, tabs.getValue(Slot.Vision).unloads)
        assertEquals(0, tabs.getValue(Slot.Llm).unloads)
        assertEquals("residency.notice.trim", r.notice)
        // In the background: every idle one, never the running one.
        r.trim(all = true); settle()
        assertEquals(1, tabs.getValue(Slot.Vision).unloads)
        assertEquals(0, tabs.getValue(Slot.Llm).unloads)
        coroutineContext.cancelChildren()
    }
}
