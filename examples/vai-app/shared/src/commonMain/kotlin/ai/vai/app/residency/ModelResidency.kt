/*=============================================================================
  Written by   (contributor)
  Residency    One registry for every model the app holds in memory, across
               the tabs (Vision SAM 3.1, VLM, LLM, ASR + VAD): which model,
               its precision, what it takes (measured at its load: the GPU
               memory the kernel counts for the app when readable, else the
               resident set, else the catalog's estimate; a measured value is
               kept and preferred the next time), load time, last use.
               Before any load it decides whether the new model fits (what
               the system has available minus a reserve, and the app's GPU
               budget); when it does not, it asks (or, by the setting, frees
               the least recently used idle models itself). A model is never
               taken away mid-run: a run is cancelled first, and only on the
               user's say. The tabs are reached through [SlotControl]s.
=============================================================================*/

package ai.vai.app.residency

import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.MemoryBudget
import ai.vai.app.model.Prefs
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch
import kotlin.time.TimeSource

/** Where a model is held: one per tab. */
enum class Slot(val key: String) { Vision("tab.vision"), FaceSwap("tab.faceswap"), Vlm("tab.vlm"), Llm("tab.llm"), Asr("tab.asr") }

/** What a tab holds now (null: nothing). */
data class Held(val spec: ModelSpec, val fp16: Boolean)

/** A tab, as the registry reaches it. */
interface SlotControl {
    val slot: Slot
    /** The model in memory now (reads Compose state: the registry follows it). */
    fun held(): Held?
    /** A run (inference, recording) is going on. */
    fun busy(): Boolean
    /** Asks the running work to stop (the user agreed). */
    fun cancelRun()
    /** Frees the model; false when it cannot now. */
    suspend fun unload(): Boolean
}

/** Memory now, MB; NaN where unknown. */
data class MemNow(val availMb: Double = Double.NaN, val appGpuMb: Double = Double.NaN, val appRssMb: Double = Double.NaN)

/** One held model with what it takes. */
data class Resident(
    val slot: Slot,
    val spec: ModelSpec,
    val fp16: Boolean,
    val footprintMb: Double,
    /** "gpu" (kernel GPU memory delta), "rss" (resident set delta) or "estimate" (catalog). */
    val source: String,
    val loadMs: Double,
    val lastUsedS: Double,
    val busy: Boolean,
)

/** What happens when a model does not fit: ask, free the least recently used, keep one, or never check. */
enum class Policy(val key: String) { Ask("ask"), WhenNeeded("auto"), KeepOne("one"), Off("off") }

/** The dialog's question: [need] MB for [spec] in [slot], [short] MB missing; [checked] pre-chosen to unload. */
data class LoadRequest(
    val slot: Slot,
    val spec: ModelSpec,
    val fp16: Boolean,
    val needMb: Double,
    val freeMb: Double,
    val others: List<Resident>,
    val suggested: Set<Slot>,
) {
    val shortMb get() = needMb - freeMb
}

sealed interface Decision {
    data class UnloadThenLoad(val slots: Set<Slot>) : Decision
    data object LoadAnyway : Decision
    data object Cancel : Decision
}

class ModelResidency(
    private val scope: CoroutineScope,
    /** Memory now (a worker read; may be slow-ish, called around loads only). */
    private val memNow: suspend () -> MemNow,
    private val prefs: Prefs? = null,
    /** Kept free for the system (Android's low-memory killer). */
    val reserveMb: Double = 1536.0,
    /** The app's GPU budget (Android: 4.5 GB); infinite where none applies. */
    val gpuBudgetMb: Double = Double.POSITIVE_INFINITY,
    /** Seconds since start (tests pass their own). */
    private val clock: (() -> Double)? = null,
) {
    private val start = TimeSource.Monotonic.markNow()
    fun now(): Double = clock?.invoke() ?: (start.elapsedNow().inWholeMilliseconds / 1000.0)

    private val controls = LinkedHashMap<Slot, SlotControl>()
    private val info = mutableStateMapOf<Slot, Resident>()
    private val pendingBefore = HashMap<Slot, Pair<MemNow, Double>>()

    var policy by mutableStateOf(prefs?.get("residency.policy")?.let { k -> Policy.entries.firstOrNull { it.key == k } } ?: Policy.Ask)
        private set
    /** The question on screen (null: none). */
    var request by mutableStateOf<LoadRequest?>(null)
        private set
    private var answer: CompletableDeferred<Decision>? = null
    /** A line for the user (auto unloads, memory pressure); the screen clears it. */
    var notice by mutableStateOf<String?>(null)
    var noticeArgs by mutableStateOf<List<String>>(emptyList())
        private set
    var sheetOpen by mutableStateOf(false)
    /** Debug builds: memory before / after each unload, and every decision. */
    var debugLog: ((String) -> Unit)? = null

    fun changePolicy(p: Policy) { policy = p; prefs?.put("residency.policy", p.key) }

    /** Every held model, least recently used first. */
    val residents: List<Resident> get() = info.values.sortedBy { it.lastUsedS }
    val totalMb: Double get() = info.values.sumOf { it.footprintMb }

    /** Connects a tab: from here on its loads and unloads are followed. */
    fun attach(c: SlotControl) {
        controls[c.slot] = c
        scope.launch {
            snapshotFlow { c.held() }.distinctUntilChanged().collect { h -> onHeld(c.slot, h) }
        }
        scope.launch {
            snapshotFlow { c.busy() }.distinctUntilChanged().collect { b ->
                info[c.slot]?.let { info[c.slot] = it.copy(busy = b, lastUsedS = now()) }
            }
        }
    }

    private suspend fun onHeld(slot: Slot, h: Held?) {
        if (h == null) { info.remove(slot); return }
        val before = pendingBefore.remove(slot)
        val after = if (before != null) memNow() else null
        val est = estimateCatalogMb(h.spec, h.fp16)
        var mb = est
        var source = "estimate"
        if (before != null && after != null) {
            val gpu = after.appGpuMb - before.first.appGpuMb
            val rss = after.appRssMb - before.first.appRssMb
            when {
                !gpu.isNaN() && gpu > 16 -> { mb = gpu; source = "gpu" }
                !rss.isNaN() && rss > 0.25 * est -> { mb = rss; source = "rss" }
            }
        } else measured(h.spec, h.fp16)?.let { mb = it; source = "measured" }
        if (source == "gpu" || source == "rss") prefs?.put(key(h.spec, h.fp16), mb.toString())
        val loadMs = before?.let { (now() - it.second) * 1000 } ?: 0.0
        info[slot] = Resident(slot, h.spec, h.fp16, mb, source, loadMs, now(), controls[slot]?.busy() == true)
        debugLog?.invoke("held $slot ${h.spec.id} ${if (h.fp16) "FP16" else "FP32"}: ${mb.toInt()} MB ($source)")
    }

    private fun key(spec: ModelSpec, fp16: Boolean) = "residency.mb.${spec.id}.${if (fp16) 16 else 32}"
    private fun measured(spec: ModelSpec, fp16: Boolean) = prefs?.get(key(spec, fp16))?.toDoubleOrNull()

    /** The catalog's estimate (weights + context + working set), MB. */
    fun estimateCatalogMb(spec: ModelSpec, fp16: Boolean): Double =
        if (spec.params > 0) MemoryBudget.total(spec, fp16) / 1048576.0 else 512.0

    /** What a load of [spec] will take: the measured footprint when there is one, else the estimate. */
    fun needMb(spec: ModelSpec, fp16: Boolean): Double = measured(spec, fp16) ?: estimateCatalogMb(spec, fp16)

    /**
     * Room for [needMb] now, given what [slot] itself frees (its model goes first): the smaller of
     * what the system has available above the reserve and what is left of the GPU budget.
     */
    fun freeMb(slot: Slot, mem: MemNow): Double {
        val own = info[slot]?.footprintMb ?: 0.0
        val sys = if (mem.availMb.isNaN()) Double.POSITIVE_INFINITY else mem.availMb - reserveMb + own
        val used = if (!mem.appGpuMb.isNaN()) mem.appGpuMb else totalMb
        val gpu = gpuBudgetMb - used + own
        return minOf(sys, gpu)
    }

    /** The least recently used idle models (not [slot]) that free enough for [shortMb]; empty when they cannot. */
    fun suggest(slot: Slot, shortMb: Double): Set<Slot> {
        val out = LinkedHashSet<Slot>()
        var freed = 0.0
        for (r in residents) {
            if (freed >= shortMb) break
            if (r.slot == slot || r.busy) continue
            out += r.slot
            freed += r.footprintMb
        }
        return if (freed >= shortMb) out else emptySet()
    }

    /**
     * Called by a tab before it loads [spec] into [slot]. True: go ahead (what had to go is gone);
     * false: the user cancelled. Never throws.
     */
    suspend fun beforeLoad(slot: Slot, spec: ModelSpec, fp16: Boolean): Boolean {
        val ok = decide(slot, spec, fp16)
        // The baseline for this load's footprint: taken after whatever had to go is gone.
        if (ok) pendingBefore[slot] = (try { memNow() } catch (_: Throwable) { MemNow() }) to now()
        return ok
    }

    private suspend fun decide(slot: Slot, spec: ModelSpec, fp16: Boolean): Boolean {
        if (policy == Policy.Off) return true
        val mem = try { memNow() } catch (_: Throwable) { MemNow() }
        val others = residents.filter { it.slot != slot }
        if (policy == Policy.KeepOne && others.isNotEmpty()) {
            if (others.none { it.busy }) {
                unloadAll(others.map { it.slot }.toSet(), auto = true)
                return true
            }
        }
        val need = needMb(spec, fp16)
        val free = freeMb(slot, mem)
        debugLog?.invoke("beforeLoad $slot ${spec.id}: need ${need.toInt()} MB, free ${free.toInt()} MB, policy $policy")
        if (need <= free) return true
        val suggested = suggest(slot, need - free)
        if (policy == Policy.WhenNeeded && suggested.isNotEmpty()) {
            unloadAll(suggested, auto = true)
            return true
        }
        val req = LoadRequest(slot, spec, fp16, need, free, others, suggested)
        return when (val d = ask(req)) {
            Decision.Cancel -> false
            Decision.LoadAnyway -> true
            is Decision.UnloadThenLoad -> { unloadAll(d.slots, auto = false); true }
        }
    }

    private suspend fun ask(req: LoadRequest): Decision {
        val a = CompletableDeferred<Decision>()
        answer?.complete(Decision.Cancel)
        answer = a
        request = req
        return try { a.await() } finally { if (request === req) request = null }
    }

    /** The dialog's answer. */
    fun answer(d: Decision) {
        answer?.complete(d)
        answer = null
        request = null
    }

    /** Unloads [slots] (a running one is cancelled first and waited for). */
    suspend fun unloadAll(slots: Set<Slot>, auto: Boolean = false) {
        val names = ArrayList<String>()
        for (s in slots) {
            val c = controls[s] ?: continue
            val r = info[s]
            if (unloadOne(c)) r?.let { names += it.spec.displayName }
        }
        if (auto && names.isNotEmpty()) say("residency.notice.auto", names.joinToString(", "))
    }

    /** One model out: its run cancelled and finished first; memory logged before and after. */
    suspend fun unloadOne(c: SlotControl): Boolean {
        if (c.busy()) {
            c.cancelRun()
            var waited = 0
            while (c.busy() && waited < 15_000) { delay(100); waited += 100 }
            if (c.busy()) return false
        }
        val before = try { memNow() } catch (_: Throwable) { MemNow() }
        val ok = c.unload()
        val after = try { memNow() } catch (_: Throwable) { MemNow() }
        fun mb(v: Double) = if (v.isNaN()) "—" else v.toInt().toString()
        debugLog?.invoke("unload ${c.slot}: ok=$ok rss ${mb(before.appRssMb)} -> ${mb(after.appRssMb)} MB, " +
            "gpu ${mb(before.appGpuMb)} -> ${mb(after.appGpuMb)} MB, avail ${mb(before.availMb)} -> ${mb(after.availMb)} MB")
        return ok
    }

    /** Unloads [slot] now and waits (tests, the debug load cycles). */
    suspend fun unloadNow(slot: Slot): Boolean = controls[slot]?.let { unloadOne(it) } ?: false

    fun unload(slot: Slot) { controls[slot]?.let { c -> scope.launch { unloadOne(c) } } }

    fun unloadEverything() { scope.launch { unloadAll(info.keys.toSet()) } }

    /**
     * The system is short of memory: [all] frees every idle model (the app went to the
     * background), else the idle ones but the most recently used idle one.
     */
    fun trim(all: Boolean) {
        val idle = residents.filter { !it.busy }
        val go = if (all) idle else idle.dropLast(1)   // the most recently used idle one stays
        if (go.isEmpty()) return
        scope.launch {
            val names = ArrayList<String>()
            for (r in go) controls[r.slot]?.let { if (unloadOne(it)) names += r.spec.displayName }
            if (names.isNotEmpty()) say("residency.notice.trim", names.joinToString(", "))
        }
    }

    private fun say(key: String, vararg args: String) {
        noticeArgs = args.toList()
        notice = key
        debugLog?.invoke("notice $key ${args.joinToString()}")
    }

    companion object {
        /** The model a slot loads by default for an estimate (chat tabs pass their own). */
        fun visionSpec() = ModelCatalog.sam3
        fun asrSpec() = ModelCatalog.qwen3asr_06b
    }
}
