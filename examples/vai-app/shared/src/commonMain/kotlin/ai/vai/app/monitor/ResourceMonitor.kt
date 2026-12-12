/*=============================================================================
  Written by   (contributor)
  Monitor      The live resource monitor: once a second a platform probe fills
               one row of numbers (CPU, RAM, GPU, temperature); the monitor
               keeps the session in a preallocated ring (an hour), the last
               minute for the sparklines, the markers (a model load or a run
               starting / ending) and writes the session as CSV. A number the
               platform cannot read is NaN, with the reason found once at the
               start (the UI shows "—" and why), never a guess.
=============================================================================*/

package ai.vai.app.monitor

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.time.TimeSource

/** One sampled number; [csv] is its CSV column, [unit] its unit. */
enum class Metric(val csv: String, val unit: String) {
    CpuApp("cpu_app_pct", "%"),            // the app's CPU time / wall / cores (100 = every core busy)
    CpuAppCore("cpu_app_core_pct", "%"),   // the same of one core (may pass 100)
    CpuFreqMax("cpu_freq_max_mhz", "MHz"), // the fastest core's current clock
    RamTotal("ram_total_mb", "MB"),
    RamAvail("ram_avail_mb", "MB"),
    AppRss("app_rss_mb", "MB"),
    AppPss("app_pss_mb", "MB"),
    AppNativeHeap("app_native_heap_mb", "MB"),
    GpuBusy("gpu_busy_pct", "%"),          // mean of the second's 5 Hz polls
    GpuMhz("gpu_mhz", "MHz"),              // time-weighted mean clock over the second (0: idle, clock-gated)
    GpuPeakMhz("gpu_peak_mhz", "MHz"),     // the highest clock polled in the second
    GpuActive("gpu_active_pct", "%"),      // polls with load > 0 or clock > 0
    GpuMaxMhz("gpu_max_mhz", "MHz"),
    GpuAppMem("gpu_app_mem_mb", "MB"),     // the kernel driver's count for this process
    GpuTotalMem("gpu_total_mem_mb", "MB"), // the kernel driver's total (every process)
    VkUsage("vk_usage_mb", "MB"),          // VK_EXT_memory_budget: this process's device-local usage
    VkBudget("vk_budget_mb", "MB"),
    VaiPool("vai_pool_mb", "MB"),          // vAi's shared readback pool
    BatteryTemp("battery_temp_c", "°C"),
    ThermalStatus("thermal_status", ""),   // 0 none .. 6 shutdown (Android)
    ThermalHeadroom("thermal_headroom", ""), // 1.0 = throttling starts
}

/**
 * Why a number is not there: [code] "denied" (no permission), "missing" (no such file / API),
 * "unsupported" (the device or driver lacks it), "platform" (not on this OS); [detail] the
 * path or API, for the tooltip.
 */
data class Why(val code: String, val detail: String = "")

interface ResourceProbe {
    /** Once, at the start: every metric the probe cannot read, with why. */
    fun detect(): Map<Metric, Why>

    /** Fills [out] (indexed by Metric.ordinal) with this second's numbers; NaN: not read. Worker thread. */
    fun sample(out: DoubleArray)

    /** Between samples, [ResourceMonitor.subSamples] times a second (e.g. the GPU load, which is bursty). Worker thread. */
    fun subSample() {}

    /** The NPU: vAi does not use it; null "not used", else why it cannot even be read. */
    val npu: Why? get() = null
}

/** [task] "Vision" / "VLM" / "LLM" / "ASR"; [event] "load_start", "load_end", "run_start", "run_end". */
data class Marker(val seconds: Double, val task: String, val event: String) {
    val label get() = "$task:$event"
}

class ResourceMonitor(
    private val probe: ResourceProbe,
    private val worker: CoroutineDispatcher,
    val capacity: Int = 3600,
    private val periodMs: Long = 1000,
    /** Polls per period (the GPU load and clock at 5 Hz, aggregated per second). */
    private val subSamples: Int = 5,
    /** Seconds since the start (tests pass their own). */
    private val clock: (() -> Double)? = null,
) {
    private val m = Metric.entries.size
    private val rows = Array(capacity) { DoubleArray(m) { Double.NaN } }
    private val times = DoubleArray(capacity)
    private val scratch = DoubleArray(m)
    private var next = 0
    private val start = TimeSource.Monotonic.markNow()

    /** Rows kept (at most [capacity]). */
    var count = 0
        private set
    /** Bumped after every row: readers recompose once a second. */
    var tick by mutableIntStateOf(0)
        private set
    /** The strip under the title bar (the chip and the Diagnostics switch toggle it). */
    var overlay by mutableStateOf(false)
    /** The app is in the background: no sampling. */
    var paused by mutableStateOf(false)
    var unavailable by mutableStateOf<Map<Metric, Why>>(emptyMap())
        private set
    var detected by mutableStateOf(false)
        private set
    val npu: Why? get() = probe.npu

    private val markerList = ArrayDeque<Marker>()
    val markers: List<Marker> get() = markerList

    private var job: Job? = null

    fun seconds(): Double = clock?.invoke() ?: (start.elapsedNow().inWholeMilliseconds / 1000.0)

    fun start(scope: CoroutineScope): Job {
        job?.let { if (it.isActive) return it }
        val j = scope.launch {
            unavailable = withContext(worker) { probe.detect() }
            detected = true
            while (isActive) {
                if (!paused) sampleNow()
                // The rest of the second in quarters, each with a sub-sample (the GPU load).
                repeat(subSamples - 1) {
                    delay(periodMs / subSamples)
                    if (!paused) withContext(worker) { probe.subSample() }
                }
                delay(periodMs / subSamples)
            }
        }
        job = j
        return j
    }

    /** One sample now (the loop calls it; tests too). */
    suspend fun sampleNow() {
        withContext(worker) { probe.sample(scratch) }
        record(seconds(), scratch)
    }

    internal fun record(t: Double, values: DoubleArray) {
        values.copyInto(rows[next])
        times[next] = t
        next = (next + 1) % capacity
        if (count < capacity) count++
        tick++
    }

    /** A model load / run started or ended (drawn on the sparklines, written to the CSV). */
    fun mark(task: String, event: String) {
        if (markerList.size >= 500) markerList.removeFirst()
        markerList.addLast(Marker(seconds(), task, event))
        markerTick++
    }
    var markerTick by mutableIntStateOf(0)
        private set

    private fun index(back: Int) = (next - 1 - back + capacity) % capacity

    /** The newest value of [metric]; NaN: none yet or not readable. */
    fun latest(metric: Metric): Double = if (count == 0) Double.NaN else rows[index(0)][metric.ordinal]

    fun latestSeconds(): Double = if (count == 0) 0.0 else times[index(0)]

    /** The last [n] values of [metric], oldest first, into [out] (NaN where none); returns how many are real rows. */
    fun series(metric: Metric, out: DoubleArray, n: Int = out.size): Int {
        val have = minOf(n, count)
        for (i in 0 until n) {
            val back = n - 1 - i
            out[i] = if (back < have) rows[index(back)][metric.ordinal] else Double.NaN
        }
        return have
    }

    /** The timestamps (s) of the last [n] rows, oldest first (NaN where none). */
    fun seriesTimes(out: DoubleArray, n: Int = out.size) {
        val have = minOf(n, count)
        for (i in 0 until n) {
            val back = n - 1 - i
            out[i] = if (back < have) times[index(back)] else Double.NaN
        }
    }

    /**
     * The session (at most the last [capacity] seconds) as CSV: t_s, every metric (empty when not
     * read), then the markers since the previous row. No device names, only numbers.
     */
    fun csv(): String {
        val sb = StringBuilder()
        sb.append("t_s")
        for (x in Metric.entries) sb.append(',').append(x.csv)
        sb.append(",markers\n")
        var mi = 0
        val ms = markerList.toList()
        for (k in count - 1 downTo 0) {
            val i = index(k)
            val t = times[i]
            sb.append(fmt(t, 1))
            for (x in Metric.entries) {
                sb.append(',')
                val v = rows[i][x.ordinal]
                if (!v.isNaN()) sb.append(fmt(v, 2))
            }
            sb.append(',')
            val first = mi
            while (mi < ms.size && ms[mi].seconds <= t) mi++
            if (mi > first) sb.append('"').append(ms.subList(first, mi).joinToString("; ") { it.label.replace("\"", "'") }).append('"')
            sb.append('\n')
        }
        return sb.toString()
    }

    companion object {
        fun fmt(v: Double, digits: Int): String {
            var p = 1.0
            repeat(digits) { p *= 10 }
            val r = kotlin.math.round(v * p) / p
            val s = r.toString()
            return if (s.endsWith(".0")) s.dropLast(2) else s
        }
    }
}

/**
 * The GPU's numbers within one second: the kernel's load and clock are instant values (0 in
 * the gaps between short submits and while the GPU is clock-gated), so they are polled at
 * 5 Hz and reported per second as the mean load, the time-weighted mean and the peak clock,
 * and the active share (polls with load > 0 or clock > 0). Polls are equally spaced, so the
 * time weight is the poll count. NaN inputs (a failed read) are left out.
 */
class GpuAggregate {
    private var busySum = 0.0
    private var busyN = 0
    private var clockSum = 0.0
    private var clockN = 0
    private var clockMax = Double.NaN
    private var active = 0
    private var polls = 0

    fun add(busyPct: Double, clockMhz: Double) {
        val hasBusy = !busyPct.isNaN()
        val hasClock = !clockMhz.isNaN()
        if (!hasBusy && !hasClock) return
        polls++
        if (hasBusy) { busySum += busyPct; busyN++ }
        if (hasClock) {
            clockSum += clockMhz; clockN++
            clockMax = if (clockMax.isNaN()) clockMhz else maxOf(clockMax, clockMhz)
        }
        if ((hasBusy && busyPct > 0) || (hasClock && clockMhz > 0)) active++
    }

    /** Writes the second's numbers into [out] (NaN where nothing was polled) and starts the next second. */
    fun flush(out: DoubleArray) {
        out[Metric.GpuBusy.ordinal] = if (busyN > 0) busySum / busyN else Double.NaN
        out[Metric.GpuMhz.ordinal] = if (clockN > 0) clockSum / clockN else Double.NaN
        out[Metric.GpuPeakMhz.ordinal] = clockMax
        out[Metric.GpuActive.ordinal] = if (polls > 0) 100.0 * active / polls else Double.NaN
        busySum = 0.0; busyN = 0; clockSum = 0.0; clockN = 0; clockMax = Double.NaN; active = 0; polls = 0
    }
}
