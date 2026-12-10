/*=============================================================================
  Written by   (contributor)
  Monitor      The JVM side of the resource probe (desktop and Android):
               the Linux /proc and sysfs files, the JVM's own process CPU /
               memory where there is no /proc (macOS), and libvai_app's
               numbers (resident memory, VK_EXT_memory_budget, vAi's pool).
               Each file is read into one reused buffer and parsed in place.
               The sysfs paths are vendor-specific: they are all in
               [SysfsSources], and each is tried once at the start.
=============================================================================*/

package ai.vai.app.monitor

import ai.vai.app.engine.VaiNative
import java.io.File
import java.io.FileInputStream

/**
 * Where a kernel exposes what an app may read. Vendor-specific: a file that is not there or not
 * readable just turns its number into "—". One table, so another device only needs a row here.
 */
object SysfsSources {
    const val PROC_SELF_STAT = "/proc/self/stat"
    const val PROC_STAT = "/proc/stat"
    const val PROC_MEMINFO = "/proc/meminfo"
    const val PROC_SELF_STATUS = "/proc/self/status"
    /** Per core, kHz. */
    fun cpuCurFreq(core: Int) = "/sys/devices/system/cpu/cpu$core/cpufreq/scaling_cur_freq"
    /** GPU load, percent (the first number in the file). */
    const val GPU_BUSY = "/sys/kernel/gpu/gpu_busy"
    /** GPU clock and its maximum, kHz. */
    const val GPU_CLOCK = "/sys/kernel/gpu/gpu_clock"
    const val GPU_MAX_CLOCK = "/sys/kernel/gpu/gpu_max_clock"
    /** GPU memory per process: lines "<pid>: <bytes> ...". */
    const val GPU_MEM_INFO = "/sys/kernel/gpu/mem_info"
    /** The NPU's state (vAi runs on the GPU; read only to say whether it can be read). */
    const val NPU_STATE = "/sys/class/npu_state"
}

/** Reads small text files into one buffer and pulls numbers out of it, without allocating. */
class SmallFiles(size: Int = 64 * 1024) {
    val buf = ByteArray(size)
    var len = 0
        private set

    /** Reads [path] into [buf]; false when it cannot be read. */
    fun read(path: String): Boolean = try {
        FileInputStream(path).use { s ->
            var n = 0
            while (n < buf.size) {
                val r = s.read(buf, n, buf.size - n)
                if (r <= 0) break
                n += r
            }
            len = n
        }
        true
    } catch (_: Throwable) {
        len = 0
        false
    }

    /** The first non-negative integer at or after [from]; -1 when none. Sets [end] past it. */
    var end = 0
        private set

    fun longAt(from: Int): Long {
        var i = from
        while (i < len && !isDigit(buf[i])) i++
        if (i >= len) { end = len; return -1 }
        var v = 0L
        while (i < len && isDigit(buf[i])) { v = v * 10 + (buf[i] - '0'.code.toByte()); i++ }
        end = i
        return v
    }

    /** Index of [key] (ASCII) in the buffer from [from], or -1. */
    fun find(key: String, from: Int = 0): Int {
        val k = key.length
        var i = from
        outer@ while (i + k <= len) {
            for (j in 0 until k) if (buf[i + j] != key[j].code.toByte()) { i++; continue@outer }
            return i
        }
        return -1
    }

    /** The number after "[key]" (e.g. "MemAvailable:"), or -1. */
    fun field(key: String): Long {
        val i = find(key)
        return if (i < 0) -1 else longAt(i + key.length)
    }
}

/**
 * The GPU memory file now in [files]: lines "pid: <pid> <bytes>" (any spacing), then
 * "total: <bytes>" and others. [pid]'s bytes, or the total for pid = -1; -1 when not there.
 */
fun gpuBytesOf(files: SmallFiles, pid: Long): Long {
    val text = String(files.buf, 0, files.len, Charsets.US_ASCII)
    for (line in text.lineSequence()) {
        val t = line.trim()
        if (pid >= 0) {
            if (!t.startsWith("pid:")) continue
            val parts = t.substring(4).trim().split(WS)
            if (parts.size >= 2 && parts[0].toLongOrNull() == pid) return parts[1].toLongOrNull() ?: -1
        } else if (t.startsWith("total:")) {
            return t.substring(6).trim().split(WS).firstOrNull()?.toLongOrNull() ?: -1
        }
    }
    return -1
}

private val WS = Regex("\\s+")

internal fun isDigit(b: Byte) = b >= '0'.code.toByte() && b <= '9'.code.toByte()

/**
 * Why [path] cannot be read: "missing" when a folder on the way is not there (its parent can be
 * listed and lacks it), "denied" when the file or a folder on the way cannot be seen.
 */
fun whyNot(path: String): Why? {
    val f = File(path)
    if (!f.exists()) {
        var p = f.parentFile
        while (p != null && !p.exists()) p = p.parentFile
        // The nearest folder that is there: listable means the rest really is missing.
        return if (p != null && p.list() == null) Why("denied", path) else Why("missing", path)
    }
    if (!f.canRead()) return Why("denied", path)
    return try { FileInputStream(f).use { it.read() }; null } catch (_: Throwable) { Why("denied", path) }
}

/** Below this a "current CPU clock" is a placeholder, not a reading (kHz). */
private const val MIN_REAL_KHZ = 10_000L

open class JvmResourceProbe : ResourceProbe {
    protected val files = SmallFiles()
    private val nproc = Runtime.getRuntime().availableProcessors()
    // /proc/self names our pid on Linux and Android (no ProcessHandle there); the JVM's elsewhere.
    private val pid: Long = runCatching { File("/proc/self").canonicalFile.name.toLong() }.getOrNull()
        ?: runCatching { ProcessHandle.current().pid() }.getOrDefault(-1L)
    private val native = DoubleArray(5)
    private var nativeOk = false
    private var procStat = false
    private var meminfo = false
    private var status = false
    private var freqCores = 0
    private var gpuBusy = false
    private var gpuClock = false
    private var gpuMax = false
    private var gpuMem = false
    private var lastCpuMs = Double.NaN
    private var lastWallNs = 0L
    // Not on Android (no java.lang.management): null there, /proc covers it.
    private val osBean: com.sun.management.OperatingSystemMXBean? = try {
        java.lang.management.ManagementFactory.getOperatingSystemMXBean() as? com.sun.management.OperatingSystemMXBean
    } catch (_: Throwable) {
        null
    }

    /** The process's CPU time so far, ms (the platform may know better: Android overrides). */
    protected open fun cpuTimeMs(): Double {
        if (procStat) statCpuMs(SysfsSources.PROC_SELF_STAT).takeUnless { it.isNaN() }?.let { return it }
        return osBean?.processCpuTime?.takeIf { it >= 0 }?.let { it / 1e6 } ?: Double.NaN
    }

    /** utime + stime of a /proc/<pid>/stat file, ms; NaN when it cannot be read (e.g. the process ended). */
    private fun statCpuMs(path: String): Double {
        if (files.read(path)) {
            // After the ")" that ends the command name: fields 3.. ; utime is field 14, stime 15 (clock ticks).
            var i = files.len - 1
            while (i > 0 && files.buf[i] != ')'.code.toByte()) i--
            var p = i + 2
            var utime = -1L
            var stime = -1L
            var field = 3
            while (p < files.len && field <= 15) {
                if (field == 14 || field == 15) {
                    val v = files.longAt(p)
                    if (field == 14) utime = v else stime = v
                    p = files.end
                } else {
                    while (p < files.len && files.buf[p] != ' '.code.toByte()) p++
                }
                p++
                field++
            }
            if (utime >= 0 && stime >= 0) return (utime + stime) * 1000.0 / clockTicks()
        }
        return Double.NaN
    }

    /** The helper processes' CPU time, ms, and their pids (a change of set restarts the CPU delta). */
    private fun childCpuMs(pids: Set<Long>): Double =
        if (!procStat) 0.0 else pids.sumOf { statCpuMs("/proc/$it/stat").takeUnless { v -> v.isNaN() } ?: 0.0 }
    private var lastChildren: Set<Long> = emptySet()

    protected open fun clockTicks(): Double = 100.0

    override fun detect(): Map<Metric, Why> {
        val out = HashMap<Metric, Why>()
        procStat = whyNot(SysfsSources.PROC_SELF_STAT) == null
        meminfo = whyNot(SysfsSources.PROC_MEMINFO) == null
        status = whyNot(SysfsSources.PROC_SELF_STATUS) == null
        if (cpuTimeMs().isNaN()) {
            out[Metric.CpuApp] = whyNot(SysfsSources.PROC_SELF_STAT) ?: Why("platform", "process CPU time")
            out[Metric.CpuAppCore] = out.getValue(Metric.CpuApp)
        }
        freqCores = (0 until nproc).count { whyNot(SysfsSources.cpuCurFreq(it)) == null }
        // A virtual CPU may report a placeholder (a few kHz): not a clock.
        if (freqCores > 0 && files.read(SysfsSources.cpuCurFreq(0)) && files.longAt(0) in 0..MIN_REAL_KHZ) {
            freqCores = 0
            out[Metric.CpuFreqMax] = Why("unsupported", SysfsSources.cpuCurFreq(0))
        } else if (freqCores == 0) out[Metric.CpuFreqMax] = whyNot(SysfsSources.cpuCurFreq(0)) ?: Why("missing", SysfsSources.cpuCurFreq(0))
        if (!meminfo && osBean == null) {
            val w = whyNot(SysfsSources.PROC_MEMINFO) ?: Why("platform", "memory")
            out[Metric.RamTotal] = w; out[Metric.RamAvail] = w
        }
        nativeOk = try { VaiNative.loadError == null && run { VaiNative.resourceSample(native); true } } catch (_: Throwable) { false }
        if (!status && !nativeOk) out[Metric.AppRss] = whyNot(SysfsSources.PROC_SELF_STATUS) ?: Why("platform", "resident memory")
        if (!nativeOk) {
            val w = Why("missing", "libvai_app")
            out[Metric.VkUsage] = w; out[Metric.VkBudget] = w; out[Metric.VaiPool] = w
        } else if (native[3].isNaN()) {
            out[Metric.VkUsage] = Why("unsupported", "VK_EXT_memory_budget"); out[Metric.VkBudget] = out.getValue(Metric.VkUsage)
        }
        whyNot(SysfsSources.GPU_BUSY).let { gpuBusy = it == null; if (it != null) out[Metric.GpuBusy] = it }
        whyNot(SysfsSources.GPU_CLOCK).let { gpuClock = it == null; if (it != null) { out[Metric.GpuMhz] = it; out[Metric.GpuPeakMhz] = it } }
        if (!gpuBusy && !gpuClock) out[Metric.GpuActive] = out.getValue(Metric.GpuBusy)
        whyNot(SysfsSources.GPU_MAX_CLOCK).let { gpuMax = it == null; if (it != null) out[Metric.GpuMaxMhz] = it }
        whyNot(SysfsSources.GPU_MEM_INFO).let { gpuMem = it == null; if (it != null) { out[Metric.GpuAppMem] = it; out[Metric.GpuTotalMem] = it } }
        out[Metric.AppPss] = Why("platform", "Debug.MemoryInfo (Android)")
        out[Metric.AppNativeHeap] = Why("platform", "Debug.getNativeHeapAllocatedSize (Android)")
        out[Metric.BatteryTemp] = Why("platform", "ACTION_BATTERY_CHANGED (Android)")
        out[Metric.ThermalStatus] = Why("platform", "PowerManager (Android)")
        out[Metric.ThermalHeadroom] = out.getValue(Metric.ThermalStatus)
        return out
    }

    override val npu: Why? get() = if (File(SysfsSources.NPU_STATE).exists()) whyNot(SysfsSources.NPU_STATE) ?: null
        else Why("missing", SysfsSources.NPU_STATE)

    private val pollFiles = SmallFiles(256)
    private val gpu = GpuAggregate()
    private val gpuLock = Any()

    /** One 5 Hz poll of the GPU's load and clock (two tiny reads); [sample] reports the second's aggregate. */
    override fun subSample() {
        if (!gpuBusy && !gpuClock) return
        val busy = if (gpuBusy && pollFiles.read(SysfsSources.GPU_BUSY)) pollFiles.longAt(0).takeIf { it >= 0 }?.toDouble() ?: Double.NaN
            else Double.NaN
        val clock = if (gpuClock && pollFiles.read(SysfsSources.GPU_CLOCK)) pollFiles.longAt(0).takeIf { it >= 0 }?.let { it / 1000.0 } ?: Double.NaN
            else Double.NaN
        synchronized(gpuLock) { gpu.add(busy, clock) }
    }

    override fun sample(out: DoubleArray) {
        out.fill(Double.NaN)
        // CPU: the process's time over the wall since the last sample.
        val children = ChildProcesses.pids.toSet()
        // The app's helper processes (SAM 3D) count as the app. When one starts or ends, its time
        // so far is not this second's: that sample keeps the last delta out.
        val cpu = cpuTimeMs() + childCpuMs(children)
        val now = System.nanoTime()
        val sameChildren = children == lastChildren
        lastChildren = children
        if (sameChildren && !cpu.isNaN() && !lastCpuMs.isNaN() && now > lastWallNs) {
            val wallMs = (now - lastWallNs) / 1e6
            val core = 100.0 * (cpu - lastCpuMs) / wallMs
            out[Metric.CpuAppCore.ordinal] = core
            out[Metric.CpuApp.ordinal] = core / nproc
        }
        lastCpuMs = cpu
        lastWallNs = now
        if (freqCores > 0) {
            var max = -1L
            for (c in 0 until nproc) if (files.read(SysfsSources.cpuCurFreq(c))) max = maxOf(max, files.longAt(0))
            if (max > 0) out[Metric.CpuFreqMax.ordinal] = max / 1000.0
        }
        if (meminfo && files.read(SysfsSources.PROC_MEMINFO)) {
            val total = files.field("MemTotal:")
            val avail = files.field("MemAvailable:")
            if (total > 0) out[Metric.RamTotal.ordinal] = total / 1024.0
            if (avail >= 0) out[Metric.RamAvail.ordinal] = avail / 1024.0
        } else osBean?.let {
            out[Metric.RamTotal.ordinal] = it.totalMemorySize / 1048576.0
            out[Metric.RamAvail.ordinal] = it.freeMemorySize / 1048576.0
        }
        if (status && files.read(SysfsSources.PROC_SELF_STATUS)) {
            val rss = files.field("VmRSS:")
            if (rss >= 0) out[Metric.AppRss.ordinal] = (rss + childKb(children, "VmRSS:")) / 1024.0
        }
        if (nativeOk) {
            try {
                VaiNative.resourceSample(native)
                if (out[Metric.AppRss.ordinal].isNaN() && native[0] > 0) out[Metric.AppRss.ordinal] = native[0]
                out[Metric.VaiPool.ordinal] = native[2]
                out[Metric.VkUsage.ordinal] = native[3]
                out[Metric.VkBudget.ordinal] = native[4]
            } catch (_: Throwable) {
            }
        }
        if (gpuBusy || gpuClock) {
            // This poll and the ones since the last second: mean load, mean and peak clock, active share.
            subSample()
            synchronized(gpuLock) { gpu.flush(out) }
        }
        if (gpuMax && files.read(SysfsSources.GPU_MAX_CLOCK)) files.longAt(0).takeIf { it > 0 }?.let { out[Metric.GpuMaxMhz.ordinal] = it / 1000.0 }
        if (gpuMem && files.read(SysfsSources.GPU_MEM_INFO)) {
            gpuBytesOf(files, pid).takeIf { it >= 0 }?.let { own ->
                val kids = children.sumOf { c -> gpuBytesOf(files, c).coerceAtLeast(0) }
                out[Metric.GpuAppMem.ordinal] = (own + kids) / 1048576.0
            }
            gpuBytesOf(files, -1).takeIf { it >= 0 }?.let { out[Metric.GpuTotalMem.ordinal] = it / 1048576.0 }
        }
        sampleMore(out)
    }

    /** A field (kB) of the helper processes' /proc/<pid>/status, summed (0 for any that ended). */
    private fun childKb(pids: Set<Long>, key: String): Long =
        pids.sumOf { if (files.read("/proc/$it/status")) files.field(key).coerceAtLeast(0) else 0L }

    /** A platform's own numbers (Android: PSS, native heap, battery, thermal). */
    protected open fun sampleMore(out: DoubleArray) {}
}

/** The session CSV into [dir] as vai-monitor-<local date-time>.csv (no device names); its path, or null. */
fun writeMonitorCsv(dir: File, csv: String): String? = try {
    dir.mkdirs()
    val stamp = java.time.LocalDateTime.now().format(java.time.format.DateTimeFormatter.ofPattern("yyyyMMdd-HHmmss"))
    val f = File(dir, "vai-monitor-$stamp.csv")
    f.writeText(csv)
    f.path
} catch (_: Throwable) {
    null
}

/**
 * Memory now for the model registry (its own probe, apart from the monitor's): what the system
 * has available ([useAvail]: false where "free" is not "available", e.g. macOS), the app's GPU
 * memory as the kernel counts it, the app's resident set.
 */
class MemReader(private val useAvail: Boolean) {
    private val probe = JvmResourceProbe().also { it.detect() }
    private val out = DoubleArray(Metric.entries.size)

    @Synchronized
    fun read(): ai.vai.app.residency.MemNow {
        probe.sample(out)
        return ai.vai.app.residency.MemNow(
            availMb = if (useAvail) out[Metric.RamAvail.ordinal] else Double.NaN,
            appGpuMb = out[Metric.GpuAppMem.ordinal],
            appRssMb = out[Metric.AppRss.ordinal],
        )
    }
}
