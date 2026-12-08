/*=============================================================================
  Written by   (contributor)
  Monitor      Android's additions to the resource probe: the process CPU
               time from the OS, PSS (Debug.MemoryInfo, every 5 s: it is
               the costly one), the native heap, the battery temperature
               (the sticky ACTION_BATTERY_CHANGED, kept by a receiver) and
               the thermal status / headroom (PowerManager). The kernel's
               thermal zones are not readable by apps, so the battery's
               temperature stands in for "temp".
=============================================================================*/

package ai.vai.app.android

import ai.vai.app.monitor.JvmResourceProbe
import ai.vai.app.monitor.Metric
import ai.vai.app.monitor.Why
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Debug
import android.os.PowerManager
import android.system.Os
import android.system.OsConstants

class AndroidResourceProbe(context: Context) : JvmResourceProbe() {
    private val power = context.getSystemService(PowerManager::class.java)
    @Volatile private var batteryTenths = Int.MIN_VALUE
    private val memInfo = Debug.MemoryInfo()
    private var pssMb = Double.NaN
    private var pssAt = 0L
    private var headroom = Double.NaN
    private var headroomAt = 0L

    init {
        val receiver = object : BroadcastReceiver() {
            override fun onReceive(c: Context, i: Intent) {
                batteryTenths = i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            }
        }
        context.applicationContext.registerReceiver(receiver, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            ?.let { receiver.onReceive(context, it) }
    }

    override fun cpuTimeMs(): Double = android.os.Process.getElapsedCpuTime().toDouble()

    override fun clockTicks(): Double = Os.sysconf(OsConstants._SC_CLK_TCK).toDouble().takeIf { it > 0 } ?: 100.0

    override fun detect(): Map<Metric, Why> {
        val out = HashMap(super.detect())
        out.remove(Metric.CpuApp); out.remove(Metric.CpuAppCore)   // the OS's own process CPU time
        out.remove(Metric.AppPss); out.remove(Metric.AppNativeHeap)
        if (batteryTenths == Int.MIN_VALUE) out[Metric.BatteryTemp] = Why("missing", "ACTION_BATTERY_CHANGED")
        else out.remove(Metric.BatteryTemp)
        if (power == null) {
            out[Metric.ThermalStatus] = Why("missing", "PowerManager"); out[Metric.ThermalHeadroom] = out.getValue(Metric.ThermalStatus)
        } else {
            out.remove(Metric.ThermalStatus)
            if (power.getThermalHeadroom(0).isNaN()) out[Metric.ThermalHeadroom] = Why("unsupported", "PowerManager.getThermalHeadroom")
            else out.remove(Metric.ThermalHeadroom)
        }
        return out
    }

    override fun sampleMore(out: DoubleArray) {
        val now = System.nanoTime()
        if (pssAt == 0L || now - pssAt > 5_000_000_000L) {
            Debug.getMemoryInfo(memInfo)
            pssMb = memInfo.totalPss / 1024.0
            pssAt = now
        }
        out[Metric.AppPss.ordinal] = pssMb
        out[Metric.AppNativeHeap.ordinal] = Debug.getNativeHeapAllocatedSize() / 1048576.0
        batteryTenths.takeIf { it != Int.MIN_VALUE }?.let { out[Metric.BatteryTemp.ordinal] = it / 10.0 }
        power?.let { pm ->
            out[Metric.ThermalStatus.ordinal] = pm.currentThermalStatus.toDouble()
            // Asked at most every 2 s (the OS answers NaN to faster callers).
            if (headroomAt == 0L || now - headroomAt > 2_000_000_000L) {
                headroom = pm.getThermalHeadroom(0).toDouble()
                headroomAt = now
            }
            if (!headroom.isNaN()) out[Metric.ThermalHeadroom.ordinal] = headroom
        }
    }
}
