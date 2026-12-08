/*=============================================================================
  Written by   (contributor)
  Test         The JVM probe: the in-place parsers (a meminfo field, the GPU
               memory line of one pid) and a real sample on this machine:
               process CPU, RAM and resident memory are read, the GPU load
               (sysfs, not on a desktop) is "—" with a reason.
=============================================================================*/

package ai.vai.app

import ai.vai.app.monitor.JvmResourceProbe
import ai.vai.app.monitor.Metric
import ai.vai.app.monitor.SmallFiles
import ai.vai.app.monitor.gpuBytesOf
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertTrue

class JvmResourceProbeTest {
    @Test
    fun parsersReadNumbersInPlace() {
        val f = File.createTempFile("probe", ".txt")
        try {
            f.writeText("MemTotal:       12288000 kB\nMemFree:  100 kB\nMemAvailable:    5120000 kB\n")
            val s = SmallFiles()
            assertTrue(s.read(f.path))
            assertEquals(12288000, s.field("MemTotal:"))
            assertEquals(5120000, s.field("MemAvailable:"))
            assertEquals(-1, s.field("SwapTotal:"))
            // The kernel driver's file as a phone has it: "pid: <pid> <bytes>", then the totals.
            f.writeText("      pid:  24753      3748384768\n      pid:    877         7929856\n" +
                "    total:             3934031872\npage pool:              225091584\n")
            assertTrue(s.read(f.path))
            assertEquals(3748384768, gpuBytesOf(s, 24753))
            assertEquals(7929856, gpuBytesOf(s, 877))
            assertEquals(-1, gpuBytesOf(s, 2475))
            assertEquals(3934031872, gpuBytesOf(s, -1), "the total")
            assertFalse(s.read(f.path + ".none"))
        } finally {
            f.delete()
        }
    }

    @Test
    fun aRealSampleHere() {
        val p = JvmResourceProbe()
        val why = p.detect()
        val out = DoubleArray(Metric.entries.size)
        p.sample(out)
        var x = 0.0
        repeat(3_000_000) { x += Math.sqrt(it.toDouble()) }   // some CPU between the samples
        Thread.sleep(200)
        p.sample(out)
        assertTrue(x > 0)
        assertFalse(out[Metric.CpuApp.ordinal].isNaN(), "process CPU: ${why[Metric.CpuApp]}")
        assertFalse(out[Metric.RamTotal.ordinal].isNaN())
        assertFalse(out[Metric.AppRss.ordinal].isNaN(), "resident: ${why[Metric.AppRss]}")
        if (!File("/sys/kernel/gpu/gpu_busy").exists()) {
            assertTrue(out[Metric.GpuBusy.ordinal].isNaN())
            assertNotNull(why[Metric.GpuBusy])
        }
    }
}
