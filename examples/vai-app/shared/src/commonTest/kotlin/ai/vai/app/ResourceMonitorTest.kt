/*=============================================================================
  Written by   (contributor)
  Test         The resource monitor on a scripted probe: the ring keeps the
               last rows in order, the sparkline series pads the start with
               NaN, unreadable numbers stay NaN with their reason, markers
               land on the CSV row they happened before, and the CSV has a
               column per metric with empty cells for "—".
=============================================================================*/

package ai.vai.app

import ai.vai.app.monitor.Metric
import ai.vai.app.monitor.ResourceMonitor
import ai.vai.app.monitor.ResourceProbe
import ai.vai.app.monitor.Why
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ResourceMonitorTest {
    private class Probe : ResourceProbe {
        var n = 0
        override fun detect() = mapOf(Metric.GpuBusy to Why("denied", "/sys/gpu"))
        override fun sample(out: DoubleArray) {
            out.fill(Double.NaN)
            n++
            out[Metric.CpuApp.ordinal] = n * 10.0
            out[Metric.RamTotal.ordinal] = 8192.0
        }
    }

    @Test
    fun ringSeriesMarkersAndCsv() = runTest {
        var t = 0.0
        val mon = ResourceMonitor(Probe(), StandardTestDispatcher(testScheduler), capacity = 4, clock = { t += 0.5; t })
        assertTrue(mon.latest(Metric.CpuApp).isNaN())
        repeat(6) { mon.sampleNow() }
        assertEquals(4, mon.count)
        assertEquals(60.0, mon.latest(Metric.CpuApp))
        assertTrue(mon.latest(Metric.GpuBusy).isNaN())
        val s = DoubleArray(6)
        assertEquals(4, mon.series(Metric.CpuApp, s))
        assertTrue(s[0].isNaN() && s[1].isNaN())
        assertEquals(listOf(30.0, 40.0, 50.0, 60.0), s.drop(2))
        mon.mark("LLM", "run_start")
        mon.sampleNow()
        val csv = mon.csv().trim().lines()
        assertEquals(5, csv.size)
        val header = csv[0].split(',')
        assertEquals("t_s", header[0]); assertEquals("markers", header.last())
        assertEquals(Metric.entries.size + 2, header.size)
        val last = csv.last().split(',')
        assertEquals("70", last[1 + Metric.CpuApp.ordinal])
        assertEquals("", last[1 + Metric.GpuBusy.ordinal], "unreadable: empty, not 0")
        assertEquals("\"LLM:run_start\"", last.last())
        assertEquals(1, mon.markers.size)
    }

    @Test
    fun detectKeepsTheReasons() = runTest {
        val mon = ResourceMonitor(Probe(), StandardTestDispatcher(testScheduler), periodMs = 1000)
        val job = mon.start(this)
        testScheduler.advanceTimeBy(2500)
        job.cancel()
        assertEquals(Why("denied", "/sys/gpu"), mon.unavailable[Metric.GpuBusy])
        assertTrue(mon.detected && mon.count >= 2)
        mon.paused = true
        val before = mon.count
        val job2 = mon.start(this)
        testScheduler.advanceTimeBy(3000)
        job2.cancel()
        assertEquals(before, mon.count, "paused: no samples")
    }
}

class GpuAggregateTest {
    private fun flush(a: ai.vai.app.monitor.GpuAggregate) = DoubleArray(Metric.entries.size).also { a.flush(it) }

    @Test
    fun aBurstBetweenIdlePollsIsCounted() {
        // As polled at 5 Hz on a phone: a burst at 980 MHz, then gaps at 0 (clock-gated).
        val a = ai.vai.app.monitor.GpuAggregate()
        for ((busy, mhz) in listOf(95.0 to 980.0, 100.0 to 980.0, 0.0 to 0.0, 0.0 to 0.0, 40.0 to 585.0)) a.add(busy, mhz)
        val o = flush(a)
        assertEquals(47.0, o[Metric.GpuBusy.ordinal], 1e-9)
        assertEquals(509.0, o[Metric.GpuMhz.ordinal], 1e-9)       // (980 + 980 + 0 + 0 + 585) / 5
        assertEquals(980.0, o[Metric.GpuPeakMhz.ordinal])
        assertEquals(60.0, o[Metric.GpuActive.ordinal], 1e-9)     // 3 of 5 polls active
        // The next second starts clean; an idle second is 0, not "—".
        repeat(5) { a.add(0.0, 0.0) }
        val idle = flush(a)
        assertEquals(0.0, idle[Metric.GpuBusy.ordinal]); assertEquals(0.0, idle[Metric.GpuMhz.ordinal])
        assertEquals(0.0, idle[Metric.GpuActive.ordinal])
        // Nothing polled: NaN; a failed read is left out of the means.
        assertTrue(flush(a)[Metric.GpuBusy.ordinal].isNaN())
        a.add(Double.NaN, 300.0); a.add(50.0, Double.NaN)
        val mixed = flush(a)
        assertEquals(50.0, mixed[Metric.GpuBusy.ordinal]); assertEquals(300.0, mixed[Metric.GpuMhz.ordinal])
        assertEquals(100.0, mixed[Metric.GpuActive.ordinal])
    }
}
