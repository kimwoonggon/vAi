/*=============================================================================
  Written by   (contributor)
  UI           The resource monitor: a chip in every tab's title bar (CPU and
               GPU at a glance; a tap shows or hides the strip), the strip
               under it (CPU · RAM · GPU load @ clock · GPU memory · temp),
               and the Diagnostics panel with a sparkline per number for the
               last minute, the model load / run markers, why a number is
               "—", and the session's CSV. The markers come from the tabs'
               own states.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.chat.EngineState
import ai.vai.app.i18n.tr
import ai.vai.app.monitor.Metric
import ai.vai.app.monitor.ResourceMonitor
import ai.vai.app.monitor.Why
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.PlainTooltip
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TooltipBox
import androidx.compose.material3.TooltipDefaults
import androidx.compose.material3.rememberTooltipState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.flow.drop
import kotlinx.coroutines.launch

/** The app's monitor (null: none, e.g. in tests); the title bars read it for the chip. */
val LocalMonitor = staticCompositionLocalOf<ResourceMonitor?> { null }

/** Marks model loads and runs on the monitor's timeline from the tabs' states. */
fun ResourceMonitor.watch(state: AppState, scope: CoroutineScope) {
    fun on(task: String, kind: String, read: () -> Boolean) = scope.launch {
        snapshotFlow(read).distinctUntilChanged().drop(1).collect { mark(task, if (it) "${kind}_start" else "${kind}_end") }
    }
    on("Vision", "load") { state.vision.modelLoading }
    on("Vision", "run") { state.vision.busy && !state.vision.modelLoading }
    for ((name, vm) in listOf("VLM" to state.vlm, "LLM" to state.llm)) {
        on(name, "load") { vm.engineState is EngineState.Loading }
        on(name, "run") { vm.generating }
    }
    state.object3d?.let { o -> on("SAM 3D", "run") { o.running } }
    state.asr?.let { a ->
        on("ASR", "load") { a.loading }
        on("ASR", "run") { a.transcribing }
    }
}

/** The GPU clock; 0 is a reading (idle, clock-gated), not a missing one. */
@Composable
private fun gpuClock(mhz: Double): String = when {
    mhz.isNaN() -> "— MHz"
    mhz == 0.0 -> tr("monitor.gpuIdle")
    else -> "${ResourceMonitor.fmt(mhz, 0)} MHz"
}

private fun num(v: Double, digits: Int = 0) = if (v.isNaN()) "—" else ResourceMonitor.fmt(v, digits)
private fun gb(mb: Double) = if (mb.isNaN()) "—" else ResourceMonitor.fmt(mb / 1024.0, 1)

/** GPU memory of the app: the kernel driver's count, else the Vulkan budget's usage. */
private fun ResourceMonitor.gpuMemMb(): Double =
    latest(Metric.GpuAppMem).takeUnless { it.isNaN() } ?: latest(Metric.VkUsage)

@Composable
fun whyText(w: Why?): String = when (w) {
    null -> ""
    else -> tr("monitor.why.${w.code}", w.detail)
}

/** "—" with the reason as a tooltip (long-press on a phone, hover on the desktop). */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun Unreadable(why: Why?, modifier: Modifier = Modifier) {
    TooltipBox(
        positionProvider = TooltipDefaults.rememberPlainTooltipPositionProvider(),
        tooltip = { PlainTooltip { Text(whyText(why).ifEmpty { tr("monitor.why.none") }) } },
        state = rememberTooltipState(),
    ) {
        Text("—", modifier = modifier)
    }
}

/** The chip in a title bar: CPU and GPU now; a tap shows / hides the strip. */
@Composable
fun MonitorChip() {
    val mon = LocalMonitor.current ?: return
    mon.tick
    val cpu = mon.latest(Metric.CpuApp)
    val gpu = mon.latest(Metric.GpuBusy)
    // The number of models in memory first (when any): their total is in the strip.
    val n = LocalResidency.current?.residents?.size ?: 0
    AssistChip(
        onClick = { mon.overlay = !mon.overlay },
        label = { Text((if (n > 0) "▣$n · " else "") + "${num(cpu)}% · ${num(gpu)}%", maxLines = 1, style = MaterialTheme.typography.labelSmall) },
        leadingIcon = { Icon(Icons.Outlined.Speed, tr("monitor.chip"), Modifier.padding(0.dp).width(AssistChipDefaults.IconSize)) },
        modifier = Modifier.padding(end = 4.dp).testTag("monitor_chip"),
    )
}

/** The strip under the title bar: CPU · RAM used / total (app) · GPU % @ MHz · GPU memory (app) · temp. */
@Composable
fun MonitorStrip(mon: ResourceMonitor, onOpen: () -> Unit) {
    mon.tick
    val total = mon.latest(Metric.RamTotal)
    val avail = mon.latest(Metric.RamAvail)
    val used = if (total.isNaN() || avail.isNaN()) Double.NaN else total - avail
    val parts = listOf(
        "CPU ${num(mon.latest(Metric.CpuApp))}%",
        "RAM ${gb(used)}/${gb(total)} GB (${tr("monitor.app")} ${num(mon.latest(Metric.AppRss))} MB)",
        "GPU ${num(mon.latest(Metric.GpuBusy))}% @ ${gpuClock(mon.latest(Metric.GpuPeakMhz))}",
        "${tr("monitor.gpuMem")} ${num(mon.gpuMemMb())} MB",
        "${num(mon.latest(Metric.BatteryTemp), 1)}°C",
    )
    val res = LocalResidency.current
    Surface(color = MaterialTheme.colorScheme.surfaceContainerHighest, modifier = Modifier.fillMaxWidth().testTag("monitor_strip")) {
        Column(Modifier.padding(horizontal = 12.dp, vertical = 4.dp)) {
            // The models in memory: a tap lists them with Unload.
            res?.let { r ->
                Text(tr("residency.strip", residencySummary(r)), style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.primary, maxLines = 1, overflow = TextOverflow.Ellipsis,
                    modifier = Modifier.fillMaxWidth().clickable { r.sheetOpen = true }.testTag("residency_strip"))
            }
            Text(
                (if (mon.paused) tr("monitor.paused") + " · " else "") + parts.joinToString(" · "),
                style = MaterialTheme.typography.labelSmall, maxLines = 2, overflow = TextOverflow.Ellipsis,
                modifier = Modifier.fillMaxWidth().clickable(onClick = onOpen),
            )
        }
    }
}

/** One number with its sparkline over the last minute and the markers in it. */
@Composable
private fun SparkRow(mon: ResourceMonitor, title: String, metric: Metric, value: String, percent: Boolean = false,
                     alt: Metric? = null) {
    mon.tick          // read here: a row whose text did not change still redraws its line
    mon.markerTick
    val why = mon.unavailable[metric]?.takeIf { alt == null || mon.unavailable[alt] != null }
    val use = if (alt != null && mon.latest(metric).isNaN() && !mon.latest(alt).isNaN()) alt else metric
    val values = remember { DoubleArray(60) }
    val times = remember { DoubleArray(60) }
    mon.series(use, values)
    mon.seriesTimes(times)
    val color = MaterialTheme.colorScheme.primary
    val markColor = MaterialTheme.colorScheme.tertiary
    val grid = MaterialTheme.colorScheme.outlineVariant
    Row(Modifier.fillMaxWidth().padding(vertical = 3.dp).testTag("monitor_row_${metric.csv}"),
        verticalAlignment = Alignment.CenterVertically) {
        Column(Modifier.width(170.dp)) {
            Text(title, style = MaterialTheme.typography.labelMedium)
            if (why != null) {
                Unreadable(why, Modifier.testTag("monitor_na_${metric.csv}"))
                Text(whyText(why), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 2, overflow = TextOverflow.Ellipsis)
            } else Text(value, style = MaterialTheme.typography.bodyMedium)
        }
        val now = mon.latestSeconds()
        Canvas(Modifier.weight(1f).height(34.dp)) {
            drawLine(grid, Offset(0f, size.height - 1), Offset(size.width, size.height - 1))
            var lo = Double.POSITIVE_INFINITY
            var hi = Double.NEGATIVE_INFINITY
            for (v in values) if (!v.isNaN()) { lo = minOf(lo, v); hi = maxOf(hi, v) }
            if (percent) { lo = 0.0; hi = maxOf(100.0, hi) }
            else if (hi > lo) { val pad = (hi - lo) * 0.1; lo -= pad; hi += pad } else { lo -= 1; hi += 1 }
            val step = size.width / (values.size - 1)
            // markers: a tick per load / run start or end within the minute
            for (m in mon.markers) {
                val dt = now - m.seconds
                if (dt < 0 || dt > values.size - 1) continue
                val x = size.width - (dt.toFloat() * step)
                drawLine(markColor, Offset(x, 0f), Offset(x, size.height), strokeWidth = if (m.event.endsWith("start")) 2f else 1f)
            }
            if (lo.isInfinite()) return@Canvas
            val path = Path()
            var started = false
            for (i in values.indices) {
                val v = values[i]
                if (v.isNaN()) { started = false; continue }
                val x = i * step
                val y = (size.height - 2) * (1 - ((v - lo) / (hi - lo)).toFloat()) + 1
                if (!started) { path.moveTo(x, y); started = true } else path.lineTo(x, y)
            }
            drawPath(path, color, style = Stroke(width = 2f))
        }
    }
}

/** The Diagnostics tab's monitor section. */
@Composable
fun MonitorPanel(mon: ResourceMonitor) {
    val platform = LocalPlatform.current
    var saved by remember { mutableStateOf<String?>(null) }
    mon.tick
    mon.markerTick
    Section(tr("monitor.title"), modifier = Modifier.testTag("monitor_panel")) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(tr("monitor.overlay"), Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
            Switch(mon.overlay, { mon.overlay = it }, modifier = Modifier.testTag("monitor_overlay_switch"))
        }
        Text(tr("monitor.note"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(8.dp))
        val total = mon.latest(Metric.RamTotal)
        val avail = mon.latest(Metric.RamAvail)
        val cpuCore = mon.latest(Metric.CpuAppCore)
        SparkRow(mon, tr("monitor.cpu"), Metric.CpuApp,
            "${num(mon.latest(Metric.CpuApp))}% (${tr("monitor.oneCore", num(cpuCore))})", percent = true)
        SparkRow(mon, tr("monitor.cpuFreq"), Metric.CpuFreqMax, "${num(mon.latest(Metric.CpuFreqMax))} MHz")
        SparkRow(mon, tr("monitor.gpu"), Metric.GpuBusy, "${num(mon.latest(Metric.GpuBusy))}% " + tr("monitor.mean5hz"), percent = true)
        SparkRow(mon, tr("monitor.gpuActive"), Metric.GpuActive, "${num(mon.latest(Metric.GpuActive))}%", percent = true)
        SparkRow(mon, tr("monitor.gpuClock"), Metric.GpuMhz,
            "${tr("monitor.mean")} ${gpuClock(mon.latest(Metric.GpuMhz))} · ${tr("monitor.peak")} ${gpuClock(mon.latest(Metric.GpuPeakMhz))}" +
                " / ${tr("monitor.max")} ${num(mon.latest(Metric.GpuMaxMhz))} MHz")
        SparkRow(mon, tr("monitor.appRss"), Metric.AppRss, "${num(mon.latest(Metric.AppRss))} MB" +
            mon.latest(Metric.AppPss).let { if (it.isNaN()) "" else " · PSS ${num(it)} MB" } +
            mon.latest(Metric.AppNativeHeap).let { if (it.isNaN()) "" else " · native ${num(it)} MB" })
        SparkRow(mon, tr("monitor.gpuMem"), Metric.GpuAppMem, "${num(mon.gpuMemMb())} MB" +
            mon.latest(Metric.GpuTotalMem).let { if (it.isNaN()) "" else " (${tr("monitor.gpuTotal")} ${num(it)} MB)" },
            alt = Metric.VkUsage)
        SparkRow(mon, tr("monitor.ramAvail"), Metric.RamAvail, "${gb(avail)} / ${gb(total)} GB")
        SparkRow(mon, tr("monitor.battery"), Metric.BatteryTemp, "${num(mon.latest(Metric.BatteryTemp), 1)}°C" +
            mon.latest(Metric.ThermalStatus).let { if (it.isNaN()) "" else " · ${tr("monitor.thermal.${it.toInt().coerceIn(0, 6)}")}" } +
            mon.latest(Metric.ThermalHeadroom).let { if (it.isNaN()) "" else " · ${tr("monitor.headroom", num(it, 2))}" })
        Spacer(Modifier.height(6.dp))
        // The Vulkan budget and vAi's own pool: what the driver says this process holds on the GPU.
        Text(tr("monitor.vk"), style = MaterialTheme.typography.labelMedium)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
            val vkWhy = mon.unavailable[Metric.VkUsage]
            if (vkWhy != null) Unreadable(vkWhy)
            else Text("${num(mon.latest(Metric.VkUsage))} / ${num(mon.latest(Metric.VkBudget))} MB",
                style = MaterialTheme.typography.bodySmall)
            Text("· ${tr("monitor.pool")} ${num(mon.latest(Metric.VaiPool), 1)} MB", style = MaterialTheme.typography.bodySmall)
        }
        mon.unavailable[Metric.VkUsage]?.let {
            Text(whyText(it), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        Text(tr(if (mon.npu?.code == "denied") "monitor.npu.denied" else "monitor.npu.unused"),
            style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(top = 4.dp).testTag("monitor_npu"))
        val recent = mon.markers.takeLast(4)
        if (recent.isNotEmpty()) {
            val names = mapOf("load_start" to tr("monitor.ev.load_start"), "load_end" to tr("monitor.ev.load_end"),
                "run_start" to tr("monitor.ev.run_start"), "run_end" to tr("monitor.ev.run_end"))
            Text(tr("monitor.markers") + " " + recent.joinToString(" · ") {
                "${it.task} ${names[it.event] ?: it.event} (${ResourceMonitor.fmt(mon.seconds() - it.seconds, 0)} s)"
            }, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.tertiary,
                modifier = Modifier.padding(top = 4.dp).testTag("monitor_markers"))
        }
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { saved = platform.saveMonitorCsv(mon.csv()) }, modifier = Modifier.testTag("monitor_export")) {
                Text(tr("monitor.export"))
            }
            if (platform.canShare) OutlinedButton(onClick = { platform.share(mon.csv()) }, modifier = Modifier.testTag("monitor_share")) {
                Text(tr("monitor.share"))
            }
        }
        saved?.let { Text(tr("monitor.saved", it), style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag("monitor_saved")) }
    }
}

