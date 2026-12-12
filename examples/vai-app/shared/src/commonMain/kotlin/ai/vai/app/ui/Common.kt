/*=============================================================================
  Written by   (contributor)
  UI           (From examples/android-vla.) Pieces the screens share: section cards, list rows (leading
               icon, label in the body font, value right-aligned), status
               badges, the per-dimension sparkline, and the phone's
               photo-and-panel column (PhoneLayout: Vision, Face swap). Spacing is on an 8 dp
               grid; every colour comes from the theme (Theme.kt).
=============================================================================*/

package ai.vai.app.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ElevatedCard
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** A titled card; the screens stack these with 16 dp between them. */
@Composable
fun Section(
    title: String,
    modifier: Modifier = Modifier,
    icon: ImageVector? = null,
    action: (@Composable () -> Unit)? = null,
    content: @Composable () -> Unit,
) {
    ElevatedCard(
        modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
        colors = CardDefaults.elevatedCardColors(containerColor = MaterialTheme.colorScheme.surfaceContainerLow),
    ) {
        Column(Modifier.padding(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (icon != null) {
                    Icon(icon, null, Modifier.size(20.dp), tint = MaterialTheme.colorScheme.primary)
                    Spacer(Modifier.width(8.dp))
                }
                Text(title, Modifier.weight(1f), style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold)
                action?.invoke()
            }
            Spacer(Modifier.height(8.dp))
            content()
        }
    }
}

/**
 * One row: an optional leading icon, the label in the body font, the value right-aligned
 * (tabular digits), coloured by [good] (ok / bad / neutral).
 */
@Composable
fun KeyValue(key: String, value: String, good: Boolean? = null, icon: ImageVector? = null) {
    Row(
        Modifier.fillMaxWidth().heightIn(min = 32.dp).padding(vertical = 2.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (icon != null) {
            Icon(icon, null, Modifier.size(18.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.width(12.dp))
        }
        Text(key, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.width(12.dp))
        Text(
            value,
            Modifier.weight(1f),
            style = MaterialTheme.typography.bodyMedium,
            textAlign = TextAlign.End,
            fontWeight = if (good != null) FontWeight.Medium else FontWeight.Normal,
            color = statusColor(good),
        )
    }
}

/** A small rounded badge: ok (tertiary), bad (error) or neutral (secondary). */
@Composable
fun Badge(text: String, good: Boolean? = null, modifier: Modifier = Modifier) {
    val (bg, fg) = when (good) {
        true -> MaterialTheme.colorScheme.tertiaryContainer to MaterialTheme.colorScheme.onTertiaryContainer
        false -> MaterialTheme.colorScheme.errorContainer to MaterialTheme.colorScheme.onErrorContainer
        null -> MaterialTheme.colorScheme.secondaryContainer to MaterialTheme.colorScheme.onSecondaryContainer
    }
    Surface(color = bg, shape = RoundedCornerShape(8.dp), modifier = modifier) {
        Text(text, Modifier.padding(horizontal = 8.dp, vertical = 2.dp), style = MaterialTheme.typography.labelMedium,
            color = fg)
    }
}

/**
 * One dimension of the chunk over its steps: the line, the max at the top of the axis and the
 * min at the bottom, and, when zero is in range, a dashed zero line labelled "0" at its height.
 */
@Composable
fun DimPlot(label: String, values: List<Float>, modifier: Modifier = Modifier) {
    val line = MaterialTheme.colorScheme.primary
    val axis = MaterialTheme.colorScheme.outline
    val zeroColor = MaterialTheme.colorScheme.outlineVariant
    val small = MaterialTheme.typography.labelSmall.copy(fontSize = 10.sp, lineHeight = 12.sp)
    val lo0 = values.minOrNull() ?: 0f
    val hi0 = values.maxOrNull() ?: 0f
    var lo = lo0
    var hi = hi0
    if (hi - lo < 1e-6f) { lo -= 0.5f; hi += 0.5f }
    val plotH = 56.dp
    val inset = 6.dp
    // The y of a value, in dp from the top of the plot.
    fun y(v: Float) = inset + (plotH - inset * 2) * (1f - (v - lo) / (hi - lo))
    Column(modifier.padding(horizontal = 2.dp, vertical = 4.dp)) {
        Text(label, style = MaterialTheme.typography.labelMedium, fontWeight = FontWeight.SemiBold)
        Row {
            Box(Modifier.width(34.dp).height(plotH)) {
                @Composable
                fun at(v: Float, text: String) = Text(text, Modifier.offset(y = y(v) - 6.dp), style = small, color = axis,
                    maxLines = 1)
                at(hi0, fmt2(hi0))
                at(lo0, fmt2(lo0))
                val zeroY = y(0f)
                if (lo0 < 0f && hi0 > 0f && zeroY - y(hi0) > 12.dp && y(lo0) - zeroY > 12.dp) at(0f, "0")
            }
            Canvas(Modifier.weight(1f).height(plotH)) {
                if (values.isEmpty()) return@Canvas
                fun py(v: Float) = y(v).toPx()
                drawLine(axis, Offset(0f, 0f), Offset(0f, size.height), strokeWidth = 2f)
                if (lo < 0f && hi > 0f) drawLine(zeroColor, Offset(0f, py(0f)), Offset(size.width, py(0f)),
                    strokeWidth = 2f, pathEffect = PathEffect.dashPathEffect(floatArrayOf(8f, 6f)))
                val step = (size.width - 6f) / (values.size - 1).coerceAtLeast(1)
                val path = Path()
                values.forEachIndexed { i, v -> if (i == 0) path.moveTo(4f, py(v)) else path.lineTo(4f + i * step, py(v)) }
                drawPath(path, line, style = Stroke(4f))
                values.forEachIndexed { i, v -> drawCircle(line, 4.5f, Offset(4f + i * step, py(v))) }
            }
        }
    }
}

/** 2 decimals, no "-0.00". */
fun fmt2(x: Float): String = if (kotlin.math.abs(x) < 0.005f) "0.00" else fixed(x.toDouble(), 2)

/** [x] with [digits] decimals (common code has no String.format). */
fun fixed(x: Double, digits: Int): String {
    var scale = 1L
    repeat(digits) { scale *= 10 }
    val n = kotlin.math.round(kotlin.math.abs(x) * scale).toLong()
    val sign = if (x < 0 && n != 0L) "-" else ""
    if (digits == 0) return sign + n
    val frac = (n % scale).toString().padStart(digits, '0')
    return "$sign${n / scale}.$frac"
}

fun mib(bytes: Long): String = when {
    bytes < 0 -> "?"
    bytes >= 1L shl 30 -> fixed(bytes / 1073741824.0, 1) + " GiB"
    else -> fixed(bytes / 1048576.0, 0) + " MiB"
}

/**
 * The phone's column: [top] and [tools] at their own height, [photo] gets what is left after
 * [minPanel] (within [minPhoto]..[maxPhoto]), and [panel] the rest.
 */
@Composable
internal fun PhoneLayout(
    top: @Composable () -> Unit, photo: @Composable () -> Unit, tools: @Composable () -> Unit, panel: @Composable () -> Unit,
    maxPhoto: androidx.compose.ui.unit.Dp, minPhoto: androidx.compose.ui.unit.Dp, minPanel: androidx.compose.ui.unit.Dp,
    modifier: Modifier,
) {
    androidx.compose.ui.layout.Layout(contents = listOf(top, photo, tools, panel), modifier = modifier) { (topM, photoM, toolsM, panelM), c ->
        val w = c.maxWidth
        val h = c.maxHeight
        val free = androidx.compose.ui.unit.Constraints(minWidth = w, maxWidth = w, maxHeight = h)
        val tops = topM.map { it.measure(free) }
        val toolsP = toolsM.map { it.measure(free) }
        val fixed = tops.sumOf { it.height } + toolsP.sumOf { it.height }
        val photoH = (h - fixed - minPanel.roundToPx()).coerceIn(minPhoto.roundToPx(), maxPhoto.roundToPx())
        val photos = photoM.map { it.measure(androidx.compose.ui.unit.Constraints.fixed(w, photoH)) }
        val panelH = (h - fixed - photoH).coerceAtLeast(0)
        val panels = panelM.map { it.measure(androidx.compose.ui.unit.Constraints.fixed(w, panelH)) }
        layout(w, h) {
            var y = 0
            for (pl in tops) { pl.place(0, y); y += pl.height }
            for (pl in photos) pl.place(0, y)
            y += photoH
            for (pl in toolsP) { pl.place(0, y); y += pl.height }
            for (pl in panels) pl.place(0, y)
        }
    }
}
