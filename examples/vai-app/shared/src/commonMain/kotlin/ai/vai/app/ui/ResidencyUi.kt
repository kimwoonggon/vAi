/*=============================================================================
  Written by   (contributor)
  UI           The models in memory, across the tabs: the "not enough memory"
               question before a load (which loaded models to unload, LRU
               pre-checked; a running one says so and is cancelled first),
               the list with Unload per model and Unload all (the sheet, the
               Models tab, Diagnostics), the policy setting, and the notice
               when models were unloaded for the user.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.i18n.tr
import ai.vai.app.residency.Decision
import ai.vai.app.residency.ModelResidency
import ai.vai.app.residency.Policy
import ai.vai.app.residency.Resident
import ai.vai.app.residency.Slot
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Checkbox
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp

val LocalResidency = staticCompositionLocalOf<ModelResidency?> { null }

/** MB (MiB) in the units the catalog's "4.5 GB" budget uses (4500 MiB). */
fun gbText(mb: Double): String = ai.vai.app.monitor.ResourceMonitor.fmt(mb / 1000.0, 1) + " GB"

@Composable
private fun sourceText(r: Resident) = tr("residency.source.${r.source}")

/** "SAM 3.1 · FP16 · 3.1 GB (measured) · Vision tab" */
@Composable
fun residentLine(r: Resident): String =
    "${r.spec.displayName} · ${if (r.fp16) "FP16" else "FP32"} · ${gbText(r.footprintMb)} (${sourceText(r)}) · ${tr("residency.tab", tr(r.slot.key))}"

/** "2 models · 5.1 GB" for the strip and the chip. */
@Composable
fun residencySummary(r: ModelResidency): String =
    if (r.residents.isEmpty()) tr("residency.none") else tr("residency.summary", r.residents.size.toString(), gbText(r.totalMb))

/** Every loaded model with Unload, then Unload all and the policy. */
@Composable
fun ResidentList(r: ModelResidency, showPolicy: Boolean = true, modifier: Modifier = Modifier) {
    Column(modifier.testTag("residency_list")) {
        val list = r.residents.asReversed()   // most recently used first
        if (list.isEmpty()) Text(tr("residency.empty"), style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        for (res in list) {
            Row(Modifier.fillMaxWidth().padding(vertical = 4.dp).testTag("residency_row_${res.slot.name}"),
                verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(residentLine(res), style = MaterialTheme.typography.bodyMedium)
                    if (res.busy) Text(tr("residency.running"), style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.tertiary)
                }
                OutlinedButton(onClick = { r.unload(res.slot) }, enabled = !res.busy,
                    modifier = Modifier.testTag("residency_unload_${res.slot.name}")) { Text(tr("residency.unload")) }
            }
        }
        if (list.size > 1) {
            OutlinedButton(onClick = { r.unloadEverything() }, enabled = list.none { it.busy },
                modifier = Modifier.padding(top = 4.dp).testTag("residency_unload_all")) { Text(tr("residency.unloadAll")) }
        }
        if (showPolicy) {
            Spacer(Modifier.height(8.dp))
            Text(tr("residency.policy"), style = MaterialTheme.typography.labelLarge)
            for (p in Policy.entries) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.testTag("residency_policy_${p.key}")) {
                    RadioButton(r.policy == p, { r.changePolicy(p) })
                    Text(tr("residency.policy.${p.key}"), style = MaterialTheme.typography.bodyMedium)
                }
            }
            Text(tr("residency.policy.note", gbText(r.reserveMb),
                if (r.gpuBudgetMb.isInfinite()) "—" else gbText(r.gpuBudgetMb)),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

/** The question, the sheet and the notice: drawn over every tab. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ResidencyOverlays(r: ModelResidency) {
    r.request?.let { req ->
        val checked = remember(req) { mutableStateListOf<Slot>().apply { addAll(req.suggested) } }
        val busyChecked = req.others.any { it.busy && it.slot in checked }
        AlertDialog(
            onDismissRequest = { r.answer(Decision.Cancel) },
            modifier = Modifier.testTag("residency_dialog"),
            title = { Text(tr("residency.ask.title")) },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    val first = req.others.firstOrNull { it.slot in req.suggested } ?: req.others.firstOrNull()
                    Text(if (first != null) tr("residency.ask.body", first.spec.displayName, gbText(first.footprintMb),
                        tr("residency.tab", tr(first.slot.key)), req.spec.displayName) else tr("residency.ask.bodyNone", req.spec.displayName),
                        style = MaterialTheme.typography.bodyMedium)
                    Text(tr("residency.ask.numbers", gbText(req.needMb), gbText(maxOf(0.0, req.freeMb))),
                        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(top = 4.dp, bottom = 4.dp))
                    for (o in req.others) {
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()
                            .clickable { if (o.slot in checked) checked -= o.slot else checked += o.slot }
                            .testTag("residency_check_${o.slot.name}")) {
                            Checkbox(o.slot in checked, { on -> if (on) checked += o.slot else checked -= o.slot })
                            Column {
                                Text(residentLine(o), style = MaterialTheme.typography.bodyMedium)
                                if (o.busy) Text(tr("residency.running.cancel"), style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.error)
                            }
                        }
                    }
                    if (busyChecked) Text(tr("residency.ask.busyWarning"), color = MaterialTheme.colorScheme.error,
                        style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag("residency_busy_warning"))
                }
            },
            confirmButton = {
                TextButton(onClick = { r.answer(Decision.UnloadThenLoad(checked.toSet())) }, enabled = checked.isNotEmpty(),
                    modifier = Modifier.testTag("residency_unload_and_load")) {
                    Text(tr(if (busyChecked) "residency.ask.cancelUnloadLoad" else "residency.ask.unloadLoad"))
                }
            },
            dismissButton = {
                Row {
                    TextButton(onClick = { r.answer(Decision.LoadAnyway) }, modifier = Modifier.testTag("residency_load_anyway")) {
                        Text(tr("residency.ask.anyway"), color = MaterialTheme.colorScheme.error)
                    }
                    TextButton(onClick = { r.answer(Decision.Cancel) }, modifier = Modifier.testTag("residency_cancel")) {
                        Text(tr("residency.ask.cancel"))
                    }
                }
            },
        )
    }
    if (r.sheetOpen) {
        ModalBottomSheet(onDismissRequest = { r.sheetOpen = false },
            sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true), modifier = Modifier.testTag("residency_sheet")) {
            Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).navigationBarsPadding()
                .padding(horizontal = 24.dp).padding(bottom = 24.dp)) {
                Text(tr("residency.title"), style = MaterialTheme.typography.titleMedium)
                Text(residencySummary(r), style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(bottom = 8.dp))
                ResidentList(r)
            }
        }
    }
    r.notice?.let { key ->
        val args = r.noticeArgs
        LaunchedEffect(key, args) { kotlinx.coroutines.delay(5000); if (r.notice == key) r.notice = null }
        Box(Modifier.fillMaxSize().padding(bottom = 96.dp), contentAlignment = Alignment.BottomCenter) {
            Surface(color = MaterialTheme.colorScheme.inverseSurface, shape = MaterialTheme.shapes.medium,
                modifier = Modifier.padding(horizontal = 16.dp).testTag("residency_notice")) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(start = 16.dp, end = 4.dp)) {
                    Text(tr(key, *args.toTypedArray()), color = MaterialTheme.colorScheme.inverseOnSurface,
                        style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f, fill = false).padding(vertical = 12.dp))
                    TextButton(onClick = { r.notice = null }) { Text(tr("residency.ok"), color = MaterialTheme.colorScheme.inversePrimary) }
                }
            }
        }
    }
}

/** The Models tab's and Diagnostics' card. */
@Composable
fun ResidencySection(r: ModelResidency) {
    ResidencySectionBody(r)
}

/**
 * A model card's memory line: where [specId] is held now (which tab, how much) and "메모리에서
 * 내리기" for each; nothing when it is not in memory.
 */
@Composable
fun ResidentOnCard(specId: String) {
    val r = LocalResidency.current ?: return
    for (res in r.residents.filter { it.spec.id == specId }) {
        Row(Modifier.fillMaxWidth().padding(vertical = 2.dp).testTag("model_resident_${specId}_${res.slot.name}"),
            verticalAlignment = Alignment.CenterVertically) {
            Text(tr("residency.onCard", tr(res.slot.key), gbText(res.footprintMb), if (res.fp16) "FP16" else "FP32"),
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.primary, modifier = Modifier.weight(1f))
            OutlinedButton(onClick = { r.unload(res.slot) }, enabled = !res.busy,
                modifier = Modifier.testTag("model_unload_${specId}_${res.slot.name}")) { Text(tr("residency.unloadFromMemory")) }
        }
    }
}

/** "메모리에서 내리기" for what [slot] holds, through the registry; nothing when it holds nothing. */
@Composable
fun UnloadSlotButton(slot: ai.vai.app.residency.Slot, modifier: Modifier = Modifier) {
    val r = LocalResidency.current ?: return
    val res = r.residents.firstOrNull { it.slot == slot } ?: return
    androidx.compose.material3.TextButton(onClick = { r.unload(slot) }, enabled = !res.busy,
        modifier = modifier.testTag("unload_${slot.name}")) { Text(tr("residency.unload")) }
}

@Composable
private fun ResidencySectionBody(r: ModelResidency) {
    Section(tr("residency.title"), modifier = Modifier.testTag("residency_section")) {
        Text(residencySummary(r), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(4.dp))
        ResidentList(r)
    }
}

