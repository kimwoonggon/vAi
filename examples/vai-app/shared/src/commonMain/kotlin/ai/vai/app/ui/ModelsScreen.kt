/*=============================================================================
  Written by   (contributor)
  UI           The Models tab: two dropdowns (category, then a model of it;
               both remembered) and one compact card for the chosen model:
               name and status chip (not installed / downloading x% / installed
               / verified), size on disk, FP16 GPU memory against the phone's
               budget, precision, the licence in one line, and the actions
               (download or prepare, cancel, SHA-256 check, delete after a
               confirmation). The long text (repository, vAi port, memory
               formula, licence notes, install step, folder) sits in a
               collapsed "Details". VLAs are listed as coming, not offered.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.i18n.tr
import ai.vai.app.model.MemoryBudget
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.ModelsViewModel
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CloudDownload
import androidx.compose.material.icons.outlined.Delete
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.Lock
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Verified
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

@Composable
fun ModelsScreen(vm: ModelsViewModel) {
    LaunchedEffect(Unit) { vm.refresh() }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())) {
        ScreenTitle(tr("models.title"), subtitle = {
            Text(tr("models.used", mib(vm.usedBytes)) + " · " + tr("models.free", mib(vm.freeBytes)),
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.testTag("models_used"))
        }) {
            IconButton(onClick = { vm.refresh() }) { Icon(Icons.Outlined.Refresh, tr("common.refresh")) }
        }
        // The models in memory now, with Unload (across the tabs); shown when empty too, so it is
        // clear where unloading is.
        LocalResidency.current?.let { r -> ResidencySection(r) }
        Row(Modifier.widthIn(max = 900.dp).fillMaxWidth().padding(horizontal = 16.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            CategoryDropdown(vm.category, { vm.selectCategory(it) }, Modifier.weight(1f))
            ModelDropdown(vm.inCategory, vm.selectedId, { vm.selectModel(it) }, tagPrefix = "models_pick",
                modifier = Modifier.weight(1.4f), selectablePending = true)
        }
        vm.selected?.let { ModelCard(vm, it) }
        Spacer(Modifier.height(16.dp))
    }
    vm.pendingDelete?.let { spec ->
        val dir = vm.states[spec.id]?.dir ?: ""
        AlertDialog(
            onDismissRequest = { vm.dismissDelete() },
            title = { Text(tr("models.delete.title", spec.displayName)) },
            text = { Text(tr("models.delete.body", dir, mib(vm.states[spec.id]?.bytesPresent ?: 0))) },
            confirmButton = {
                TextButton(onClick = { vm.confirmDelete() }, modifier = Modifier.testTag("models_delete_confirm")) {
                    Text(tr("common.delete"), color = MaterialTheme.colorScheme.error)
                }
            },
            dismissButton = { TextButton(onClick = { vm.dismissDelete() }) { Text(tr("common.cancel")) } },
        )
    }
}

/** The status chip's text and colour (true good, false bad, null neutral). */
@Composable
private fun status(vm: ModelsViewModel, m: ModelSpec): Pair<String, Boolean?> {
    val state = vm.states[m.id]
    val progress = vm.progress(m)
    return when {
        m.pendingReason != null -> tr("models.status.coming") to null
        progress != null -> tr("models.status.downloading", (progress * 100).roundToInt()) to null
        state == null -> "…" to null
        state.verified == false -> tr("models.state.mismatch") to false
        state.complete && state.verified == true -> tr("models.status.verified") to true
        state.complete -> tr("models.status.installed") to true
        state.bytesPresent > 0 -> tr("models.state.partial", mib(state.bytesPresent)) to null
        else -> tr("models.status.none") to null
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ModelCard(vm: ModelsViewModel, m: ModelSpec) {
    val state = vm.states[m.id]
    val transfer = vm.transfers[m.id]
    val (statusText, statusGood) = status(vm, m)
    Section(m.displayName, modifier = Modifier.widthIn(max = 900.dp).testTag("model_card_${m.id}"), action = {
        Badge(statusText, good = statusGood, modifier = Modifier.testTag("model_status_${m.id}"))
    }) {
        ResidentOnCard(m.id)
        val pending = m.pendingReason
        if (pending != null) {
            Text(pending, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag("model_pending_${m.id}"))
            KeyValue(tr("models.k.source"), m.vaiSource)
            return@Section
        }
        val onDisk = state?.bytesPresent ?: 0
        KeyValue(tr("models.k.disk"), when {
            onDisk > 0 -> mib(onDisk)
            m.files.isNotEmpty() -> tr("models.size", mib(m.downloadBytes))
            else -> "—"
        })
        val fits = MemoryBudget.fitsPhone(m)
        KeyValue(tr("models.k.memory"), mib(MemoryBudget.total(m, true)))
        Badge(tr(if (fits) "models.phone.ok" else "models.phone.over"), good = fits)
        Spacer(Modifier.height(4.dp))
        KeyValue(tr("models.k.precision"), if (m.supportsFp32) "FP16 · FP32" else "FP16")
        KeyValue(tr("models.k.licence"), m.licence.name, good = if (m.licence.acceptedByTeam) null else false)
        m.gatedOriginal?.let {
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.testTag("model_gated_${m.id}")) {
                Icon(Icons.Outlined.Lock, null, Modifier.size(14.dp), tint = MaterialTheme.colorScheme.secondary)
                Spacer(Modifier.width(6.dp))
                Text(tr(if (m.files.isEmpty()) "models.gated.short.prepare" else "models.gated.short"),
                    style = MaterialTheme.typography.bodySmall)
            }
        }
        if (transfer != null) {
            LinearProgressIndicator(progress = { transfer.fraction }, modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp))
            Text(tr("models.transfer", transfer.file, mib(transfer.done), mib(transfer.total)), style = MaterialTheme.typography.bodySmall)
        }
        vm.freed[m.id]?.let { Text(tr("models.freed", mib(it)), style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.testTag("models_freed_${m.id}")) }
        vm.errors[m.id]?.let { Text(tr("common.error", it), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
        Spacer(Modifier.height(8.dp))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (transfer != null) {
                OutlinedButton(onClick = { vm.cancel(m) }, modifier = Modifier.testTag("models_cancel_${m.id}")) { Text(tr("models.cancel")) }
            } else {
                if (state?.complete != true) Button(onClick = { vm.download(m) }, modifier = Modifier.testTag("models_download_${m.id}")) {
                    Icon(Icons.Outlined.CloudDownload, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp))
                    Text(tr(when { m.installStep != null -> "models.prepare"; onDisk > 0 -> "models.resume"; else -> "models.download" }))
                }
                if (onDisk > 0) {
                    OutlinedButton(onClick = { vm.verify(m) }, modifier = Modifier.testTag("models_verify_${m.id}")) {
                        Icon(Icons.Outlined.Verified, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("models.verify"))
                    }
                    OutlinedButton(onClick = { vm.askDelete(m) }, colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error),
                        modifier = Modifier.testTag("models_delete_${m.id}")) {
                        Icon(Icons.Outlined.Delete, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("models.delete"))
                    }
                }
            }
        }
        Details(vm, m)
    }
}

@Composable
private fun Details(vm: ModelsViewModel, m: ModelSpec) {
    var open by remember(m.id) { mutableStateOf(false) }
    TextButton(onClick = { open = !open }, modifier = Modifier.testTag("model_details_${m.id}")) {
        Icon(if (open) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore, null, Modifier.size(18.dp))
        Spacer(Modifier.width(4.dp)); Text(tr("models.details"))
    }
    if (!open) return
    Column {
        val small = MaterialTheme.typography.bodySmall
        val dim = MaterialTheme.colorScheme.onSurfaceVariant
        if (m.files.isNotEmpty()) {
            KeyValue(tr("models.k.repo"), tr("models.repo", m.repo, m.revision.take(8)))
            KeyValue(tr("models.k.download"), mib(m.downloadBytes))
        }
        KeyValue(tr("models.k.source"), m.vaiSource)
        Text(tr("models.memory", mib(MemoryBudget.total(m, true)), mib(MemoryBudget.weights(m, true)),
            mib(MemoryBudget.kvCache(m, m.defaultContext)), m.defaultContext), style = small, color = dim)
        if (m.licence.note.isNotEmpty()) Text(m.licence.note, style = small, color = dim)
        m.gatedOriginal?.let { Text(if (m.files.isEmpty()) tr("models.gated.token") else tr("models.gated", it), style = small, color = dim) }
        m.installStep?.let {
            KeyValue(tr("models.k.install"), tr("models.install.prepare"))
            Text(it, style = small, color = dim, modifier = Modifier.testTag("model_install_${m.id}"))
        }
        vm.states[m.id]?.dir?.let { KeyValue(tr("models.k.folder"), it) }
    }
}
