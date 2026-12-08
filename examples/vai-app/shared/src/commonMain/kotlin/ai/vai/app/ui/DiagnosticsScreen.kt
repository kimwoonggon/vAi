/*=============================================================================
  Written by   (contributor)
  UI           The Diagnostics tab: the platform's sections (Vulkan device
               and driver, FP16, memory heaps, vAi's device, native library,
               process memory) as cards of key / value rows.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.i18n.tr
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp

@Composable
fun DiagnosticsScreen(vm: DiagnosticsViewModel) {
    LaunchedEffect(Unit) { if (vm.sections.isEmpty()) vm.refresh() }
    Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).testTag("diag_screen")) {
        ScreenTitle(tr("diag.title")) {
            IconButton(onClick = { vm.refresh() }, enabled = !vm.loading) { Icon(Icons.Outlined.Refresh, tr("common.refresh")) }
        }
        if (vm.loading) {
            LinearProgressIndicator(Modifier.padding(horizontal = 24.dp))
            Text(tr("diag.loading"), Modifier.padding(horizontal = 24.dp), style = MaterialTheme.typography.bodySmall)
        }
        LocalResidency.current?.let { ResidencySection(it) }
        LocalMonitor.current?.let { MonitorPanel(it) }
        vm.error?.let { Text(tr("common.error", it), Modifier.padding(horizontal = 24.dp), color = MaterialTheme.colorScheme.error) }
        for (s in vm.sections) Section(s.title) {
            for (r in s.rows) KeyValue(r.key, r.value, good = r.good)
        }
        Spacer(Modifier.height(16.dp))
    }
}
