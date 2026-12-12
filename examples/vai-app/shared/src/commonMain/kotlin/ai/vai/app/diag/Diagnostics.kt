/*=============================================================================
  Written by   (contributor)
  Diagnostics  What the app runs on: the Vulkan device and driver, FP16
               support, memory heaps, vAi's own device, the native library
               and the process's memory. The platform collects the rows (on
               the desktop from libvai_app's JSON); the tab only shows them.
=============================================================================*/

package ai.vai.app.diag

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** One row: [good] colours the value (true ok, false bad, null neutral). */
data class DiagRow(val key: String, val value: String, val good: Boolean? = null)

data class DiagSection(val title: String, val rows: List<DiagRow>)

fun interface DiagnosticsSource {
    fun collect(): List<DiagSection>
}

class DiagnosticsViewModel(
    private val source: DiagnosticsSource,
    private val scope: CoroutineScope,
    private val worker: CoroutineDispatcher,
) {
    var sections by mutableStateOf<List<DiagSection>>(emptyList())
        private set
    var loading by mutableStateOf(false)
        private set
    var error by mutableStateOf<String?>(null)
        private set

    fun refresh(): Job = scope.launch {
        loading = true
        error = null
        try {
            sections = withContext(worker) { source.collect() }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            error = e.message ?: e.toString()
        } finally {
            loading = false
        }
    }
}
