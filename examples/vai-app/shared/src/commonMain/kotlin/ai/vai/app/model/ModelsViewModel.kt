/*=============================================================================
  Written by   (contributor)
  Models       The Models tab: per model, what is on disk, a download with
               progress and cancel (resumable; every file checked by SHA-256
               against the catalog), a full re-check, and delete behind a
               confirmation. The platform's ModelStore does the I/O.
=============================================================================*/

package ai.vai.app.model

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** On-disk state of one model. */
data class InstallState(
    val bytesPresent: Long = 0,
    val complete: Boolean = false,       // every file there at its catalog size
    val verified: Boolean? = null,       // SHA-256 checked this session: true / false (mismatch) / null (not yet)
    val dir: String = "",
)

fun interface CancelCheck {
    fun cancelled(): Boolean
}

interface ModelStore {
    fun state(spec: ModelSpec): InstallState
    fun dir(spec: ModelSpec): String

    /** Downloads what is missing (resuming partial files) and checks each by SHA-256. Throws on failure. */
    fun download(spec: ModelSpec, onProgress: (file: String, done: Long, total: Long) -> Unit, cancel: CancelCheck)

    /** SHA-256 of every file against the catalog; the names that do not match (or are missing). */
    fun verify(spec: ModelSpec, onProgress: (file: String, done: Long, total: Long) -> Unit, cancel: CancelCheck): List<String>

    fun delete(spec: ModelSpec)

    /** Free space where the models go, bytes (-1 unknown). */
    fun freeBytes(): Long
}

data class Transfer(
    val kind: String,          // download | verify
    val file: String = "",
    val done: Long = 0,
    val total: Long = 0,
) {
    val fraction: Float get() = if (total > 0) (done.toDouble() / total).toFloat() else 0f
}

class ModelsViewModel(
    private val store: ModelStore,
    private val scope: CoroutineScope,
    private val io: CoroutineDispatcher,
    val models: List<ModelSpec> = ModelCatalog.all,
    private val prefs: Prefs = MemoryPrefs(),
    /** What the tab lists (the installable models and the VLAs to come). */
    val catalog: List<ModelSpec> = models + ModelCatalog.upcomingVla,
) {
    /** The two dropdowns: a category, then one of its models (both remembered). */
    var category by mutableStateOf(prefs.get(KEY_CATEGORY)?.let { c -> Task.entries.firstOrNull { it.name == c } } ?: Task.VISION)
        private set
    var selectedId by mutableStateOf(
        prefs.get(KEY_MODEL)?.takeIf { id -> catalog.any { it.id == id && it.task == category } }
            ?: catalog.firstOrNull { it.task == category }?.id,
    )
        private set
    val inCategory: List<ModelSpec> get() = catalog.filter { it.task == category }
    val selected: ModelSpec? get() = catalog.firstOrNull { it.id == selectedId }

    fun selectCategory(task: Task) {
        if (task == category) return
        category = task
        prefs.put(KEY_CATEGORY, task.name)
        val first = catalog.firstOrNull { it.task == task } ?: return
        selectedId = first.id
        prefs.put(KEY_MODEL, first.id)
    }

    fun selectModel(id: String) {
        val spec = catalog.firstOrNull { it.id == id } ?: return
        if (spec.task != category) { category = spec.task; prefs.put(KEY_CATEGORY, spec.task.name) }
        selectedId = id
        prefs.put(KEY_MODEL, id)
    }

    /** Download progress 0..1 of a model being fetched or prepared, else null. */
    fun progress(spec: ModelSpec): Float? = transfers[spec.id]?.fraction

    val states = mutableStateMapOf<String, InstallState>()
    val transfers = mutableStateMapOf<String, Transfer>()
    val errors = mutableStateMapOf<String, String>()
    var pendingDelete by mutableStateOf<ModelSpec?>(null)
    /** Bytes the last delete of each model gave back (shown on its card until it is downloaded again). */
    val freed = mutableStateMapOf<String, Long>()
    /**
     * Called before a model's files go: the app unloads its engine there (a loaded model's
     * files must not vanish under it). Returns false to refuse (e.g. it is generating).
     */
    var beforeDelete: suspend (ModelSpec) -> Boolean = { true }
    /** Disk the listed models take, partial downloads included. */
    val usedBytes: Long get() = models.sumOf { states[it.id]?.bytesPresent ?: 0L }
    var freeBytes by mutableStateOf(-1L)
        private set
    private val cancelFlags = mutableMapOf<String, Boolean>()
    private val jobs = mutableMapOf<String, Job>()

    fun refresh(): Job = scope.launch {
        val fresh = withContext(io) { models.associate { it.id to store.state(it) } to store.freeBytes() }
        for ((id, s) in fresh.first) {
            val old = states[id]
            // A session's SHA-256 result stays while the files are unchanged.
            states[id] = if (old != null && old.bytesPresent == s.bytesPresent && s.complete) s.copy(verified = old.verified) else s
        }
        freeBytes = fresh.second
    }

    fun isBusy(spec: ModelSpec) = transfers.containsKey(spec.id)

    fun download(spec: ModelSpec): Job? {
        if (spec.pendingReason != null || !spec.installable || isBusy(spec)) return null
        errors.remove(spec.id)
        freed.remove(spec.id)
        cancelFlags[spec.id] = false
        transfers[spec.id] = Transfer("download", total = spec.downloadBytes)
        val job = scope.launch {
            try {
                withContext(io) {
                    store.download(spec, { file, done, total ->
                        scope.launch { if (transfers.containsKey(spec.id)) transfers[spec.id] = Transfer("download", file, done, total) }
                    }, { cancelFlags[spec.id] == true })
                }
                states[spec.id] = withContext(io) { store.state(spec) }.copy(verified = true)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                errors[spec.id] = e.message ?: e.toString()
                states[spec.id] = withContext(io) { store.state(spec) }
            } finally {
                transfers.remove(spec.id)
                jobs.remove(spec.id)
            }
        }
        jobs[spec.id] = job
        return job
    }

    fun verify(spec: ModelSpec): Job? {
        if (!spec.installable || isBusy(spec)) return null
        errors.remove(spec.id)
        cancelFlags[spec.id] = false
        transfers[spec.id] = Transfer("verify", total = spec.downloadBytes)
        val job = scope.launch {
            try {
                val bad = withContext(io) {
                    store.verify(spec, { file, done, total ->
                        scope.launch { if (transfers.containsKey(spec.id)) transfers[spec.id] = Transfer("verify", file, done, total) }
                    }, { cancelFlags[spec.id] == true })
                }
                val s = withContext(io) { store.state(spec) }
                states[spec.id] = s.copy(verified = bad.isEmpty())
                if (bad.isNotEmpty()) errors[spec.id] = "SHA-256: " + bad.joinToString(", ")
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                errors[spec.id] = e.message ?: e.toString()
            } finally {
                transfers.remove(spec.id)
                jobs.remove(spec.id)
            }
        }
        jobs[spec.id] = job
        return job
    }

    fun cancel(spec: ModelSpec) {
        cancelFlags[spec.id] = true
    }

    fun askDelete(spec: ModelSpec) {
        if (!isBusy(spec)) pendingDelete = spec
    }

    fun dismissDelete() {
        pendingDelete = null
    }

    fun confirmDelete(): Job? {
        val spec = pendingDelete ?: return null
        pendingDelete = null
        return scope.launch {
            if (!beforeDelete(spec)) {
                errors[spec.id] = "in use: stop the running reply first"
                return@launch
            }
            val before = withContext(io) { store.state(spec) }.bytesPresent
            withContext(io) { store.delete(spec) }
            val after = withContext(io) { store.state(spec) }
            states[spec.id] = after
            freed[spec.id] = (before - after.bytesPresent).coerceAtLeast(0)
            freeBytes = withContext(io) { store.freeBytes() }
            errors.remove(spec.id)
        }
    }

    companion object {
        const val KEY_CATEGORY = "models.category"
        const val KEY_MODEL = "models.model"
    }
}
