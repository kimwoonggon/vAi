/*=============================================================================
  Written by   (contributor)
  Chat         The LLM and VLM tabs' state: the model picked and how it is
               loaded (FP16 default, FP32 where the model allows), sampling,
               the conversation (kept in the model's KV cache, so a turn only
               sends what is new), the images attached to the next turn, and
               the streaming reply with its stop button.

               Threads: [scope] is the UI's; every engine call runs on
               [worker] (one thread for the GPU). Tokens hop back to [scope]
               as they come; the finished reply is the worker's own copy, so
               the order of the hops does not matter.
=============================================================================*/

package ai.vai.app.chat

import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.Task
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.time.DurationUnit
import kotlin.time.TimeSource

enum class Role { User, Assistant }

data class ChatMessage(
    val role: Role,
    val text: String,
    val images: List<String> = emptyList(),
    val stats: GenStats? = null,
    val streaming: Boolean = false,
    val error: String? = null,
)

sealed interface EngineState {
    data object NotLoaded : EngineState
    data class Loading(val stage: String) : EngineState
    data class Ready(val loadMillis: Double, val fp16: Boolean) : EngineState
    data class Failed(val message: String) : EngineState
}

class ChatViewModel(
    val task: Task,
    private val provider: TextEngineProvider,
    private val scope: CoroutineScope,
    private val worker: CoroutineDispatcher,
    val models: List<ModelSpec> = ModelCatalog.forTask(task).filter { it.pendingReason == null },
) {
    init {
        require(models.isNotEmpty()) { "no models for $task" }
    }

    var selectedId by mutableStateOf(models.first().id)
        private set
    val selected: ModelSpec get() = models.first { it.id == selectedId }

    var fp16 by mutableStateOf(true)
        private set
    var params by mutableStateOf(GenParams())
    var input by mutableStateOf("")
    val attachments = mutableStateListOf<String>()
    val messages = mutableStateListOf<ChatMessage>()
    var engineState by mutableStateOf<EngineState>(EngineState.NotLoaded)
        private set
    var generating by mutableStateOf(false)
        private set
    var notice by mutableStateOf<String?>(null)
    /** The settings (model, precision, sampling) are folded away by default; the choice stays for this tab. */
    var settingsOpen by mutableStateOf(false)

    private var engine: TextEngine? = null
    private var loadJob: Job? = null
    var lastStats: GenStats? = null
        private set

    val unavailableReason: String? get() = provider.unavailableReason(selected)

    fun select(id: String) {
        if (id == selectedId || generating) return
        require(models.any { it.id == id }) { "unknown model $id" }
        selectedId = id
        unload()
        messages.clear()
        if (!selected.acceptsImages) attachments.clear()
        while (attachments.size > selected.maxImagesPerTurn && attachments.isNotEmpty()) attachments.removeAt(attachments.lastIndex)
    }

    fun changeFp16(on: Boolean) {
        if (on == fp16 || generating) return
        if (!on && !selected.supportsFp32) return
        fp16 = on
        unload()
        messages.clear()
    }

    /**
     * Adds images for the next turn (VLM only), in the order given, up to the model's limit;
     * the ones past it are left out (notice "attach_limit"). Returns how many were taken.
     */
    fun attach(paths: List<String>): Int {
        if (!selected.acceptsImages) return 0
        val room = (selected.maxImagesPerTurn - attachments.size).coerceAtLeast(0)
        val taken = paths.take(room)
        attachments.addAll(taken)
        if (taken.size < paths.size) notice = "attach_limit"
        return taken.size
    }

    /** Room for more images this turn. */
    val canAttachMore: Boolean get() = selected.acceptsImages && attachments.size < selected.maxImagesPerTurn

    fun removeAttachment(index: Int) {
        if (index in attachments.indices) attachments.removeAt(index)
        if (notice == "attach_limit") notice = null
    }

    /** Bumped to re-read the files' state (the tab shown again, a download finished). */
    var installTick by mutableStateOf(0)
        private set
    fun refreshInstall() { installTick++ }

    /** Whether [spec]'s files are all there, partly (an interrupted or failed download) or not at all. */
    fun installed(spec: ModelSpec): Installed {
        check(installTick >= 0)   // read: a refresh recomposes the readers
        val s = provider.installState(spec) ?: return Installed.Yes
        return when {
            s.complete && s.verified != false -> Installed.Yes
            s.bytesPresent > 0 -> Installed.Partial
            else -> Installed.Missing
        }
    }

    /**
     * Loads the selected model. Every failure (files missing, a native error) ends in
     * [EngineState.Failed] with its message: never thrown out of here (a throw on the UI
     * dispatcher would end the app).
     */
    /** Asked before a load (the app's memory registry); false: the user cancelled it. */
    var beforeLoad: (suspend (ModelSpec, Boolean) -> Boolean)? = null

    fun load(): Job {
        loadJob?.let { if (it.isActive) return it }
        notice = null
        val job = scope.launch {
            try {
                if (!isLoaded && beforeLoad?.invoke(selected, fp16) == false) return@launch
                ensureLoaded()
            } catch (e: CancellationException) {
                throw e
            } catch (_: Throwable) {
                // engineState says Failed with the reason
            }
        }
        loadJob = job
        return job
    }

    private suspend fun ensureLoaded(): TextEngine {
        engine?.let { if (it.spec.id == selectedId && it.fp16 == fp16) return it }
        val spec = selected
        val want16 = fp16
        engineState = EngineState.Loading("start")
        try {
            val loaded = withContext(worker) {
                engine?.close()
                engine = null
                provider.load(spec, want16, spec.defaultContext) { stage ->
                    scope.launch { if (engineState is EngineState.Loading) engineState = EngineState.Loading(stage) }
                }
            }
            engine = loaded
            engineState = EngineState.Ready(loaded.loadMillis, want16)
            return loaded
        } catch (e: CancellationException) {
            engineState = EngineState.NotLoaded
            throw e
        } catch (e: Throwable) {
            engineState = EngineState.Failed(e.message ?: e.toString())
            throw e
        }
    }

    /** The selected model at the selected precision is in memory: a message can be sent. */
    val isLoaded: Boolean get() = engineState is EngineState.Ready && engine?.let { it.spec.id == selectedId && it.fp16 == fp16 } == true

    fun unload() {
        val e = engine ?: return
        engine = null
        engineState = EngineState.NotLoaded
        scope.launch { withContext(worker) { e.close() } }
    }

    /**
     * Unloads [modelId]'s engine if it is the loaded one (its files are about to be deleted),
     * and waits until it is closed. False while that model is generating or loading.
     */
    suspend fun releaseModel(modelId: String, clearChat: Boolean = true): Boolean {
        if (selectedId == modelId && (generating || engineState is EngineState.Loading)) return false
        val e = engine?.takeIf { it.spec.id == modelId } ?: return true
        engine = null
        engineState = EngineState.NotLoaded
        if (clearChat) messages.clear()
        withContext(worker) { e.close() }
        return true
    }

    /** Sends the input (and the attached images) as the next turn. Null when there is nothing to send. */
    fun send(): Job? {
        val text = input.trim()
        if (generating || (text.isEmpty() && attachments.isEmpty())) return null
        // Nothing loads implicitly: the model is loaded with the Load button first.
        if (!isLoaded) { notice = "load_first"; return null }
        val images = attachments.toList()
        val turnParams = params
        input = ""
        attachments.clear()
        messages.add(ChatMessage(Role.User, text, images))
        messages.add(ChatMessage(Role.Assistant, "", streaming = true))
        val index = messages.lastIndex
        generating = true
        stopRequested = false
        notice = null
        return scope.launch {
            try {
                val e = ensureLoaded()
                val reply = StringBuilder()
                var firstTokenMs = -1.0
                val stats = withContext(worker) {
                    val start = TimeSource.Monotonic.markNow()
                    e.generate(text, images, turnParams) { piece ->
                        if (firstTokenMs < 0) firstTokenMs = start.elapsedNow().toDouble(DurationUnit.MILLISECONDS)
                        // A stop pressed before the engine started (it clears the flag) still counts.
                        if (stopRequested) provider.requestStop()
                        reply.append(piece)
                        scope.launch {
                            if (index < messages.size && messages[index].streaming)
                                messages[index] = messages[index].copy(text = messages[index].text + piece)
                        }
                    }.copy(firstTokenMs = firstTokenMs.coerceAtLeast(0.0),
                        totalMs = start.elapsedNow().toDouble(DurationUnit.MILLISECONDS))
                }
                lastStats = stats
                if (index < messages.size)
                    messages[index] = messages[index].copy(text = reply.toString(), stats = stats, streaming = false)
                if (stats.stopReason == "context_full") notice = "context_full"
            } catch (e: CancellationException) {
                if (index < messages.size) messages[index] = messages[index].copy(streaming = false)
                throw e
            } catch (e: Throwable) {
                if (index < messages.size)
                    messages[index] = messages[index].copy(streaming = false, error = e.message ?: e.toString())
            } finally {
                generating = false
            }
        }
    }

    @kotlin.concurrent.Volatile
    private var stopRequested = false

    /** Stops the running reply (it ends at the next token) or load. */
    fun stop() {
        stopRequested = true
        provider.requestStop()
    }

    /** A new conversation on the same model. */
    fun newChat(): Job? {
        if (generating) return null
        messages.clear()
        lastStats = null
        notice = null
        val e = engine ?: return null
        return scope.launch { withContext(worker) { e.reset() } }
    }
}
