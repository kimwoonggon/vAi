/*=============================================================================
  Written by   (contributor)
  Desktop      Everything the desktop app is built from, in one place, so the
               window (desktopApp's Main.kt) and the tests make it the same way:
                 paths       VAI_APP_HOME (default ~/Library/Application
                             Support/vai-app): models/<id>/, exports/
                 threads     one engine thread for all GPU work (vAi's nets
                             share one Vulkan device), Dispatchers.IO for files
                 platform    AWT dialogs (native on macOS), ImageIO thumbnails
=============================================================================*/

package ai.vai.app.desktop

import kotlinx.coroutines.launch
import androidx.compose.ui.unit.dp
import ai.vai.app.chat.ChatViewModel
import ai.vai.app.chat.TextEngineProvider
import ai.vai.app.diag.DesktopDiagnostics
import ai.vai.app.diag.DiagnosticsSource
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.engine.NativeTextEngineProvider
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.ModelStore
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import ai.vai.app.ui.AppState
import ai.vai.app.ui.PlatformUi
import ai.vai.app.ui.watch
import ai.vai.app.ui.Tab
import ai.vai.app.ui.argbToImageBitmap
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.SegmentationBackend
import ai.vai.app.vision.VisionIo
import ai.vai.app.vision.VisionViewModel
import ai.vai.app.vision.visionBackend
import androidx.compose.ui.graphics.ImageBitmap
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import java.awt.Desktop
import java.awt.FileDialog
import java.awt.Frame
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import androidx.compose.runtime.getValue
import androidx.compose.runtime.setValue

object DesktopPaths {
    val home: File = System.getenv("VAI_APP_HOME")?.let { File(it) }
        ?: File(System.getProperty("user.home"), "Library/Application Support/vai-app")
    val models: File get() = System.getProperty("vai.modelsDir")?.let { File(it) } ?: File(home, "models")
    val exports: File get() = File(home, "exports")
}

/** The one thread every vAi call runs on. */
val engineDispatcher: CoroutineDispatcher by lazy {
    Executors.newSingleThreadExecutor { r -> Thread(r, "vai-engine").apply { isDaemon = true } }.asCoroutineDispatcher()
}

class DesktopPlatformUi(private val window: () -> Frame? = { null }) : PlatformUi {
    private val thumbs = ConcurrentHashMap<Pair<String, Int>, ImageBitmap>()

    /** The Mac's webcam through the vai-camera helper (built with the native library). */
    override val canCapture: Boolean get() = DesktopCamera.helperFile() != null

    /** A camera window the app shows while set (Main.kt: CameraWindowHost); the callback takes the shot. */
    var cameraRequest by androidx.compose.runtime.mutableStateOf<((List<String>, String) -> Unit)?>(null)

    override fun capturePhotos(onCaptured: (paths: List<String>, folder: String) -> Unit) {
        cameraRequest = onCaptured
    }

    override fun pickFile(title: String, extensions: Set<String>): String? {
        val d = FileDialog(window(), title, FileDialog.LOAD)
        // Saved 3D results live in exports/ ("PLY 저장"): start there.
        if ("ply" in extensions) d.directory = DesktopPaths.exports.apply { mkdirs() }.path
        d.setFilenameFilter { _, name -> name.substringAfterLast('.').lowercase() in extensions }
        d.isVisible = true
        return d.files.firstOrNull()?.path
    }

    override fun pickSavePath(suggestedName: String): String? {
        val d = FileDialog(window(), "Save", FileDialog.SAVE)
        d.directory = DesktopPaths.exports.apply { mkdirs() }.path
        d.file = suggestedName
        d.isVisible = true
        val dir = d.directory ?: return null
        val file = d.file ?: return null
        return File(dir, file).path
    }

    override fun pickImages(multiple: Boolean): List<String> {
        val d = FileDialog(window(), "Image", FileDialog.LOAD)
        d.isMultipleMode = multiple
        d.setFilenameFilter { _, name -> name.substringAfterLast('.').lowercase() in DesktopVisionIo.IMAGE_EXTENSIONS }
        d.isVisible = true
        return d.files.orEmpty().map { it.path }
    }

    override fun pickFolder(): String? {
        // macOS: the native dialog picks folders with this property on.
        System.setProperty("apple.awt.fileDialogForDirectories", "true")
        try {
            val d = FileDialog(window(), "Folder", FileDialog.LOAD)
            d.isVisible = true
            val dir = d.directory ?: return null
            val file = d.file ?: return null
            return File(dir, file).path
        } finally {
            System.setProperty("apple.awt.fileDialogForDirectories", "false")
        }
    }

    override fun thumbnail(path: String, maxSide: Int): ImageBitmap? = thumbs.getOrPut(path to maxSide) {
        val img = runCatching { DesktopVisionIo().loadImage(path) }.getOrNull() ?: return null
        val small = VisionViewModel.downscale(img, maxSide)
        argbToImageBitmap(small.argb, small.width, small.height)
    }

    override fun exportDir(): String = DesktopPaths.exports.path

    override fun saveMonitorCsv(csv: String): String? = ai.vai.app.monitor.writeMonitorCsv(File(exportDir()), csv)

    override fun pickAudioAsync(onPicked: (String?) -> Unit) {
        val d = FileDialog(window(), "Audio", FileDialog.LOAD)
        d.setFilenameFilter { _, name -> name.substringAfterLast('.').lowercase() in setOf("wav", "aiff", "aif", "au") }
        d.isVisible = true
        onPicked(d.files.firstOrNull()?.path)
    }

    override fun reveal(path: String) {
        runCatching { Desktop.getDesktop().browseFileDirectory(File(path)) }
            .recoverCatching { Desktop.getDesktop().open(File(path).parentFile) }
    }
}

/** Builds the app's state; tests pass fakes for any part. */
class DesktopEnvironment(
    val scope: CoroutineScope,
    val store: ModelStore = FileModelStore(DesktopPaths.models),
    val textProvider: TextEngineProvider = NativeTextEngineProvider(store),
    val segmentation: SegmentationBackend = visionBackend(),
    val visionIo: VisionIo = DesktopVisionIo(),
    val diagnostics: DiagnosticsSource = DesktopDiagnostics(),
    val worker: CoroutineDispatcher = engineDispatcher,
    val io: CoroutineDispatcher = Dispatchers.IO,
    val asrProvider: ai.vai.app.asr.AsrEngineProvider = ai.vai.app.asr.CatalogAsrProvider(store, ai.vai.app.asr.NativeVad.opener, ai.vai.app.asr.NativeAsr.opener),
    val audio: ai.vai.app.asr.AudioInput = ai.vai.app.asr.DesktopAudioInput(),
    /** The resource monitor (the app turns it on; tests leave it off: its loop never ends). */
    val monitor: Boolean = false,
    /** Photo + mask to 3D (vAi when sam3d-objects-run is built, else the PyTorch reference) and vAi's splat viewer. */
    val object3dBackend: ai.vai.app.object3d.ObjectTo3d = ai.vai.app.object3d.VaiSam3dBackend(DesktopPaths.home)
        .let { if (it.installed) it else ai.vai.app.object3d.ReferenceHarnessBackend(DesktopPaths.home) },
    val splatRenderer: ai.vai.app.object3d.SplatRenderer = ai.vai.app.object3d.NativeSplatRenderer,
    val faceswapBackend: ai.vai.app.faceswap.FaceSwapBackend =
        ai.vai.app.faceswap.NativeFaceSwapBackend(store.dir(ai.vai.app.model.ModelCatalog.faceswap)),
    /** Reference faces (private to the app); tests point it at a scratch folder. */
    val faceswapRefs: File = File(DesktopPaths.home, "faceswap/refs"),
    val prefs: ai.vai.app.model.Prefs = DesktopPrefs,
) {
    fun appState(tab: Tab = Tab.Vision): AppState = AppState(
        vision = VisionViewModel(segmentation, visionIo, scope, worker),
        vlm = ChatViewModel(Task.VLM, textProvider, scope, worker),
        llm = ChatViewModel(Task.LLM, textProvider, scope, worker),
        models = ModelsViewModel(store, scope, io, prefs = DesktopPrefs),
        diagnostics = DiagnosticsViewModel(diagnostics, scope, worker),
        asr = ai.vai.app.asr.AsrViewModel(asrProvider, audio, scope, worker, readAudio = { p -> ai.vai.app.asr.readAudioFileDesktop(p) }),
        monitor = if (monitor) ai.vai.app.monitor.ResourceMonitor(ai.vai.app.monitor.JvmResourceProbe(), io) else null,
        // Tracked on the desktop too; macOS "free" is not "available", so only the measured footprints count.
        residency = if (monitor) ai.vai.app.monitor.MemReader(useAvail = false).let { reader ->
            ai.vai.app.residency.ModelResidency(scope, memNow = { kotlinx.coroutines.withContext(io) { reader.read() } }, prefs = DesktopPrefs)
        } else null,
        object3d = ai.vai.app.object3d.Object3dViewModel(object3dBackend, splatRenderer,
            ai.vai.app.object3d.DesktopObject3dIo(File(DesktopPaths.home, "sam3d")), scope, worker, io),
        faceswap = ai.vai.app.faceswap.FaceSwapViewModel(faceswapBackend, ai.vai.app.faceswap.JvmFaceSwapIo(visionIo), scope, worker, io,
            refsDir = faceswapRefs.path, prefs = prefs),
        initialTab = tab,
    ).also { s ->
        s.monitor?.let { it.start(scope); it.watch(s, scope) }
        // The app (not the tests): the GPU pipelines compiled in earlier launches, first on the engine thread.
        if (monitor) scope.launch(worker) {
            runCatching { ai.vai.app.engine.VaiNative.pipelineCacheInit(File(DesktopPaths.home, "vk_pipeline_cache.bin").path) }
        }
    }
}

/** Remembered choices (the Models tab's category and model): java.util.prefs, per user. */
object DesktopPrefs : ai.vai.app.model.Prefs {
    private val node = java.util.prefs.Preferences.userRoot().node("ai/vai/app")
    override fun get(key: String): String? = node.get(key, null)
    override fun put(key: String, value: String) = node.put(key, value)
}

/** Shows the camera in a window of its own while [platform] has a request; the shot goes to the Vision tab. */
@androidx.compose.runtime.Composable
fun CameraWindowHost(platform: DesktopPlatformUi, lang: ai.vai.app.i18n.Lang) {
    val request = platform.cameraRequest ?: return
    val camera = androidx.compose.runtime.remember(request) { DesktopCamera() }
    val scope = androidx.compose.runtime.rememberCoroutineScope()
    androidx.compose.runtime.DisposableEffect(camera) {
        camera.start { block -> scope.launch { block() } }
        onDispose { camera.stop() }
    }
    androidx.compose.ui.window.Window(onCloseRequest = { platform.cameraRequest = null }, title = "vAi · Camera",
        state = androidx.compose.ui.window.rememberWindowState(width = 960.dp, height = 720.dp)) {
        androidx.compose.runtime.CompositionLocalProvider(ai.vai.app.i18n.LocalLang provides lang) {
            CameraPanel(camera, onPhoto = { path ->
                platform.cameraRequest = null
                request(listOf(path), File(path).parent)
            }, onCancel = { platform.cameraRequest = null })
        }
    }
}
