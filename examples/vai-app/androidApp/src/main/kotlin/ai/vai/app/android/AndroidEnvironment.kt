/*=============================================================================
  Written by   (contributor)
  Android      The app's state on Android, built once per process:
                 paths      files/models/<id> (weights, private to the app),
                            files/shaders (the .spv files, copied out of the
                            APK's assets when the APK changed), external
                            files/import/sam3 (SAM 3.1's import folder),
                            external files/exports (Vision exports)
                 engines    the same JNI engines as the desktop, on one
                            "vai-engine" thread; submit slicing is on (JNI)
                 samples    the repo's sample photos, put into the gallery
                            (Pictures/vAi) once, so the Photo Picker has them
=============================================================================*/

package ai.vai.app.android

import kotlinx.coroutines.launch
import ai.vai.app.chat.ChatViewModel
import ai.vai.app.diag.DiagRow
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.diag.NativeDiagnostics
import ai.vai.app.engine.NativeTextEngineProvider
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Sam3Preparer
import ai.vai.app.model.Task
import ai.vai.app.ui.AppState
import ai.vai.app.ui.Tab
import ai.vai.app.ui.watch
import ai.vai.app.ui.mib
import ai.vai.app.vision.AndroidVisionIo
import ai.vai.app.vision.InstalledSam3Backend
import ai.vai.app.vision.StubSegmentationBackend
import ai.vai.app.vision.VisionViewModel
import android.app.ActivityManager
import android.content.ContentValues
import android.content.Context
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import java.io.File
import java.util.concurrent.Executors

/** The one thread every vAi call runs on. */
val engineDispatcher: CoroutineDispatcher by lazy {
    Executors.newSingleThreadExecutor { r -> Thread(r, "vai-engine").apply { isDaemon = true } }.asCoroutineDispatcher()
}

class AndroidEnvironment(private val context: Context) {
    val modelsDir = File(context.filesDir, "models")
    val shaderDir = File(context.filesDir, "shaders")
    val importDir: File = File(context.getExternalFilesDir(null) ?: context.filesDir, "import/sam3")
    val exportDir: File = File(context.getExternalFilesDir(null) ?: context.filesDir, "exports")
    val resultsDir = File(context.filesDir, "results")

    /** SAM 3D Objects: its two programs ship in the APK (lib*.so), its shaders apart from libvai_app's
     *  (the programs were built against the SAM 3D port), its FP16 weights in the app's external
     *  files (adb push; never in the APK). */
    val sam3dShaderDir = File(context.filesDir, "shaders-sam3d")
    val sam3dDir: File = File(context.getExternalFilesDir(null) ?: context.filesDir, "sam3d")
    val object3dBackend by lazy {
        val lib = File(context.applicationInfo.nativeLibraryDir)
        ai.vai.app.object3d.Sam3dProcessBackend(
            preprocess = File(lib, "libsam3d_preprocess_run.so"),
            objects = File(lib, "libsam3d_objects_run.so"),
            ckpt = File(sam3dDir, "ckpts/sam3d-objects"),
            mogeCkpt = File(sam3dDir, "ckpts/moge-vitl"),
            weightsHint = "adb push the FP16 weights to ${'$'}sam3dDir/ckpts/",
        )
    }
    val io = AndroidVisionIo()

    /** Where adb push puts convert-checkpoint.py's face swap folder (its data/ckpts/faceswap). */
    val faceswapImportDir: File get() = File(importDir.parentFile, "faceswap")
    val store = FileModelStore(modelsDir, sam3 = Sam3Preparer(python = "", importFrom = null, importDir = { importDir }),
        faceswap = ai.vai.app.model.FaceSwapPreparer(importFrom = null, importDir = { faceswapImportDir }, treeDefault = { null }))
    val textProvider = NativeTextEngineProvider(store)
    val sam3Dir: String get() = store.dir(ModelCatalog.sam3)

    /** Remembered choices (the Models tab's category and model). */
    private val prefs = object : ai.vai.app.model.Prefs {
        private val sp = context.getSharedPreferences("vai", Context.MODE_PRIVATE)
        override fun get(key: String): String? = sp.getString(key, null)
        override fun put(key: String, value: String) = sp.edit().putString(key, value).apply()
    }

    /** Debug only (am start ... --ez stubVision true): the synthetic stub while SAM 3.1 is missing. */
    var debugStub = false

    /** SAM 3.1 once it is installed (also when Prepare finishes while the app runs); no silent stub. */
    val segmentation by lazy {
        InstalledSam3Backend(sam3Dir, if (debugStub) StubSegmentationBackend(delayMillis = 350, sleep = { Thread.sleep(it) }) else null)
    }

    /** Debug only (am start ... --ez stubAsr true): the stub VAD/ASR while the native engines are missing. */
    var debugStubAsr = false

    private val vadDispatcher by lazy {
        java.util.concurrent.Executors.newSingleThreadExecutor { r -> Thread(r, "vai-vad") }.asCoroutineDispatcher()
    }

    fun asrProvider(): ai.vai.app.asr.AsrEngineProvider =
        if (debugStubAsr) ai.vai.app.asr.StubAsrProvider(asr = { ai.vai.app.asr.StubAsr(tokenDelayMs = 60, sleep = { Thread.sleep(it) }) })
        else ai.vai.app.asr.CatalogAsrProvider(store, ai.vai.app.asr.NativeVad.opener, ai.vai.app.asr.NativeAsr.opener)

    /** The models in memory across the tabs: checked against what the system has (1.5 GB kept free) and the 4.5 GB GPU budget. */
    val memReader by lazy { ai.vai.app.monitor.MemReader(useAvail = true) }
    fun residency(scope: CoroutineScope) = ai.vai.app.residency.ModelResidency(
        scope, memNow = { kotlinx.coroutines.withContext(Dispatchers.IO) { memReader.read() } }, prefs = prefs,
        reserveMb = 1536.0, gpuBudgetMb = ai.vai.app.model.MemoryBudget.PHONE_SAFE_BYTES / 1048576.0)

    fun appState(scope: CoroutineScope, audio: ai.vai.app.asr.AudioInput, tab: Tab = Tab.Vision): AppState = AppState(
        vision = VisionViewModel(segmentation, io, scope, engineDispatcher),
        vlm = ChatViewModel(Task.VLM, textProvider, scope, engineDispatcher),
        llm = ChatViewModel(Task.LLM, textProvider, scope, engineDispatcher),
        models = ModelsViewModel(store, scope, Dispatchers.IO, prefs = prefs),
        diagnostics = DiagnosticsViewModel(AndroidDiagnostics(context), scope, engineDispatcher),
        asr = ai.vai.app.asr.AsrViewModel(asrProvider(), audio, scope, engineDispatcher, vadDispatcher,
            readAudio = { p ->
                // A picked file was copied into cache/audio/ to be read: the copy goes once it is decoded.
                val f = java.io.File(p)
                try { readAudioFileAndroid(p) } finally {
                    if (f.parentFile?.parentFile == java.io.File(context.cacheDir, "audio")) f.parentFile?.deleteRecursively()
                }
            }),
        monitor = ai.vai.app.monitor.ResourceMonitor(AndroidResourceProbe(context), Dispatchers.IO),
        residency = residency(scope),
        object3d = ai.vai.app.object3d.Object3dViewModel(object3dBackend, ai.vai.app.object3d.NativeSplatRenderer,
            ai.vai.app.object3d.AndroidObject3dIo(File(context.filesDir, "sam3d/jobs")), scope, engineDispatcher, Dispatchers.IO),
        // Reference faces stay in the app's private files (never in the gallery).
        faceswap = ai.vai.app.faceswap.FaceSwapViewModel(ai.vai.app.faceswap.NativeFaceSwapBackend(store.dir(ModelCatalog.faceswap)),
            ai.vai.app.faceswap.JvmFaceSwapIo(io), scope, engineDispatcher, Dispatchers.IO,
            refsDir = File(context.filesDir, "faceswap/refs").path, prefs = prefs),
        initialTab = tab,
    ).also { s ->
        s.monitor?.let { it.start(scope); it.watch(s, scope) }
        // The GPU pipelines compiled in earlier launches, first on the engine thread (before any load).
        scope.launch(engineDispatcher) {
            runCatching { ai.vai.app.engine.VaiNative.pipelineCacheInit(File(context.filesDir, "vk_pipeline_cache.bin").path) }
                .onSuccess { android.util.Log.i("vai-qa", "{\"pipelineCacheBytes\":$it}") }
        }
    }

    /**
     * Copies the APK's shaders (assets/shaders, listed in assets/shaders.txt) to files/shaders
     * when this APK has not done so yet. libvai_app reads them from there (VAI_SHADER_DIR).
     */
    fun installShaders(): Int {
        val n = installAssets("shaders", shaderDir)
        if (runCatching { context.assets.open("shaders-sam3d.txt").close() }.isSuccess) installAssets("shaders-sam3d", sam3dShaderDir)
        return n
    }

    /** assets/<name> (listed in assets/<name>.txt) to [dir], once per APK. */
    private fun installAssets(name: String, dir: File): Int {
        val stamp = File(dir, ".installed")
        val version = context.packageManager.getPackageInfo(context.packageName, 0).lastUpdateTime.toString()
        if (stamp.isFile && stamp.readText() == version) return -1
        dir.deleteRecursively()
        val names = context.assets.open("$name.txt").bufferedReader().readLines().filter { it.isNotBlank() }
        for (n in names) {
            val out = File(dir, n)
            out.parentFile?.mkdirs()
            context.assets.open("$name/$n").use { input -> out.outputStream().use { input.copyTo(it) } }
        }
        stamp.writeText(version)
        return names.size
    }

    /** The bundled sample photos into the gallery (Pictures/vAi), once; no permission needed. */
    fun publishSamples() {
        val prefs = context.getSharedPreferences("vai", Context.MODE_PRIVATE)
        if (prefs.getBoolean("samplesPublished", false)) return
        val resolver = context.contentResolver
        for (name in context.assets.list("samples").orEmpty().sorted()) {
            if (!name.endsWith(".jpg") && !name.endsWith(".png")) continue
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, name)
                put(MediaStore.Images.Media.MIME_TYPE, if (name.endsWith(".png")) "image/png" else "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/vAi")
            }
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values) ?: continue
            resolver.openOutputStream(uri)?.use { out -> context.assets.open("samples/$name").use { it.copyTo(out) } }
        }
        prefs.edit().putBoolean("samplesPublished", true).apply()
    }
}

class AndroidDiagnostics(private val context: Context) : NativeDiagnostics() {
    override fun systemRows(): List<DiagRow> {
        val am = context.getSystemService(ActivityManager::class.java)
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        val slicing = runCatching {
            kotlinx.serialization.json.Json.parseToJsonElement(VaiNative.buildInfo())
                .let { (it as kotlinx.serialization.json.JsonObject)["submitSlicing"].toString().trim('"') }
        }.getOrDefault("?")
        return listOf(
            DiagRow("Android", "${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})"),
            DiagRow("Device", "${Build.MANUFACTURER} ${Build.MODEL}"),
            DiagRow("Memory available / total", "${mib(mi.availMem)} / ${mib(mi.totalMem)}", good = !mi.lowMemory),
            DiagRow("App memory class (large heap)", "${am.largeMemoryClass} MiB"),
            DiagRow("GPU submit slicing (nodes, in flight)", slicing.ifEmpty { "off" }),
            DiagRow("CPU cores", Runtime.getRuntime().availableProcessors().toString()),
        )
    }
}
