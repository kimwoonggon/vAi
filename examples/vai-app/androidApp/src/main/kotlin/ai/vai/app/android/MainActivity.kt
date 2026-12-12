/*=============================================================================
  Written by   (contributor)
  Android      The Activity: :shared's App() edge to edge, the camera panel over
               it while open, and before the first frame of the app the shader
               copy and the gallery samples (off the main thread).
               Self-test (the E2E runner; debug builds):
                 am start -n ai.vai.app/.MainActivity --es selftest sam3-golden
               runs Sam3GoldenCheck on files/golden (the demo-sam3 PNGs and
               JSONs, pushed by the runner) with the Vision tab's own backend
               and writes files/results/sam3-golden.json (every number, the
               PSS at each stage). The UI stays usable meanwhile.
=============================================================================*/

package ai.vai.app.android

import ai.vai.app.engine.VaiNative
import ai.vai.app.i18n.LocalLang
import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import ai.vai.app.vision.Sam3GoldenCheck
import android.os.Bundle
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.io.File

@OptIn(androidx.compose.ui.ExperimentalComposeUiApi::class)
class MainActivity : ComponentActivity() {
    private lateinit var env: AndroidEnvironment
    private lateinit var platform: AndroidPlatform
    private lateinit var audio: AndroidAudioInput
    private var state by mutableStateOf<AppState?>(null)
    private var startError by mutableStateOf<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        env = AndroidEnvironment(applicationContext)
        platform = AndroidPlatform(this, env)
        audio = AndroidAudioInput(this)
        setContent {
            val s = state
            val dark = androidx.compose.foundation.isSystemInDarkTheme()   // light / dark as the system
            // Behind the system bars: the theme's background, not the manifest theme's white.
            Box(Modifier.fillMaxSize().background(if (dark) androidx.compose.ui.graphics.Color(0xFF121318) else androidx.compose.ui.graphics.Color(0xFFFBF8FF))
                .safeDrawingPadding().semantics { testTagsAsResourceId = true }) {
                when {
                    s != null -> {
                        androidx.compose.runtime.SideEffect {
                            // The bar icons follow the theme (the manifest's Light theme would keep them dark).
                            androidx.core.view.WindowCompat.getInsetsController(window, window.decorView).apply {
                                isAppearanceLightStatusBars = !dark; isAppearanceLightNavigationBars = !dark
                            }
                        }
                        App(s, platform, dark = dark)
                        platform.cameraRequest?.let { deliver ->
                            CompositionLocalProvider(LocalLang provides s.lang) {
                                CameraPanel(platform, onDone = { paths, folder ->
                                    platform.cameraRequest = null
                                    deliver(paths, folder)
                                }, onClose = { platform.cameraRequest = null })
                            }
                        }
                    }
                    startError != null -> Text(startError!!, Modifier.align(Alignment.Center))
                    else -> CircularProgressIndicator(Modifier.align(Alignment.Center))
                }
            }
        }
        lifecycleScope.launch {
            try {
                val copied = withContext(Dispatchers.IO) {
                    val n = env.installShaders()
                    runCatching { env.publishSamples() }
                    n
                }
                Log.i(TAG, "shaders: ${if (copied < 0) "already installed" else "$copied copied"}")
                VaiNative.loadError?.let { Log.e(TAG, it) }
                val debuggable = (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0
                env.debugStub = intent?.getBooleanExtra("stubVision", false) == true && debuggable
                if (debuggable) {
                    platform.debugStillCapture = intent?.getBooleanExtra("stillCapture", false) == true
                    platform.debugCaptureTimeoutMs = intent?.getLongExtra("captureTimeoutMs", 0L) ?: 0L
                    env.debugStubAsr = intent?.getBooleanExtra("stubAsr", false) == true
                }
                state = env.appState(lifecycleScope, audio)
                keepJobsAlive(state!!)
                intent?.getStringExtra("selftest")?.let { runSelfTest(it) }
                intent?.let { openFromIntent(it) }
                if (debuggable) startQaLog(state!!)
            } catch (e: Throwable) {
                startError = e.message ?: e.toString()
                Log.e(TAG, "start failed", e)
            }
        }
    }

    /**
     * The system is short of memory: idle models go, least recently used first (never one that
     * is running); in the background (COMPLETE) every idle one. The app says which.
     */
    @Suppress("DEPRECATION")
    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        val r = state?.residency ?: return
        when {
            level >= android.content.ComponentCallbacks2.TRIM_MEMORY_COMPLETE -> r.trim(all = true)
            level == android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL -> r.trim(all = false)
        }
        // vAi's pooled idle buffers too, when no model is in memory (the trim waits the GPU queues
        // idle, which must not race a submit or an unload; each unload trims as well).
        if (level >= android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL && r.residents.isEmpty())
            lifecycleScope.launch(kotlinx.coroutines.Dispatchers.IO) {
                runCatching { ai.vai.app.engine.VaiNative.vaiTrimMemory() }
                    .onSuccess { Log.i("vai-qa", "{\"vaiTrimMemory\":$it}") }
            }
    }

    /** Voice input is foreground only: leaving the app stops the microphone. */
    override fun onStop() {
        super.onStop()
        state?.asr?.stop()
        state?.monitor?.paused = true   // the resource monitor samples only while the app is seen
    }

    override fun onStart() {
        super.onStart()
        state?.monitor?.paused = false
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (state != null) {
            intent.getStringExtra("selftest")?.let { runSelfTest(it) }
            openFromIntent(intent)
        }
    }

    private val debuggable get() = (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0

    /**
     * Debug builds (QA): each Vision result as one JSON line (tag vai-qa: image, prompt, presence,
     * ms, every instance's score and box), and each opened image as decoded (files/qa/<name>.png),
     * so the desktop demo can run on exactly these pixels (camera JPEGs, EXIF applied).
     */
    /** While a 3D job runs, a foreground service keeps the process alive if the app is left. */
    private fun keepJobsAlive(s: AppState) {
        lifecycleScope.launch {
            androidx.compose.runtime.snapshotFlow { s.object3d?.running == true }.collect { running ->
                if (running) {
                    runCatching { JobService.start(this@MainActivity, "SAM 3D Objects", ai.vai.app.i18n.Strings.get(s.lang, "obj3d.job.running")) }
                } else JobService.stop(this@MainActivity)
            }
        }
    }

    private fun startQaLog(s: AppState) {
        val qaDir = File(filesDir, "qa").apply { mkdirs() }
        // Vision: each photo encode's stages in ms (resize on the CPU, ViT + FPN on the GPU).
        s.vision.debugLog = { Log.i("vai-qa", buildJsonObject { put("visionEncode", it) }.toString()) }
        s.residency?.debugLog = { Log.i("vai-qa", buildJsonObject { put("residency", it) }.toString()) }
        s.asr?.debugLog = { Log.i("vai-qa", it) }
        // Voice tab: each run's segments (sample-exact seconds) with the VAD backend and its ms per frame.
        s.asr?.let { asr ->
            lifecycleScope.launch {
                var logged = 0
                androidx.compose.runtime.snapshotFlow { asr.lines.size }.collect { n ->
                    if (n < logged) logged = 0
                    for (l in asr.lines.drop(logged)) Log.i("vai-qa", buildJsonObject {
                        put("asrLine", "%.3f-%.3f".format(l.startS, l.endS))
                        put("language", l.language); put("text", l.text)
                        l.latencyMs?.let { put("latencyMs", Math.round(it).toInt()) }
                        l.meanAgeMs?.let { put("meanAgeMs", Math.round(it).toInt()) }
                        l.revisedFrom?.let { put("revisedFrom", it) }
                        put("t", android.os.SystemClock.elapsedRealtime())
                        l.stats?.let { st ->
                            put("audioMs", Math.round(st.audioMs).toInt()); put("encoderMs", Math.round(st.encoderMs).toInt())
                            put("ttftMs", Math.round(st.firstTokenMs).toInt()); put("tokPerS", Math.round(st.tokensPerSecond * 10) / 10.0)
                            put("rtf", Math.round(st.rtf * 1000) / 1000.0); put("cancelled", st.cancelled)
                        }
                    }.toString())
                    logged = n
                }
            }
            // Streaming: each partial as the screen shows it (stable | tentative), with the clock.
            lifecycleScope.launch {
                androidx.compose.runtime.snapshotFlow { asr.partial }.collect { p ->
                    if (p == null || p.vadOnly) return@collect
                    Log.i("vai-qa", buildJsonObject {
                        put("asrPartial", p.segment); put("t", android.os.SystemClock.elapsedRealtime())
                        put("streaming", p.streaming); put("finalizing", p.finalizing); put("stable", p.stableText); put("tentative", p.tentativeText)
                        p.meanAgeMs?.let { put("meanAgeMs", Math.round(it).toInt()) }
                        p.stats?.let { put("segmentS", Math.round(p.endS * 1000 - p.startS * 1000) / 1000.0); put("updateMs", Math.round(it.totalMs).toInt()) }
                    }.toString())
                }
            }
            lifecycleScope.launch {
                androidx.compose.runtime.snapshotFlow { asr.recording }.collect { rec ->
                    if (rec || asr.lines.isEmpty()) return@collect
                    Log.i("vai-qa", buildJsonObject {
                        put("asrSegments", asr.lines.joinToString("; ") { "%.3f-%.3f".format(it.startS, it.endS) })
                        put("vad", asr.vadBackend.name)
                        put("vadFrameMs", Math.round(asr.vadFrameMs * 1000) / 1000.0)
                        put("vadLoadMs", asr.vadLoadMs ?: -1.0)
                    }.toString())
                }
            }
        }
        lifecycleScope.launch {
            androidx.compose.runtime.snapshotFlow { s.vision.result }.collect { r ->
                if (r == null) {
                    Log.i("vai-qa", buildJsonObject { put("cleared", s.vision.imagePath ?: "") }.toString())
                    return@collect
                }
                val line = buildJsonObject {
                    put("image", s.vision.imagePath ?: "")
                    put("prompt", r.prompt)
                    put("presence", r.presenceScore)
                    put("promptMs", r.millis)
                    put("imageMs", env.segmentation.native.imageMs)
                    put("backend", r.backend)
                    put("width", r.imageWidth); put("height", r.imageHeight)
                    // logcat cuts a line near 4 KB: the instances that can matter (>= 0.3), rounded.
                    put("count", r.instances.size)
                    put("instances", kotlinx.serialization.json.buildJsonArray {
                        for (i in r.instances.filter { it.score >= 0.3f }) add(buildJsonObject {
                            put("score", Math.round(i.score * 1e6) / 1e6)
                            put("box", kotlinx.serialization.json.buildJsonArray {
                                for (v in floatArrayOf(i.box.x0, i.box.y0, i.box.x1, i.box.y1))
                                    add(kotlinx.serialization.json.JsonPrimitive(Math.round(v * 100) / 100.0))
                            })
                        })
                    })
                }
                Log.i("vai-qa", line.toString())
            }
        }
        lifecycleScope.launch {
            androidx.compose.runtime.snapshotFlow { s.vision.image to s.vision.imagePath }.collect { (img, path) ->
                if (img == null || path == null) return@collect
                val name = File(path).nameWithoutExtension + ".png"
                withContext(Dispatchers.IO) {
                    runCatching { env.io.writeOverlayPng(File(qaDir, name).path, img.argb, img.width, img.height, emptyList()) }
                }
                Log.i("vai-qa", "{\"decoded\":\"${File(qaDir, name).path}\",\"width\":${img.width},\"height\":${img.height}}")
            }
        }
    }

    /**
     * Debug builds (the E2E runner): --es openImage <file> [--es prompt <concept>] opens that
     * image in the Vision tab exactly as the Open button does, then segments the concept;
     * --es prompt alone segments it on the image already open. Nothing loads by itself:
     * --ez loadModel true presses "Load model" first (as the runner's user would).
     */
    private fun openFromIntent(intent: android.content.Intent) {
        if ((applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) == 0) return
        // Debug only: a photo into the 3D tab exactly as its Open button does (the runner cannot drive
        // the system photo picker).
        intent.getStringExtra("open3d")?.let { path ->
            val s = state ?: return
            val o = s.object3d ?: return
            s.tab = ai.vai.app.ui.Tab.Object3d
            ai.vai.app.ui.open3dPhoto(o, s.vision, path)
            return
        }
        // Debug only: a WAV through the voice tab's frame pipeline (repeatable QA without a microphone);
        // --ei asrCapMs N sets the longest segment first, --es asrVad gpu|cpu where Silero VAD runs.
        intent.getStringExtra("asrWav")?.let { wav ->
            val s = state ?: return
            s.tab = ai.vai.app.ui.Tab.Asr
            intent.getIntExtra("asrCapMs", 0).takeIf { it > 0 }?.let { s.asr?.capMs = it }
            // --es asrVad gpu: Silero VAD on vAi instead of the CPU (comparisons only).
            intent.getStringExtra("asrVad")?.let { v ->
                s.asr?.vadChoice = if (v.equals("gpu", true)) ai.vai.app.asr.VadBackend.GPU else ai.vai.app.asr.VadBackend.CPU
            }
            s.asr?.transcribeFile(wav, paced = intent.getBooleanExtra("asrPaced", true))
            return
        }
        // Debug only: the face swap tab end to end (tools/run_android_e2e.py faceswap): the reference
        // added and the photo opened as their buttons do, then N swaps, one vai-qa line each, and
        // the last result in files/qa/faceswap-result.png. Consent stays the user's: the runner
        // ticks the dialog first, and nothing runs without it.
        // Debug only: references added as the album button adds them (comma-separated paths), nothing else.
        intent.getStringExtra("faceswapAddRefs")?.let { list ->
            val s = state ?: return
            val fs = s.faceswap ?: return
            s.tab = ai.vai.app.ui.Tab.FaceSwap
            lifecycleScope.launch {
                if (!fs.consented) { Log.i("vai-qa", "{\"faceswap\":true,\"error\":\"no consent\"}"); return@launch }
                fs.addReferences(list.split(',').filter { it.isNotBlank() })?.join()
                Log.i("vai-qa", buildJsonObject { put("faceswap", true); put("step", "refsAdded"); put("references", fs.references.size)
                    put("error", fs.error ?: ""); put("notice", fs.notice?.kind ?: "") }.toString())
            }
            return
        }
        intent.getStringExtra("faceswapPhoto")?.let { photo ->
            val s = state ?: return
            val fs = s.faceswap ?: return
            s.tab = ai.vai.app.ui.Tab.FaceSwap
            lifecycleScope.launch { faceswapRuns(fs, intent.getStringExtra("faceswapRef"), photo, intent.getIntExtra("faceswapRuns", 1)) }
            return
        }
        // Debug only: N load / unload cycles SAM 3.1 <-> Gemma 3 1B, memory logged after each step (leak check).
        intent.getIntExtra("residencyCycles", 0).takeIf { it > 0 }?.let { n ->
            val s = state ?: return
            lifecycleScope.launch { residencyCycles(s, n) }
            return
        }
        val path = intent.getStringExtra("openImage")
        val prompt = intent.getStringExtra("prompt")
        val load = intent.getBooleanExtra("loadModel", false)
        if (path == null && prompt == null && !load) return
        val s = state ?: return
        s.tab = ai.vai.app.ui.Tab.Vision
        s.vision.mode = ai.vai.app.vision.VisionMode.Single
        lifecycleScope.launch {
            if (load) s.vision.loadModel()?.join()
            // No openImage: the prompt on the image already open (text the shell cannot type).
            if (path != null) s.vision.openImage(path).join()
            if (prompt != null) {
                s.vision.prompt = prompt
                s.vision.run()?.join()
            }
            val r = s.vision.result
            Log.i(TAG, "opened $path, prompt=$prompt, error=${s.vision.error}, presence=${r?.presenceScore}, " +
                "instances=" + r?.instances?.joinToString(";") { i -> "%.6f@%.2f,%.2f,%.2f,%.2f".format(i.score, i.box.x0, i.box.y0, i.box.x1, i.box.y1) })
        }
    }

    private suspend fun faceswapRuns(fs: ai.vai.app.faceswap.FaceSwapViewModel, ref: String?, photo: String, runs: Int) {
        fun qa(build: kotlinx.serialization.json.JsonObjectBuilder.() -> Unit) =
            Log.i("vai-qa", buildJsonObject { put("faceswap", true); build() }.toString())
        if (!fs.consented) { qa { put("error", "no consent") }; return }
        fs.changeAutoRun(false)   // the runner swaps itself, once per run
        if (ref != null) {
            fs.addReferences(listOf(ref))?.join()
            qa { put("step", "reference"); put("references", fs.references.size); put("loadMs", fs.loadMs ?: -1.0)
                put("identityMs", fs.identityMs ?: -1.0); put("error", fs.error ?: "") }
        }
        fs.openPhoto(photo)?.join()
        qa { put("step", "photo"); put("faces", fs.faces.size); put("enabled", fs.enabled.size)
            put("detectMs", fs.detectMs ?: -1.0); put("error", fs.error ?: "") }
        for (i in 0 until runs) {
            fs.swap()?.join()
            val st = fs.stats
            qa { put("step", "swap"); put("run", i); put("swapped", st?.swapped ?: 0); put("alignMs", st?.alignMs ?: -1.0)
                put("generatorMs", st?.generatorMs ?: -1.0); put("pasteMs", st?.pasteMs ?: -1.0); put("totalMs", st?.totalMs ?: -1.0)
                put("error", fs.error ?: "") }
        }
        val out = File(File(filesDir, "qa").apply { mkdirs() }, "faceswap-result.png")
        fs.result?.let { r -> withContext(Dispatchers.IO) { env.io.writeOverlayPng(out.path, r.argb, r.width, r.height, emptyList()) } }
        qa { put("step", "done"); put("result", if (fs.result != null) out.path else "") }
    }

    private suspend fun residencyCycles(s: AppState, n: Int) {
        val r = s.residency ?: return
        fun mem(step: String, i: Int) {
            val m = env.memReader.read()
            Log.i("vai-qa", buildJsonObject {
                put("cycle", i); put("step", step); put("rssMb", m.appRssMb); put("gpuMb", m.appGpuMb); put("availMb", m.availMb)
            }.toString())
        }
        mem("start", 0)
        for (i in 1..n) {
            s.vision.loadModel()?.join(); mem("sam3 loaded", i)
            r.unloadNow(ai.vai.app.residency.Slot.Vision); mem("sam3 unloaded", i)
            if (s.llm.selectedId != "gemma3-1b") s.llm.select("gemma3-1b")
            s.llm.load().join(); mem("gemma loaded", i)
            r.unloadNow(ai.vai.app.residency.Slot.Llm); kotlinx.coroutines.delay(500); mem("gemma unloaded", i)
        }
        Log.i("vai-qa", "{\"cyclesDone\":$n}")
    }

    private fun runSelfTest(name: String) {
        if (name != "sam3-golden") return
        val out = File(env.resultsDir, "sam3-golden.json")
        lifecycleScope.launch {
            env.resultsDir.mkdirs()
            out.delete()
            val json = withContext(engineDispatcher) {
                val backend = env.segmentation.native.takeIf { it.unavailableReason == null }
                    ?: return@withContext buildJsonObject { put("passed", false); put("error", "SAM 3.1 not installed") }
                try {
                    Sam3GoldenCheck.run(backend, env.io, File(filesDir, "golden")) { VaiNative.processMemory() }.json
                } catch (e: Throwable) {
                    buildJsonObject { put("passed", false); put("error", e.stackTraceToString()) }
                }
            }
            File(env.resultsDir, "sam3-golden.json.part").apply { writeText(json.toString()); renameTo(out) }
            Log.i(TAG, "selftest sam3-golden -> $out")
        }
    }

    companion object {
        const val TAG = "vai-app"
    }
}
