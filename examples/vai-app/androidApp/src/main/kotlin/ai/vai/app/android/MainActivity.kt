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
    private var state by mutableStateOf<AppState?>(null)
    private var startError by mutableStateOf<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        env = AndroidEnvironment(applicationContext)
        platform = AndroidPlatform(this, env)
        setContent {
            val s = state
            Box(Modifier.fillMaxSize().safeDrawingPadding().semantics { testTagsAsResourceId = true }) {
                when {
                    s != null -> {
                        App(s, platform)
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
                env.debugStub = intent?.getBooleanExtra("stubVision", false) == true &&
                    (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) != 0
                state = env.appState(lifecycleScope)
                intent?.getStringExtra("selftest")?.let { runSelfTest(it) }
                intent?.let { openFromIntent(it) }
                if (debuggable) startQaLog(state!!)
            } catch (e: Throwable) {
                startError = e.message ?: e.toString()
                Log.e(TAG, "start failed", e)
            }
        }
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
    private fun startQaLog(s: AppState) {
        val qaDir = File(filesDir, "qa").apply { mkdirs() }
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
     * --es prompt alone segments it on the image already open.
     */
    private fun openFromIntent(intent: android.content.Intent) {
        if ((applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE) == 0) return
        val path = intent.getStringExtra("openImage")
        val prompt = intent.getStringExtra("prompt")
        if (path == null && prompt == null) return
        val s = state ?: return
        s.tab = ai.vai.app.ui.Tab.Vision
        s.vision.mode = ai.vai.app.vision.VisionMode.Single
        lifecycleScope.launch {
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
