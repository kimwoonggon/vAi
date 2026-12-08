/*=============================================================================
  Written by   (contributor)
  Test         JNI smoke tests on the Mac's GPU (KosmicKrisp), real weights from
               the model store. Run only with -Pvai.smoke=true (tools/run_all.sh);
               a model whose files are missing is reported as skipped, not passed.
               Per model (FP16):
                 load, one short greedy turn with a known answer (a sanity
                 check of accuracy, not a parity test: that is each port's
                 conformance.py), a second turn on the KV cache, determinism
                 (reset + same turn = the same token ids, greedy and sampled),
                 stop after 3 tokens, finite timings; Gemma also in FP32.
               Then the real LLM and VLM in the app's UI, screenshotted.
               SAM 3.1 (installed by its prepare step; -Pvai.sam3.import=DIR
               links a folder prepare-assets.py made): every kept instance
               against demo-sam3's --out JSON (<resultDir>/sam3/golden/png):
               count, query, score, pixel box, mask IoU at image size; the
               new-prompt-on-the-same-image time; then the real Vision tab
               (one image, a new prompt on it, a batch of 4), screenshotted.
               Results: <vai.resultDir>/smoke/<model>.json for the report.
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.ChatViewModel
import ai.vai.app.chat.GenParams
import ai.vai.app.chat.GenStats
import ai.vai.app.desktop.DesktopPaths
import ai.vai.app.diag.DesktopDiagnostics
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.engine.NativeTextEngine
import ai.vai.app.engine.NativeTextEngineProvider
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import ai.vai.app.ui.Tab
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.NativeSam3Backend
import ai.vai.app.vision.Sam3GoldenCheck
import ai.vai.app.vision.PostProcess
import ai.vai.app.vision.Rle
import ai.vai.app.vision.VisionMode
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlin.math.abs
import ai.vai.app.vision.StubSegmentationBackend
import ai.vai.app.vision.VisionViewModel
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.FixMethodOrder
import org.junit.runners.MethodSorters
import kotlin.time.Duration.Companion.minutes
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import org.junit.Assume.assumeTrue
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

// Device first, then every model alone, then the UI with real models, then load/unload cycles:
// all in ONE process (before BufferPool::trim / DescriptorSetPool the sixth load aborted).
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class JniSmokeTest {
    private val enabled = System.getProperty("vai.smoke") == "true"
    private val store = FileModelStore(DesktopPaths.models)
    private val provider = NativeTextEngineProvider(store)
    private val only = System.getProperty("vai.smokeModels")?.split(',')?.map { it.trim() }?.toSet()
    private val smokeDir = File(TestEnv.resultDir, "smoke").apply { mkdirs() }

    private fun want(spec: ModelSpec) = only == null || spec.id in only

    private data class Case(val prompt: String, val images: List<String>, val expect: List<String>, val followUp: String, val expectFollow: List<String>)

    private fun case(spec: ModelSpec) = if (spec.task == Task.VLM) Case(
        "Describe this image in one sentence.", listOf(TestEnv.dogJpg.path), listOf("dog", "corgi", "puppy"),
        "What colour is its fur? Answer in a few words.", listOf("brown", "tan", "white", "orange", "golden", "fawn"),
    ) else Case(
        "What is the capital of France? Answer in one short sentence.", emptyList(), listOf("Paris"),
        "And the capital of Germany? One short sentence.", listOf("Berlin"),
    )

    private fun stats(s: GenStats, text: String) = buildJsonObject {
        put("text", text); put("promptTokens", s.promptTokens); put("newTokens", s.newTokens)
        put("prefillMs", s.prefillMs); put("decodeMs", s.decodeMs); put("tokPerSec", s.decodeTokensPerSecond)
        put("stopReason", s.stopReason); put("peakMiB", s.peakMiB); put("residentMiB", s.residentMiB)
    }

    @Test
    fun a_nativeLibraryAndDevice() {
        assumeTrue("smoke tests off (-Pvai.smoke=true)", enabled)
        assertNull(VaiNative.loadError)
        val vk = DesktopDiagnostics.parse(VaiNative.vulkanInfo())
        val devices = vk["devices"].toString()
        assertTrue(devices.contains("\"shaderFloat16\":true"), "FP16 arithmetic on the GPU")
        assertTrue(devices.contains("\"synchronization2\":true"))
        val build = DesktopDiagnostics.parse(VaiNative.buildInfo())
        assertTrue(File(build["shaderDir"].toString().trim('"')).isDirectory, "the SPIR-V folder exists")
        File(smokeDir, "device.json").writeText(buildJsonObject {
            put("vulkan", vk); put("build", build); put("vai", DesktopDiagnostics.parse(VaiNative.vaiDeviceInfo()))
        }.toString())
    }

    @Test
    fun b_everyTextModel() {
        assumeTrue("smoke tests off (-Pvai.smoke=true)", enabled)
        assertNull(VaiNative.loadError)
        val summary = ArrayList<JsonObject>()
        for (spec in ModelCatalog.all.filter { it.task != Task.VISION && want(it) }) {
            val missing = provider.unavailableReason(spec)
            if (missing != null) {
                summary += buildJsonObject { put("model", spec.id); put("status", "skipped"); put("reason", missing) }
                continue
            }
            summary += runModel(spec, fp16 = true)
            if (spec.id == "gemma3-1b") summary += runModel(spec, fp16 = false)
        }
        File(smokeDir, "summary.json").writeText(buildJsonObject {
            putJsonArray("models") { summary.forEach { add(it) } }
        }.toString())
        val ran = summary.filter { it["status"].toString().trim('"') != "skipped" }
        assertTrue(ran.isNotEmpty(), "no model files present: download them in the Models tab")
        val failed = ran.filter { it["status"].toString().trim('"') != "pass" }
        assertTrue(failed.isEmpty(), "failed: $failed")
    }

    private fun runModel(spec: ModelSpec, fp16: Boolean): JsonObject {
        val c = case(spec)
        val checks = LinkedHashMap<String, Boolean>()
        val t0 = System.nanoTime()
        val engine = provider.load(spec, fp16, spec.defaultContext) {} as NativeTextEngine
        val loadMs = (System.nanoTime() - t0) / 1e6
        try {
            val greedy = GenParams(temperature = 0f, topK = 1, maxTokens = 40)
            val sb = StringBuilder()
            val first = engine.generate(c.prompt, c.images, greedy) { sb.append(it) }
            val text1 = sb.toString()
            checks["non-empty reply"] = text1.isNotBlank()
            checks["expected word (${c.expect.joinToString("/")})"] = c.expect.any { text1.contains(it, ignoreCase = true) }
            checks["finite timings"] = first.prefillMs.isFinite() && first.decodeMs.isFinite() && first.prefillMs > 0

            val sb2 = StringBuilder()
            val second = engine.generate(c.followUp, emptyList(), greedy) { sb2.append(it) }
            checks["second turn uses history (${c.expectFollow.joinToString("/")})"] =
                c.expectFollow.any { sb2.toString().contains(it, ignoreCase = true) }
            checks["context grows"] = second.contextUsed > first.contextUsed

            engine.reset()
            val again = engine.generate(c.prompt, c.images, greedy) {}
            checks["greedy deterministic (same token ids)"] = again.tokenIds == first.tokenIds

            val sampled = GenParams(temperature = 0.8f, topK = 40, maxTokens = 16)
            engine.reset()
            val s1 = engine.generate(c.prompt, c.images, sampled) {}
            engine.reset()
            val s2 = engine.generate(c.prompt, c.images, sampled) {}
            checks["sampling deterministic per seed after reset"] = s1.tokenIds == s2.tokenIds

            // Stop: ask for a stop from the token callback after 3 tokens.
            engine.reset()
            var n = 0
            val stopped = engine.generate(c.prompt, c.images, GenParams(0f, 1, 64)) { if (++n == 3) VaiNative.stop(true) }
            checks["stop ends the reply"] = stopped.stopReason == "stopped" && stopped.newTokens <= 4

            val pass = checks.values.all { it }
            val out = buildJsonObject {
                put("model", spec.id); put("name", spec.displayName); put("precision", if (fp16) "FP16" else "FP32")
                put("status", if (pass) "pass" else "fail"); put("loadMs", loadMs)
                putJsonObject("checks") { checks.forEach { (k, v) -> put(k, v) } }
                put("turn1", stats(first, text1)); put("turn2", stats(second, sb2.toString()))
            }
            File(smokeDir, "${spec.id}-${if (fp16) "fp16" else "fp32"}.json").writeText(out.toString())
            return out
        } finally {
            engine.close()
        }
    }

    /** The real models in the app: one LLM and one VLM turn through the UI, screenshotted. */
    @OptIn(ExperimentalTestApi::class)
    @Test
    fun c_realModelsInTheUi() {
        assumeTrue("smoke tests off (-Pvai.smoke=true)", enabled)
        val llmSpec = ModelCatalog.gemma3_1b
        val vlmSpec = ModelCatalog.smolvlm2_500m   // the VLM tab's default
        assumeTrue(provider.unavailableReason(llmSpec) == null && provider.unavailableReason(vlmSpec) == null)
        val ui = TestEnv.uiScope("ui-real")
        val worker = TestEnv.workerDispatcher("engine-real")
        val s = AppState(
            vision = VisionViewModel(StubSegmentationBackend(), DesktopVisionIo(), ui, worker),
            vlm = ChatViewModel(Task.VLM, provider, ui, worker),
            llm = ChatViewModel(Task.LLM, provider, ui, worker),
            models = ModelsViewModel(store, ui, Dispatchers.IO),
            diagnostics = DiagnosticsViewModel(DesktopDiagnostics(), ui, worker),
            initialTab = Tab.Llm,
        )
        try {
            // A real VLM prefill takes seconds: the default 1 min whole-test limit is too short.
            runDesktopComposeUiTest(1360, 880, testTimeout = 10.minutes) {
                setContent { App(s, FakePlatform(images = listOf(TestEnv.dogJpg.path, TestEnv.camHigh.path))) }
                s.llm.load(); waitFor(180_000, "LLM load") { s.llm.isLoaded }
                onNodeWithTag("chat_input").performTextInput("한국의 수도는 어디인가요? 한 문장으로 답해 주세요.")
                onNodeWithTag("chat_send").performClick()
                waitFor(180_000, "LLM reply") { s.llm.messages.size == 2 && !s.llm.generating }
                assertNull(s.llm.messages[1].error)
                assertTrue(s.llm.messages[1].text.contains("서울"), s.llm.messages[1].text)
                s.llm.messages[1].stats!!.let { assertTrue(it.firstTokenMs > 0 && it.totalMs >= it.firstTokenMs && it.newTokens > 0, "$it") }
                onNodeWithTag("chat_stats").assertExists()
                shot("20_real_llm_gemma3")
                s.llm.unload()

                s.tab = Tab.Vlm
                waitForIdle()
                // Two photos picked at once, in order, then one question about both.
                onNodeWithTag("chat_attach").performClick()
                waitForIdle()
                assertEquals(listOf(TestEnv.dogJpg.path, TestEnv.camHigh.path), s.vlm.attachments.toList())
                s.vlm.load(); waitFor(180_000, "VLM load") { s.vlm.isLoaded }
                onNodeWithTag("chat_input").performTextInput("There are two images. Describe each in one sentence.")
                onNodeWithTag("chat_send").performClick()
                // Streaming: the reply's text is seen growing while it is still being generated.
                val seen = sortedSetOf<Int>()
                waitFor(300_000, "VLM reply") {
                    s.vlm.messages.getOrNull(1)?.let { if (it.streaming) seen += it.text.length }
                    s.vlm.messages.size == 2 && !s.vlm.generating
                }
                assertNull(s.vlm.messages[1].error)
                assertTrue(seen.count { it > 0 } >= 2, "no partial reply seen while streaming: $seen")
                assertTrue(Regex("dog|corgi|puppy", RegexOption.IGNORE_CASE).containsMatchIn(s.vlm.messages[1].text))
                val st = s.vlm.messages[1].stats!!
                assertTrue(st.firstTokenMs > 0 && st.decodeTokensPerSecond > 0 && st.totalMs >= st.firstTokenMs, "$st")
                shot("21_real_vlm_smolvlm2")
            }
        } finally {
            // Whatever happened, no engine outlives the test: stop, unload, wait for the closes.
            VaiNative.stop(true)
            runBlocking(ui.coroutineContext) { s.llm.unload(); s.vlm.unload() }
            Thread.sleep(200)
            runBlocking(worker) {}
            worker.close()
        }
    }

    /**
     * Eight more load/unload cycles in this same process (on top of the models and the UI
     * above), through the JNI the app uses: each load's footprint stays near the first
     * one's, the descriptor sets keep coming, and the shared pool is empty after unload.
     */
    @Test
    fun d_loadUnloadCycles() {
        assumeTrue("smoke tests off (-Pvai.smoke=true)", enabled)
        val specs = listOf(ModelCatalog.lfm2vl_450m, ModelCatalog.llama3_1b).filter { provider.unavailableReason(it) == null }
        assumeTrue("needs LFM2.5-VL or Llama", specs.isNotEmpty())
        fun mem() = DesktopDiagnostics.parse(VaiNative.processMemory())
        fun num(o: JsonObject, k: String) = o[k].toString().toDouble()
        val rows = ArrayList<JsonObject>()
        val firstLoad = HashMap<String, Double>()
        repeat(8) { i ->
            val spec = specs[i % specs.size]
            val engine = provider.load(spec, true, 1024) {} as NativeTextEngine
            val loaded = num(mem(), "footprintMiB")
            engine.close()
            val after = mem()
            val gpu = after["gpu"] as JsonObject
            rows += buildJsonObject {
                put("cycle", i + 1); put("model", spec.id); put("loadedFootprintMiB", loaded)
                put("unloadedFootprintMiB", num(after, "footprintMiB")); put("gpu", gpu)
            }
            val first = firstLoad.getOrPut(spec.id) { loaded }
            assertTrue(loaded < first + 1024, "cycle ${i + 1} ${spec.id}: $loaded MiB vs first $first MiB")
            assertEquals(0.0, num(gpu, "sharedPoolPooledMiB"), "shared pool trimmed on unload")
        }
        File(smokeDir, "cycles.json").writeText(buildJsonObject { putJsonArray("cycles") { rows.forEach { add(it) } } }.toString())
    }

    private val sam = ModelCatalog.sam3

    /** SAM 3.1 installed: through its prepare step (an import with -Pvai.sam3.import) when not yet. */
    private fun sam3Ready(): Boolean {
        if (!store.state(sam).complete && System.getProperty("vai.sam3.import") != null) {
            store.download(sam, { _, _, _ -> }, { false })
        }
        return store.state(sam).complete
    }

    /**
     * SAM 3.1 against demo-sam3 on the same pixels (Sam3GoldenCheck, the check the Android
     * app's self-test runs too): kept queries, presence and scores within 5e-3, boxes within
     * 1 px, masks at IoU >= 0.98.
     */
    @Test
    fun e_sam3AgainstTheDemo() {
        assumeTrue("smoke tests off (-Pvai.smoke=true)", enabled)
        assumeTrue("SAM 3.1 not installed (prepare it, or -Pvai.sam3.import=DIR)", sam3Ready())
        val golden = File(TestEnv.resultDir, "sam3/golden/png")
        assumeTrue("no demo-sam3 goldens in $golden", File(golden, "demo-dog-dog.json").isFile)
        val backend = NativeSam3Backend(store.dir(sam))
        try {
            val r = Sam3GoldenCheck.run(backend, DesktopVisionIo(), golden) { VaiNative.processMemory() }
            File(smokeDir, "sam3.json").writeText(r.json.toString())
            assertTrue(r.failures.isEmpty(), r.failures.joinToString("\n"))
            // A new prompt on a cached image: no ViT, about a second (the demo: ~1.0 s).
            assertTrue(r.cachedPromptMs.isNotEmpty() && r.cachedPromptMs.min() < 2500.0, "cached-image prompts: ${r.cachedPromptMs} ms")
        } finally {
            backend.close()
        }
    }

    /** The real Vision tab: one image, a new prompt on it (no re-encode), a batch of four. */
    @OptIn(ExperimentalTestApi::class)
    @Test
    fun f_sam3InTheUi() {
        assumeTrue("smoke tests off (-Pvai.smoke=true)", enabled)
        assumeTrue("SAM 3.1 not installed", sam3Ready())
        val ui = TestEnv.uiScope("ui-sam3")
        val worker = TestEnv.workerDispatcher("engine-sam3")
        val backend = NativeSam3Backend(store.dir(sam))
        val s = AppState(
            vision = VisionViewModel(backend, DesktopVisionIo(), ui, worker),
            vlm = ChatViewModel(Task.VLM, provider, ui, worker),
            llm = ChatViewModel(Task.LLM, provider, ui, worker),
            models = ModelsViewModel(store, ui, Dispatchers.IO),
            diagnostics = DiagnosticsViewModel(DesktopDiagnostics(), ui, worker),
            initialTab = Tab.Vision,
        )
        val timings = buildJsonObject {}.toMutableMap()
        try {
            runDesktopComposeUiTest(1360, 880, testTimeout = 10.minutes) {
                val platform = FakePlatform(images = listOf(TestEnv.dogJpg.path))
                setContent { App(s, platform) }
                onNodeWithTag("vision_load").performClick()
                waitFor(300_000, "SAM 3.1 loaded") { s.vision.modelLoaded && !s.vision.busy }
                onNodeWithTag("vision_open").performClick()
                waitFor(120_000, "encode") { s.vision.preview != null && s.vision.stage == "image" }
                shot("30_real_sam3_encoding")
                waitFor(120_000, "image encoded") { !s.vision.busy && s.vision.status == "image" }
                assertNull(s.vision.error)
                onNodeWithTag("vision_prompt").performTextInput("dog")
                waitForIdle()
                onNodeWithTag("vision_run").performClick()
                waitFor(120_000, "dog") { s.vision.result != null && !s.vision.busy }
                assertNull(s.vision.error)
                assertEquals(1, s.vision.shown.size, "one dog")
                s.vision.timings!!.let { assertTrue(it.promptMs != null && it.totalMs > 0, "$it") }
                onNodeWithTag("vision_timings").assertExists()
                shot("31_real_sam3_dog")

                // A new prompt on the same image: the features are cached.
                ui.onUi { s.vision.prompt = "leash" }
                waitForIdle()
                val t0 = System.nanoTime()
                onNodeWithTag("vision_run").performClick()
                waitFor(120_000, "leash") { s.vision.result?.prompt == "leash" && !s.vision.busy }
                timings["newPromptWallMs"] = kotlinx.serialization.json.JsonPrimitive((System.nanoTime() - t0) / 1e6)
                assertEquals(1, s.vision.shown.size, "one leash")
                shot("32_real_sam3_new_prompt")
                ui.onUi { s.vision.changeConfidence(0.3f); s.vision.changeMaskThreshold(0.3f) }
                waitForIdle()
                assertEquals(2, s.vision.runs, "sliders re-filter on the host")
                shot("33_real_sam3_sliders")

                val folder = File(TestEnv.resultDir, "batch-input-sam3").apply { deleteRecursively(); mkdirs() }
                for (n in listOf("cam_high", "cam_left_wrist", "cam_right_wrist", "dog"))
                    File(TestEnv.repoRoot, "data/images/$n.jpg").copyTo(File(folder, "$n.jpg"), overwrite = true)
                ui.onUi { s.vision.changeConfidence(0.5f); s.vision.changeMaskThreshold(0.5f); s.vision.prompt = "shoe" }
                platform.folder = folder.path
                onNodeWithTag("vision_open_folder").performScrollTo().performClick()
                waitFor(what = "folder") { s.vision.mode == VisionMode.Batch && s.vision.batch.size == 4 }
                val t1 = System.nanoTime()
                onNodeWithTag("vision_batch_run").performScrollTo().performClick()
                waitFor(300_000, "batch") { s.vision.batchDone == 4 && !s.vision.busy }
                timings["batchWallMs"] = kotlinx.serialization.json.JsonPrimitive((System.nanoTime() - t1) / 1e6)
                assertEquals(listOf(1, 0, 0, 0), s.vision.batch.map { it.found }, "shoe: only cam_high")
                shot("34_real_sam3_batch")
                s.vision.openBatchItem(0)
                waitFor(120_000, "reopen") { s.vision.mode == VisionMode.Single && !s.vision.busy && s.vision.preview != null }
                waitFor(120_000, "re-encoded") { s.vision.stage == null }
                shot("35_real_sam3_batch_item")
            }
            File(smokeDir, "sam3-ui.json").writeText(JsonObject(timings).toString())
        } finally {
            VaiNative.stop(true)
            runBlocking(worker) { backend.close() }
            worker.close()
        }
    }
}
