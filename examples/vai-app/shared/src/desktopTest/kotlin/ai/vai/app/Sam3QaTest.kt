/*=============================================================================
  Written by   (contributor)
  Test         SAM 3.1 used like a user, on the Mac: the real Vision tab (real
               weights, GPU) with photos switched and many concepts typed into
               the prompt field (present, parts, attributes, absent, odd input).
               Runs only with -Pvai.qa=PLAN.json (tools/qa_sam3.py writes it):
                 {"out": DIR, "images": {name: path}, "plan": [[name, [prompt, ...]], ...]}
               Per run it records what the tab shows (kept instances, scores,
               boxes, presence, prompt and image time) with a screenshot, and
               writes the decoded pixels so demo-sam3 can run on the same ones.
               Then the behaviour checks: a new photo clears the old masks, a
               new prompt reuses the image's ViT, cancel mid-encode and
               mid-prompt, six rapid taps on Segment make one run.
               Output: DIR/qa-desktop.json, DIR/screens-desktop/, DIR/qa/decoded-desktop/.
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.ChatViewModel
import ai.vai.app.desktop.DesktopPaths
import ai.vai.app.diag.DesktopDiagnostics
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.engine.NativeTextEngineProvider
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import ai.vai.app.ui.Tab
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.NativeSam3Backend
import ai.vai.app.vision.VisionViewModel
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.assert
import androidx.compose.ui.test.isEnabled
import androidx.compose.ui.test.onNodeWithTag
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextClearance
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.runDesktopComposeUiTest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import org.junit.Assume.assumeTrue
import java.io.File
import kotlin.test.Test
import kotlin.time.Duration.Companion.minutes

class Sam3QaTest {
    private val planFile = System.getProperty("vai.qa")?.let(::File)
    private val io = DesktopVisionIo()

    private fun row(photo: String, prompt: String, vm: VisionViewModel, backend: NativeSam3Backend, shot: String?, ui: Boolean) =
        buildJsonObject {
            val r = vm.result
            put("photo", photo); put("prompt", prompt); put("via", if (ui) "typed in the tab" else "set")
            put("backend", vm.backendName)
            put("decoded", "$photo.png")
            if (r != null && r.prompt == prompt) {
                put("presence", r.presenceScore); put("promptMs", r.millis); put("imageMs", backend.imageMs)
                put("size", buildJsonArray { add(JsonPrimitive(r.imageWidth)); add(JsonPrimitive(r.imageHeight)) })
                fun inst(i: ai.vai.app.vision.SegInstance) = buildJsonObject {
                    put("score", i.score)
                    put("box", buildJsonArray { for (v in floatArrayOf(i.box.x0, i.box.y0, i.box.x1, i.box.y1)) add(JsonPrimitive(v)) })
                }
                put("all", JsonArray(r.instances.map(::inst)))
                put("kept", JsonArray(r.instances.filter { it.score >= vm.confidence }.map(::inst)))
                put("shownOnScreen", vm.shown.size)
            }
            if (shot != null) put("shot", shot)
        }

    @OptIn(ExperimentalTestApi::class)
    @Test
    fun promptsTimesPhotos() {
        assumeTrue("QA off (-Pvai.qa=PLAN.json)", planFile != null)
        val plan = Json.parseToJsonElement(planFile!!.readText()).jsonObject
        val out = File(plan["out"]!!.jsonPrimitive.content)
        val screens = File(out, "screens-desktop").apply { mkdirs() }
        val decoded = File(out, "qa/decoded-desktop").apply { mkdirs() }
        val images = plan["images"]!!.jsonObject.mapValues { it.value.jsonPrimitive.content }
        val store = FileModelStore(DesktopPaths.models)
        check(store.state(ModelCatalog.sam3).complete) { "SAM 3.1 is not installed in ${DesktopPaths.models}" }

        val ui = TestEnv.uiScope("ui-qa")
        val worker = TestEnv.workerDispatcher("engine-qa")
        val backend = NativeSam3Backend(store.dir(ModelCatalog.sam3))
        val vm = VisionViewModel(backend, io, ui, worker)
        val provider = NativeTextEngineProvider(store)
        val s = AppState(
            vision = vm,
            vlm = ChatViewModel(Task.VLM, provider, ui, worker),
            llm = ChatViewModel(Task.LLM, provider, ui, worker),
            models = ModelsViewModel(store, ui, Dispatchers.IO),
            diagnostics = DiagnosticsViewModel(DesktopDiagnostics(), ui, worker),
            initialTab = Tab.Vision,
        )
        val rows = ArrayList<JsonObject>()
        val checks = ArrayList<JsonObject>()
        fun check(name: String, ok: Boolean, detail: String) {
            checks += buildJsonObject { put("check", name); put("ok", ok); put("detail", detail) }
        }
        fun save() = File(out, "qa-desktop.json").writeText(buildJsonObject {
            put("rows", JsonArray(rows)); put("checks", JsonArray(checks))
        }.toString())
        val platform = FakePlatform()

        try {
            runDesktopComposeUiTest(1100, 860, testTimeout = 60.minutes) {
                setContent { App(s, platform) }
                onNodeWithTag("vision_load").performClick()
                waitFor(300_000, "SAM 3.1 loaded") { vm.modelLoaded && !vm.busy }

                fun open(photo: String) {
                    platform.images = listOf(images.getValue(photo))
                    onNodeWithTag("vision_open").performClick()
                    waitFor(300_000, "open $photo") { vm.imagePath == images[photo] && !vm.busy }
                    check(vm.error == null) { "open $photo: ${vm.error}" }
                    val img = vm.image!!
                    io.writeOverlayPng(File(decoded, "$photo.png").path, img.argb, img.width, img.height, emptyList())
                }

                fun type(p: String) {
                    onNodeWithTag("vision_prompt").performTextClearance()
                    if (p.isNotEmpty()) onNodeWithTag("vision_prompt").performTextInput(p)
                    waitForIdle()
                }

                /** Type [p], tap Segment, wait for its result; a screenshot named [shot]. */
                fun prompt(photo: String, p: String, shot: String?): JsonObject {
                    type(p)
                    val before = vm.runs
                    if (p.isBlank()) {
                        // Segment is disabled for an empty concept: nothing may run.
                        val enabled = runCatching { onNodeWithTag("vision_run").assert(isEnabled()) }.isSuccess
                        if (enabled) onNodeWithTag("vision_run").performClick()
                        Thread.sleep(500)
                        val r = buildJsonObject {
                            put("photo", photo); put("prompt", p); put("via", "typed in the tab"); put("backend", vm.backendName)
                            put("segmentEnabled", enabled); put("ran", vm.runs != before)
                            put("verdict", if (vm.runs == before && !enabled) "ok: Segment disabled, nothing ran" else "BUG: an empty concept ran")
                            if (shot != null) put("shot", shot)
                        }
                        if (shot != null) shotTo(screens, shot)
                        return r
                    }
                    onNodeWithTag("vision_run").performClick()
                    waitFor(300_000, "prompt '$p'") { vm.runs > before && !vm.busy }
                    check(vm.error == null) { "'$p': ${vm.error}" }
                    if (shot != null) shotTo(screens, shot)
                    return row(photo, p, vm, backend, shot, true)
                }

                val plans = plan["plan"]!!.jsonArray.map { it.jsonArray[0].jsonPrimitive.content to it.jsonArray[1].jsonArray.map { p -> p.jsonPrimitive.content } }
                for ((photo, prompts) in plans) {
                    open(photo)
                    for ((k, p) in prompts.withIndex()) {
                        rows += prompt(photo, p, "qa_${photo}_%02d".format(k))
                        save()
                        println("[qa] $photo '${p.take(30)}': ${rows.last()["kept"]?.jsonArray?.size ?: "-"} kept")
                    }
                }

                // A new photo clears the old masks (the result is dropped with the old image).
                val first = plans[0].first
                val second = plans[1].first
                open(first)
                prompt(first, plans[0].second[0], null)
                val hadMasks = vm.shown.size
                platform.images = listOf(images.getValue(second))
                onNodeWithTag("vision_open").performClick()
                waitFor(60_000, "the new photo shown") { vm.imagePath == images[second] }
                val clearedAtOnce = vm.result == null && vm.shown.isEmpty()
                shotTo(screens, "qa_switch_during_encode")
                waitFor(300_000, "encoded") { !vm.busy }
                shotTo(screens, "qa_switch_after")
                check("a new photo clears the old masks", hadMasks > 0 && clearedAtOnce && vm.result == null,
                    "$hadMasks mask(s) on $first; none as soon as $second is shown, none after its encode " +
                        "(qa_switch_during_encode, qa_switch_after)")

                // A new prompt on the same image: the ViT is not run again; the old masks go.
                val p1 = prompt(second, plans[1].second[0], null)
                val img0 = backend.imageMs
                val t0 = System.nanoTime()
                val p2 = prompt(second, plans[1].second.getOrElse(1) { "ear" }, "qa_same_image_new_prompt")
                val wall = (System.nanoTime() - t0) / 1e6
                check("a new prompt reuses the image's ViT", backend.imageMs == img0 && wall < 0.6 * (img0 + p1["promptMs"]!!.jsonPrimitive.content.toDouble()),
                    "image encode ${"%.0f".format(img0)} ms (once); new prompt ${"%.0f".format(p2["promptMs"]!!.jsonPrimitive.content.toDouble())} ms, " +
                        "${"%.0f".format(wall)} ms wall; result is for '${vm.result?.prompt}'")
                check("the new prompt's masks replace the old ones", vm.result?.prompt == plans[1].second.getOrElse(1) { "ear" },
                    "shown ${vm.shown.size} for '${vm.result?.prompt}'")

                // Cancel mid-encode: the UI is free at once, no half-encoded image stays.
                platform.images = listOf(images.getValue(first))
                onNodeWithTag("vision_open").performClick()
                waitFor(60_000, "encoding") { vm.stage == "image" }
                Thread.sleep(150)
                shotTo(screens, "qa_cancel_before")
                val tc = System.nanoTime()
                onNodeWithTag("vision_cancel").performClick()
                waitFor(30_000, "cancelled") { !vm.busy }
                val freeMs = (System.nanoTime() - tc) / 1e6
                waitForIdle()
                shotTo(screens, "qa_cancel_after")
                check("cancel mid-encode frees the UI", freeMs < 1000 && vm.image == null && vm.status == "cancelled",
                    "idle ${"%.0f".format(freeMs)} ms after Cancel; image ${if (vm.image == null) "dropped" else "KEPT"}; status ${vm.status}")
                open(first)
                val after = prompt(first, plans[0].second[0], null)
                check("after a cancel the next run works", (after["kept"]?.jsonArray?.size ?: 0) > 0,
                    "kept ${after["kept"]?.jsonArray?.size} for '${plans[0].second[0]}'")

                // Cancel mid-prompt: the last result stays on screen.
                type(plans[0].second.getOrElse(1) { "leash" })
                onNodeWithTag("vision_run").performClick()
                waitFor(30_000, "prompt running") { vm.stage == "prompt" }
                onNodeWithTag("vision_cancel").performClick()
                waitFor(30_000, "cancelled") { !vm.busy }
                check("cancel mid-prompt keeps the last result", vm.result?.prompt == plans[0].second[0] && vm.status == "cancelled",
                    "shown: '${vm.result?.prompt}', status ${vm.status}")
                // The cancelled prompt's GPU work finishes on the worker; the next one queues behind it.
                val again = prompt(first, plans[0].second.getOrElse(1) { "leash" }, null)
                check("after a cancelled prompt the next one works", again["all"] != null, "kept ${again["kept"]?.jsonArray?.size}")

                // Six rapid taps on Segment: one run.
                type(plans[0].second.getOrElse(2) { "nose" })
                val r0 = vm.runs
                repeat(6) { onNodeWithTag("vision_run").performClick() }
                waitFor(60_000, "idle") { !vm.busy }
                Thread.sleep(500)
                waitForIdle()
                shotTo(screens, "qa_rapid_taps")
                check("six rapid taps on Segment make one run", vm.runs - r0 == 1, "${vm.runs - r0} run(s)")

                save()
            }
        } finally {
            save()
            VaiNative.stop(true)
            runBlocking(worker) { backend.close() }
            worker.close()
        }
    }
}

@OptIn(ExperimentalTestApi::class)
private fun ComposeUiTest.shotTo(dir: File, name: String) {
    val f = shot(name)
    f.copyTo(File(dir, "$name.png"), overwrite = true)
    f.delete()
}
