/*=============================================================================
  Written by   (contributor)
  Vision       SAM 3.1 in the app against demo-sam3 (the port's own demo on the
               same vAi), the same check on every target (desktop JniSmokeTest,
               the Android app's self-test): for each (image, prompt) the
               app's backend runs as the Vision tab runs it, and the kept
               instances (score > 0.5, the demo's rule) must be the demo's
               queries, with presence and scores within SCORE_TOL, boxes within
               BOX_TOL px and masks at IoU >= IOU_MIN at image size (the app's
               own bilinear + 0.5 threshold against the demo's RLE).
               The demo ran on PNGs of ImageIO's decode of each JPEG
               (tools/sam3_goldens.sh, <golden>/<image>.png), and the app reads
               the same PNGs here, so both see the same pixels on any platform.
               Every number goes into the result, failures included.
=============================================================================*/

package ai.vai.app.vision

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import java.io.File
import kotlin.math.abs

object Sam3GoldenCheck {
    const val SCORE_TOL = 5e-3f
    const val BOX_TOL = 1f
    const val IOU_MIN = 0.98

    val CASES = listOf(
        "dog" to "dog", "dog" to "leash", "dog" to "blanket",
        "cam_high" to "shoe", "cam_left_wrist" to "shoe", "cam_right_wrist" to "shoe", "dog" to "shoe",
    )

    class Result(val json: JsonObject, val failures: List<String>, val cachedPromptMs: List<Double>)

    /**
     * Runs [CASES] on [backend] (loaded here when it is not) with the PNGs and demo JSONs in
     * [golden]; [memory] gives the process memory as JSON at each stage (or null).
     */
    fun run(backend: NativeSam3Backend, io: VisionIo, golden: File, memory: (() -> String)? = null): Result {
        val failures = ArrayList<String>()
        val rows = ArrayList<JsonObject>()
        val stages = ArrayList<JsonObject>()
        fun stage(name: String) {
            memory?.let { m -> stages += buildJsonObject { put("stage", name); put("memory", Json.parseToJsonElement(m())) } }
        }
        stage("start")
        if (!backend.loaded) backend.load(true) {}
        stage("loaded")
        var current = ""
        for ((image, prompt) in CASES) {
            val img = io.loadImage(File(golden, "$image.png").path)
            val newImage = image != current
            if (newImage) {
                backend.setImage(img)
                stage("image $image")
            }
            current = image
            val r = backend.segment(prompt)
            stage("prompt $image \"$prompt\"")
            val g = Json.parseToJsonElement(File(golden, "demo-$image-$prompt.json").readText()).jsonObject
            val want = g["instances"]!!.jsonArray.map { it.jsonObject }
            val kept = r.instances.filter { it.score > 0.5f }
            val what = "$image \"$prompt\""
            val demoPresence = g["presence"]!!.jsonPrimitive.float
            if (want.map { it["query"]!!.jsonPrimitive.int } != kept.map { it.id })
                failures += "$what: kept queries ${kept.map { it.id }} vs the demo's ${want.map { it["query"] }}"
            if (abs(r.presenceScore - demoPresence) > SCORE_TOL)
                failures += "$what: presence ${r.presenceScore} vs $demoPresence"
            val per = kept.zip(want).map { (a, b) ->
                val box = b["box"]!!.jsonArray.map { it.jsonPrimitive.float }
                val got = listOf(a.box.x0, a.box.y0, a.box.x1, a.box.y1)
                val boxErr = got.zip(box).maxOf { (x, y) -> abs(x - y) }
                val counts = b["mask"]!!.jsonObject["counts"]!!.jsonArray.map { it.jsonPrimitive.int }.toIntArray()
                val ref = Rle.decode(counts, img.width, img.height)
                val mine = PostProcess.binarize(a.mask, img.width, img.height, 0.5f)
                var inter = 0
                var union = 0
                for (i in ref.bits.indices) {
                    if (ref.bits[i] && mine.bits[i]) inter++
                    if (ref.bits[i] || mine.bits[i]) union++
                }
                val iou = if (union == 0) 1.0 else inter.toDouble() / union
                val demoScore = b["score"]!!.jsonPrimitive.float
                if (abs(a.score - demoScore) > SCORE_TOL) failures += "$what q${a.id}: score ${a.score} vs $demoScore"
                if (boxErr > BOX_TOL) failures += "$what q${a.id}: box $got vs $box"
                if (iou < IOU_MIN) failures += "$what q${a.id}: mask IoU $iou"
                buildJsonObject {
                    put("query", a.id); put("score", a.score); put("demoScore", demoScore)
                    put("boxMaxErrPx", boxErr); put("maskIoU", iou)
                }
            }
            rows += buildJsonObject {
                put("image", "$image.png"); put("prompt", prompt); put("newImage", newImage)
                put("imageMs", if (newImage) backend.imageMs else 0.0); put("promptMs", r.millis)
                put("presence", r.presenceScore); put("demoPresence", demoPresence)
                put("candidates", r.instances.size); put("kept", kept.size)
                putJsonArray("instances") { per.forEach { add(it) } }
            }
        }
        val cached = rows.filter { !it["newImage"]!!.jsonPrimitive.content.toBoolean() }
            .map { it["promptMs"]!!.jsonPrimitive.content.toDouble() }
        val json = buildJsonObject {
            put("model", "sam3"); put("precision", "FP16"); put("loadMs", backend.loadMs)
            put("floor", NativeSam3Backend.FLOOR)
            put("tolerance", "presence/score ${SCORE_TOL}, box $BOX_TOL px, mask IoU >= $IOU_MIN")
            put("passed", failures.isEmpty())
            putJsonArray("failures") { failures.forEach { add(kotlinx.serialization.json.JsonPrimitive(it)) } }
            putJsonArray("cases") { rows.forEach { add(it) } }
            if (stages.isNotEmpty()) putJsonArray("stages") { stages.forEach { add(it) } }
        }
        return Result(json, failures, cached)
    }
}
