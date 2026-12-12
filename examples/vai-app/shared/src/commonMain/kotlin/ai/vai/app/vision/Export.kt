/*=============================================================================
  Written by   (contributor)
  Vision       The overlay (instance colours over the image, alpha 0.5, box
               outlines) as ARGB pixels, and the JSON export:
                 {"image": {...}, "prompt", "model", "backend", "thresholds",
                  "presenceScore", "instances": [{"id", "label", "score",
                  "bbox_xyxy", "bbox_xywh", "area", "segmentation":
                  {"size": [h, w], "counts": "<COCO RLE>"}}], "notice"}
               Labels are drawn by the platform (it has the fonts).
=============================================================================*/

package ai.vai.app.vision

import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlin.math.roundToInt

object Palette {
    /** Distinct, colour-blind-aware hues (Okabe-Ito order, then extras), ARGB. */
    val colors = intArrayOf(
        0xFF0072B2.toInt(), 0xFFE69F00.toInt(), 0xFF009E73.toInt(), 0xFFCC79A7.toInt(),
        0xFF56B4E9.toInt(), 0xFFD55E00.toInt(), 0xFFF0E442.toInt(), 0xFF7F3C8D.toInt(),
        0xFF11A579.toInt(), 0xFF3969AC.toInt(), 0xFFF2B701.toInt(), 0xFFE73F74.toInt(),
    )

    fun of(index: Int) = colors[((index % colors.size) + colors.size) % colors.size]
}

/** One instance as shown: its binary mask at the image's size and the colour it gets. */
class ShownInstance(val instance: SegInstance, val mask: BinaryMask, val color: Int)

object Overlay {

    /** Masks blended at [alpha] over the image, box outlines [stroke] px wide. Returns new ARGB pixels. */
    fun compose(image: RgbImage, shown: List<ShownInstance>, alpha: Float = 0.5f, stroke: Int = 3): IntArray {
        val out = image.argb.copyOf()
        val w = image.width
        val h = image.height
        for (s in shown) {
            require(s.mask.width == w && s.mask.height == h) { "mask ${s.mask.width}x${s.mask.height} on image ${w}x$h" }
            val cr = (s.color shr 16) and 0xFF
            val cg = (s.color shr 8) and 0xFF
            val cb = s.color and 0xFF
            for (i in out.indices) {
                if (!s.mask.bits[i]) continue
                val p = out[i]
                val r = (((p shr 16) and 0xFF) * (1 - alpha) + cr * alpha).roundToInt()
                val g = (((p shr 8) and 0xFF) * (1 - alpha) + cg * alpha).roundToInt()
                val b = ((p and 0xFF) * (1 - alpha) + cb * alpha).roundToInt()
                out[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        for (s in shown) {
            val b = PostProcess.clamp(s.instance.box, w, h)
            val x0 = b.x0.toInt(); val y0 = b.y0.toInt()
            val x1 = (b.x1.toInt() - 1).coerceAtLeast(x0); val y1 = (b.y1.toInt() - 1).coerceAtLeast(y0)
            val c = s.color or (0xFF shl 24)
            for (t in 0 until stroke) {
                for (x in x0..x1) {
                    if (y0 + t in 0 until h && x in 0 until w) out[(y0 + t) * w + x] = c
                    if (y1 - t in 0 until h && x in 0 until w) out[(y1 - t) * w + x] = c
                }
                for (y in y0..y1) {
                    if (x0 + t in 0 until w && y in 0 until h) out[y * w + x0 + t] = c
                    if (x1 - t in 0 until w && y in 0 until h) out[y * w + x1 - t] = c
                }
            }
        }
        return out
    }
}

object SegExport {
    const val NOTICE = "Masks from SAM 3.1 are subject to the SAM License (facebook/sam3.1). " +
        "Results of the stub backend are synthetic test data."

    fun json(
        result: SegResult,
        shown: List<ShownInstance>,
        imageName: String,
        confidence: Float,
        maskThreshold: Float,
        model: String,
    ): JsonObject = buildJsonObject {
        put("image", buildJsonObject {
            put("file", imageName)
            put("width", result.imageWidth)
            put("height", result.imageHeight)
        })
        put("prompt", result.prompt)
        put("model", model)
        put("backend", result.backend)
        put("thresholds", buildJsonObject {
            put("confidence", confidence)
            put("mask", maskThreshold)
        })
        put("presenceScore", result.presenceScore)
        put("instances", buildJsonArray {
            for (s in shown) {
                val i = s.instance
                add(buildJsonObject {
                    put("id", i.id)
                    put("label", i.label)
                    put("score", i.score)
                    put("bbox_xyxy", nums(i.box.x0, i.box.y0, i.box.x1, i.box.y1))
                    put("bbox_xywh", nums(i.box.x0, i.box.y0, i.box.width, i.box.height))
                    put("area", s.mask.area)
                    put("segmentation", buildJsonObject {
                        put("size", JsonArray(listOf(JsonPrimitive(s.mask.height), JsonPrimitive(s.mask.width))))
                        put("counts", Rle.encode(s.mask))
                    })
                })
            }
        })
        put("notice", NOTICE)
    }

    private fun nums(vararg v: Float) = JsonArray(v.map { JsonPrimitive((it * 100).roundToInt() / 100.0) })
}
