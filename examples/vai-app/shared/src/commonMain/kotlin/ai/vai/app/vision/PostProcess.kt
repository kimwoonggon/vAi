/*=============================================================================
  Written by   (contributor)
  Vision       Host-side post-processing of a SegResult, so the sliders and
               toggles never re-run the model:
                 filter      score >= confidence, sorted by score
                 binarize    soft mask -> binary at any output size (bilinear
                             on the probabilities, then the mask threshold:
                             SAM's own order, upsample logits then cut)
                 boxes       normalized <-> pixels, a box around a mask, and
                             the fit of an image into a view (letterbox)
=============================================================================*/

package ai.vai.app.vision

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** A binary mask, [height, width] row-major, 1 = inside. */
class BinaryMask(val width: Int, val height: Int, val bits: BooleanArray) {
    init {
        require(bits.size == width * height)
    }

    val area: Int get() = bits.count { it }

    operator fun get(x: Int, y: Int) = bits[y * width + x]
}

object PostProcess {

    /** Instances at or above [confidence], best first. */
    fun filter(instances: List<SegInstance>, confidence: Float): List<SegInstance> =
        instances.filter { it.score >= confidence }.sortedByDescending { it.score }

    /** The probability at continuous mask coordinates (pixel centres at i + 0.5), clamped at the edges. */
    fun sample(mask: SoftMask, fx: Float, fy: Float): Float {
        val x = (fx - 0.5f).coerceIn(0f, (mask.width - 1).toFloat())
        val y = (fy - 0.5f).coerceIn(0f, (mask.height - 1).toFloat())
        val x0 = floor(x).toInt()
        val y0 = floor(y).toInt()
        val x1 = min(x0 + 1, mask.width - 1)
        val y1 = min(y0 + 1, mask.height - 1)
        val ax = x - x0
        val ay = y - y0
        val p = mask.prob
        val w = mask.width
        val top = p[y0 * w + x0] * (1 - ax) + p[y0 * w + x1] * ax
        val bottom = p[y1 * w + x0] * (1 - ax) + p[y1 * w + x1] * ax
        return top * (1 - ay) + bottom * ay
    }

    /**
     * The soft mask resized to [outWidth] x [outHeight] (bilinear, half-pixel centres, like
     * align_corners=False) and cut at [threshold]: inside where the probability is > threshold.
     */
    fun binarize(mask: SoftMask, outWidth: Int, outHeight: Int, threshold: Float): BinaryMask {
        require(outWidth > 0 && outHeight > 0)
        val bits = BooleanArray(outWidth * outHeight)
        val sx = mask.width.toFloat() / outWidth
        val sy = mask.height.toFloat() / outHeight
        if (mask.width == outWidth && mask.height == outHeight) {
            for (i in bits.indices) bits[i] = mask.prob[i] > threshold
            return BinaryMask(outWidth, outHeight, bits)
        }
        for (y in 0 until outHeight) {
            val fy = (y + 0.5f) * sy
            for (x in 0 until outWidth) {
                bits[y * outWidth + x] = sample(mask, (x + 0.5f) * sx, fy) > threshold
            }
        }
        return BinaryMask(outWidth, outHeight, bits)
    }

    /** The tight box around a mask's pixels (pixel edges: x1 = last column + 1), or null when empty. */
    fun boxOf(mask: BinaryMask): Box? {
        var x0 = Int.MAX_VALUE
        var y0 = Int.MAX_VALUE
        var x1 = -1
        var y1 = -1
        for (y in 0 until mask.height) for (x in 0 until mask.width) {
            if (mask.bits[y * mask.width + x]) {
                x0 = min(x0, x); y0 = min(y0, y); x1 = max(x1, x); y1 = max(y1, y)
            }
        }
        return if (x1 < 0) null else Box(x0.toFloat(), y0.toFloat(), (x1 + 1).toFloat(), (y1 + 1).toFloat())
    }

    /** A normalized (0..1) xyxy box in pixels of a [width] x [height] image. */
    fun toPixels(normalized: Box, width: Int, height: Int) =
        Box(normalized.x0 * width, normalized.y0 * height, normalized.x1 * width, normalized.y1 * height)

    /** A box from one image size to another (e.g. full image -> preview). */
    fun scale(box: Box, fromWidth: Int, fromHeight: Int, toWidth: Int, toHeight: Int): Box {
        val sx = toWidth.toFloat() / fromWidth
        val sy = toHeight.toFloat() / fromHeight
        return Box(box.x0 * sx, box.y0 * sy, box.x1 * sx, box.y1 * sy)
    }

    /** A normalized centre-size box (cx, cy, w, h), as DETR heads give it, to normalized xyxy. */
    fun cxcywhToXyxy(cx: Float, cy: Float, w: Float, h: Float) = Box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

    /** Clamped to the image. */
    fun clamp(box: Box, width: Int, height: Int) = Box(
        box.x0.coerceIn(0f, width.toFloat()), box.y0.coerceIn(0f, height.toFloat()),
        box.x1.coerceIn(0f, width.toFloat()), box.y1.coerceIn(0f, height.toFloat()),
    )
}

/**
 * An image fitted into a view without distortion: image pixel (x, y) shows at
 * (offsetX + x * scale, offsetY + y * scale).
 */
data class Fit(val scale: Float, val offsetX: Float, val offsetY: Float) {
    fun toView(box: Box) = Box(offsetX + box.x0 * scale, offsetY + box.y0 * scale,
        offsetX + box.x1 * scale, offsetY + box.y1 * scale)

    /** The image pixel under a view point (may be outside the image). */
    fun toImage(vx: Float, vy: Float): Pair<Float, Float> = ((vx - offsetX) / scale) to ((vy - offsetY) / scale)

    companion object {
        fun of(imageWidth: Int, imageHeight: Int, viewWidth: Float, viewHeight: Float): Fit {
            val scale = min(viewWidth / imageWidth, viewHeight / imageHeight)
            return Fit(scale, (viewWidth - imageWidth * scale) / 2f, (viewHeight - imageHeight * scale) / 2f)
        }
    }
}
