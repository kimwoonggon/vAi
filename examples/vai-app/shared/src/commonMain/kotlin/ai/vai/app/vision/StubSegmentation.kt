/*=============================================================================
  Written by   (contributor)
  Vision       The stand-in for SAM 3 until the port lands: deterministic
               synthetic instances (soft-edged ellipses on a square mask grid,
               as SAM 3 stretches every image to 1008 x 1008 and returns 288 x 288
               masks), so the UI, the sliders, the export and the tests have
               something real-shaped. Same prompt + same image size = same
               result, bit for bit. Scores are spread out so the confidence
               slider visibly drops instances. The UI marks it as a stub.
=============================================================================*/

package ai.vai.app.vision

import kotlin.math.exp
import kotlin.math.sqrt

class StubSegmentationBackend(
    private val maskSize: Int = 96,
    private val delayMillis: Long = 0,
    private val sleep: (Long) -> Unit = {},
) : SegmentationBackend {
    override val name = "stub"
    override val isReal = false
    override val unavailableReason: String? = null

    private var image: RgbImage? = null
    var segmentCalls = 0
        private set
    var setImageCalls = 0
        private set

    override fun setImage(image: RgbImage) {
        this.image = image
        setImageCalls++
    }

    override fun segment(prompt: String): SegResult {
        val img = checkNotNull(image) { "no image set" }
        segmentCalls++
        if (delayMillis > 0) sleep(delayMillis)
        val concept = prompt.trim().lowercase()
        val instances = if (concept.isEmpty()) emptyList() else synth(concept, img.width, img.height)
        return SegResult(img.width, img.height, prompt.trim(), instances,
            presenceScore = instances.maxOfOrNull { it.score } ?: 0.02f, backend = name, millis = delayMillis.toDouble())
    }

    var clickCalls = 0
        private set

    override val supportsClicks get() = true

    /** A disc around the positive points (or the box filled): no model, for the UI's tests. */
    override fun click(points: List<ClickPoint>, box: Box?, multimask: Boolean, maskInput: FloatArray?): ClickResult {
        val img = checkNotNull(image) { "no image set" }
        clickCalls++
        if (delayMillis > 0) sleep(delayMillis)
        val m = maskSize
        val k = if (multimask) 3 else 1
        val logits = (0 until k).map { c ->
            val r = 0.08f * (c + 1)
            FloatArray(m * m) { i ->
                val fx = ((i % m) + 0.5f) / m
                val fy = ((i / m) + 0.5f) / m
                val inBox = box != null && fx * img.width in box.x0..box.x1 && fy * img.height in box.y0..box.y1
                val near = points.filter { it.positive }.any { p ->
                    val dx = fx - p.x / img.width
                    val dy = fy - p.y / img.height
                    dx * dx + dy * dy < r * r
                }
                val neg = points.filter { !it.positive }.any { p ->
                    val dx = fx - p.x / img.width
                    val dy = fy - p.y / img.height
                    dx * dx + dy * dy < 0.05f * 0.05f
                }
                if ((inBox || near) && !neg) 4f else -4f
            }
        }
        return ClickResult(img.width, img.height, m, logits, FloatArray(k) { 0.9f - 0.1f * it }, 2f, delayMillis.toDouble())
    }

    private fun synth(concept: String, w: Int, h: Int): List<SegInstance> {
        var state = (concept.fold(1469598103934665603L) { acc, c -> (acc xor c.code.toLong()) * 1099511628211L }
            xor (w.toLong() * 73856093L) xor (h.toLong() * 19349663L))
        fun next(): Float {   // xorshift64*, [0, 1)
            state = state xor (state ushr 12); state = state xor (state shl 25); state = state xor (state ushr 27)
            return ((state * 2685821657736338717L) ushr 40).toFloat() / (1L shl 24).toFloat()
        }
        val count = 3 + (next() * 4).toInt()   // 3..6
        val scores = floatArrayOf(0.94f, 0.83f, 0.67f, 0.48f, 0.31f, 0.14f)
        val m = maskSize
        return (0 until count).map { i ->
            val cx = 0.15f + next() * 0.7f
            val cy = 0.15f + next() * 0.7f
            val rx = 0.06f + next() * 0.14f
            val ry = 0.06f + next() * 0.14f
            val prob = FloatArray(m * m)
            for (y in 0 until m) for (x in 0 until m) {
                val dx = ((x + 0.5f) / m - cx) / rx
                val dy = ((y + 0.5f) / m - cy) / ry
                val d = sqrt(dx * dx + dy * dy)
                prob[y * m + x] = 1f / (1f + exp(((d - 1f) * 8f).toDouble()).toFloat())   // 0.5 on the rim
            }
            val mask = SoftMask(m, m, prob)
            val box = PostProcess.boxOf(PostProcess.binarize(mask, m, m, 0.5f))
                ?.let { PostProcess.scale(it, m, m, w, h) } ?: Box(0f, 0f, 0f, 0f)
            SegInstance(i, concept, scores[i] - next() * 0.04f, box, mask)
        }
    }
}
