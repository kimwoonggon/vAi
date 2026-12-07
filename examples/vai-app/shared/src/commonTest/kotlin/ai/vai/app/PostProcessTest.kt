/*=============================================================================
  Written by   (contributor)
  Test         Host post-processing: filter, mask threshold and resize, boxes
               and the image-to-view fit.
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.BinaryMask
import ai.vai.app.vision.Box
import ai.vai.app.vision.Fit
import ai.vai.app.vision.PostProcess
import ai.vai.app.vision.SegInstance
import ai.vai.app.vision.SoftMask
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class PostProcessTest {
    private fun inst(id: Int, score: Float) = SegInstance(id, "x", score, Box(0f, 0f, 1f, 1f), SoftMask(1, 1, floatArrayOf(1f)))

    @Test
    fun filterKeepsAtOrAboveConfidenceBestFirst() {
        val all = listOf(inst(0, 0.3f), inst(1, 0.9f), inst(2, 0.5f), inst(3, 0.49f))
        assertEquals(listOf(1, 2), PostProcess.filter(all, 0.5f).map { it.id })
        assertEquals(4, PostProcess.filter(all, 0f).size)
        assertTrue(PostProcess.filter(all, 0.95f).isEmpty())
    }

    @Test
    fun binarizeAtSameSizeIsAPlainThreshold() {
        val m = SoftMask(2, 2, floatArrayOf(0.1f, 0.5f, 0.51f, 0.9f))
        assertEquals(listOf(false, false, true, true), PostProcess.binarize(m, 2, 2, 0.5f).bits.toList())
        assertEquals(listOf(false, true, true, true), PostProcess.binarize(m, 2, 2, 0.2f).bits.toList())
    }

    @Test
    fun higherThresholdNeverGrowsTheMask() {
        val w = 16
        val m = SoftMask(w, w, FloatArray(w * w) { i -> ((i % w) + (i / w)).toFloat() / (2 * w) })
        var last = Int.MAX_VALUE
        for (t in listOf(0.1f, 0.3f, 0.5f, 0.7f, 0.9f)) {
            val area = PostProcess.binarize(m, 40, 40, t).area
            assertTrue(area <= last, "area $area at $t > $last")
            last = area
        }
    }

    @Test
    fun upsamplingIsBilinearWithHalfPixelCentres() {
        // 2x1 mask [0, 1] -> 4x1: centres at 0.25, 0.75, 1.25, 1.75 in mask units -> 0, 0.25, 0.75, 1 (edges clamp)
        val m = SoftMask(2, 1, floatArrayOf(0f, 1f))
        val samples = (0 until 4).map { PostProcess.sample(m, (it + 0.5f) * 0.5f, 0.5f) }
        assertEquals(listOf(0f, 0.25f, 0.75f, 1f), samples)
        assertEquals(listOf(false, false, true, true), PostProcess.binarize(m, 4, 1, 0.5f).bits.toList())
    }

    @Test
    fun boxOfMaskUsesPixelEdges() {
        val bits = BooleanArray(5 * 4)
        bits[1 * 5 + 2] = true
        bits[2 * 5 + 3] = true
        assertEquals(Box(2f, 1f, 4f, 3f), PostProcess.boxOf(BinaryMask(5, 4, bits)))
        assertNull(PostProcess.boxOf(BinaryMask(2, 2, BooleanArray(4))))
    }

    @Test
    fun boxScalingAndConversions() {
        assertEquals(Box(10f, 20f, 50f, 80f), PostProcess.toPixels(Box(0.1f, 0.2f, 0.5f, 0.8f), 100, 100))
        assertEquals(Box(5f, 10f, 25f, 40f), PostProcess.scale(Box(10f, 20f, 50f, 80f), 100, 100, 50, 50))
        assertEquals(Box(2f, 3f, 300f, 300f), PostProcess.scale(Box(1f, 1f, 150f, 100f), 150, 100, 300, 300))
        assertEquals(Box(0.4f, 0.3f, 0.6f, 0.7f), PostProcess.cxcywhToXyxy(0.5f, 0.5f, 0.2f, 0.4f).let {
            Box(r(it.x0), r(it.y0), r(it.x1), r(it.y1))
        })
        assertEquals(Box(0f, 0f, 10f, 5f), PostProcess.clamp(Box(-3f, -1f, 12f, 9f), 10, 5))
    }

    private fun r(x: Float) = kotlin.math.round(x * 1000) / 1000

    @Test
    fun fitLetterboxesAndInverts() {
        // 200 x 100 image in a 400 x 400 view: scale 2, vertical bars of 100
        val fit = Fit.of(200, 100, 400f, 400f)
        assertEquals(Fit(2f, 0f, 100f), fit)
        assertEquals(Box(20f, 120f, 60f, 160f), fit.toView(Box(10f, 10f, 30f, 30f)))
        assertEquals(10f to 10f, fit.toImage(20f, 120f))
        // tall image in a wide view: horizontal bars
        val tall = Fit.of(100, 200, 400f, 200f)
        assertEquals(Fit(1f, 150f, 0f), tall)
    }
}
