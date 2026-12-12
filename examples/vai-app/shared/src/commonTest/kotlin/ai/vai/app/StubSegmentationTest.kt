/*=============================================================================
  Written by   (contributor)
  Test         The stub is deterministic and shaped like SAM 3's output.
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.StubSegmentationBackend
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertNotEquals
import kotlin.test.assertTrue

class StubSegmentationTest {
    private fun run(prompt: String, w: Int = 320, h: Int = 240) =
        StubSegmentationBackend().apply { setImage(MemoryVisionIo.gradient(w, h)) }.segment(prompt)

    @Test
    fun samePromptSameImageSameBits() {
        val a = run("dog")
        val b = run("  Dog ")
        assertEquals(a.instances.size, b.instances.size)
        for ((x, y) in a.instances.zip(b.instances)) {
            assertEquals(x.score, y.score)
            assertEquals(x.box, y.box)
            assertContentEquals(x.mask.prob, y.mask.prob)
        }
    }

    @Test
    fun differentPromptDifferentResult() {
        assertNotEquals(run("dog").instances.map { it.box }, run("cat").instances.map { it.box })
    }

    @Test
    fun shapedLikeSam3() {
        val r = run("person", 640, 480)
        assertTrue(r.instances.size in 3..6)
        for (i in r.instances) {
            assertTrue(i.score in 0f..1f)
            assertTrue(i.box.x0 >= 0 && i.box.x1 <= 640 && i.box.y1 <= 480 && i.box.width > 0)
            assertTrue(i.mask.prob.all { it in 0f..1f })
        }
        assertEquals(r.instances.maxOf { it.score }, r.presenceScore)
        assertTrue(r.instances.map { it.score }.zipWithNext().all { (a, b) -> a > b }, "scores spread out, best first")
        assertTrue(run("").instances.isEmpty())
    }
}
