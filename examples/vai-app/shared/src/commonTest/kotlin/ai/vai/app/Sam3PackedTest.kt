/*=============================================================================
  Written by   (contributor)
  Test         Sam3Packed: the JNI's float array into a SegResult (layout,
               ids follow the query, masks in order, bad sizes refused).
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.Box
import ai.vai.app.vision.Sam3Packed
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class Sam3PackedTest {
    private fun packed(m: Int, vararg inst: FloatArray, masks: List<FloatArray>): FloatArray {
        val head = floatArrayOf(0.9f, m.toFloat(), inst.size.toFloat(), 12.5f)
        return inst.fold(head) { a, b -> a + b } + masks.fold(FloatArray(0)) { a, b -> a + b }
    }

    @Test
    fun parsesHeaderInstancesAndMasks() {
        val a = floatArrayOf(144f, 0.97f, 150f, 36f, 497f, 628f)
        val b = floatArrayOf(7f, 0.40f, 1f, 2f, 3f, 4f)
        val ma = floatArrayOf(0.1f, 0.2f, 0.3f, 0.4f)
        val mb = floatArrayOf(0.9f, 0.8f, 0.7f, 0.6f)
        val r = Sam3Packed.parse(packed(2, a, b, masks = listOf(ma, mb)), 640, 640, "dog", "SAM 3.1")
        assertEquals(0.9f, r.presenceScore)
        assertEquals(12.5, r.millis)
        assertEquals(listOf(144, 7), r.instances.map { it.id })
        assertEquals(Box(150f, 36f, 497f, 628f), r.instances[0].box)
        assertEquals(0.97f, r.instances[0].score)
        assertContentEquals(ma, r.instances[0].mask.prob)
        assertContentEquals(mb, r.instances[1].mask.prob)
        assertEquals(2, r.instances[1].mask.width)
        assertEquals("dog", r.instances[1].label)
    }

    @Test
    fun noInstances() {
        val r = Sam3Packed.parse(floatArrayOf(0.01f, 288f, 0f, 3f), 10, 20, "cat", "SAM 3.1")
        assertEquals(0, r.instances.size)
        assertEquals(10, r.imageWidth)
    }

    @Test
    fun refusesAWrongSize() {
        assertFailsWith<IllegalArgumentException> {
            Sam3Packed.parse(floatArrayOf(0.5f, 2f, 1f, 0f, 1f, 0.5f, 0f, 0f, 1f, 1f, 0.1f), 4, 4, "x", "SAM 3.1")
        }
    }
}
