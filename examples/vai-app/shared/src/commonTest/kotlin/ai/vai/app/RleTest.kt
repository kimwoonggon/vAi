/*=============================================================================
  Written by   (contributor)
  Test         COCO RLE against pycocotools 2.0 (mask.encode on Fortran-order
               uint8 arrays, values recorded once), and round trips.
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.BinaryMask
import ai.vai.app.vision.Rle
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

class RleTest {
    /** A mask from numpy-style slices: [rows) x [cols) set to 1. */
    private fun mask(h: Int, w: Int, vararg rects: IntArray): BinaryMask {
        val bits = BooleanArray(w * h)
        for (r in rects) for (y in r[0] until r[1]) for (x in r[2] until r[3]) bits[y * w + x] = true
        return BinaryMask(w, h, bits)
    }

    @Test
    fun matchesPycocotoolsSmall() {
        // m = zeros((4,5)); m[1:3,1:4] = 1; m[0,4] = 1  ->  b'522000OO2'
        val m = mask(4, 5, intArrayOf(1, 3, 1, 4), intArrayOf(0, 1, 4, 5))
        assertEquals("522000OO2", Rle.encode(m))
    }

    @Test
    fun matchesPycocotoolsNegativeDeltas() {
        // m2 = zeros((7,9)); m2[2:6,3:8] = 1; m2[0:2,0] = 1; m2[6,8] = 1  ->  b'02e02^O00000004M'
        val m = mask(7, 9, intArrayOf(2, 6, 3, 8), intArrayOf(0, 2, 0, 1), intArrayOf(6, 7, 8, 9))
        assertEquals("02e02^O00000004M", Rle.encode(m))
    }

    @Test
    fun matchesPycocotoolsWithHole() {
        // big = zeros((60,70)); big[5:50,10:60] = 1; big[20:30,20:30] = 0
        val bits = BooleanArray(70 * 60)
        for (y in 5 until 50) for (x in 10 until 60) bits[y * 70 + x] = true
        for (y in 20 until 30) for (x in 20 until 30) bits[y * 70 + x] = false
        val expected = "mb0]1?000000000000000000ROK55KK55KK55KK55KK55KK55KK55KK55KK55KK55i00000000000000" +
            "000000000000000000000000000000000000000000000cb0"
        assertEquals(128, expected.length)
        assertEquals(expected, Rle.encode(BinaryMask(70, 60, bits)))
    }

    @Test
    fun allOnesAndAllZeros() {
        assertEquals("09", Rle.encode(BinaryMask(3, 3, BooleanArray(9) { true })))
        assertEquals("9", Rle.encode(BinaryMask(3, 3, BooleanArray(9))))
    }

    @Test
    fun countsAreColumnMajorZerosFirst() {
        // 2x2 with only (x=1, y=0) set: column-major order is (0,0),(0,1),(1,0),(1,1) -> 2 zeros, 1 one, 1 zero
        val m = BinaryMask(2, 2, booleanArrayOf(false, true, false, false))
        assertContentEquals(intArrayOf(2, 1, 1), Rle.counts(m))
    }

    @Test
    fun roundTripsRandomMasks() {
        val rnd = Random(7)
        repeat(50) {
            val w = 1 + rnd.nextInt(40)
            val h = 1 + rnd.nextInt(40)
            val density = rnd.nextFloat()
            val m = BinaryMask(w, h, BooleanArray(w * h) { rnd.nextFloat() < density })
            val counts = Rle.counts(m)
            assertContentEquals(counts, Rle.fromCocoString(Rle.toCocoString(counts)))
            assertContentEquals(m.bits, Rle.decode(counts, w, h).bits)
        }
    }

    @Test
    fun largeRunsSurviveCompression() {
        val counts = intArrayOf(0, 5_000_000, 3, 4_999_000, 17)
        assertContentEquals(counts, Rle.fromCocoString(Rle.toCocoString(counts)))
    }
}
