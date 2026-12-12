/*=============================================================================
  Written by   (contributor)
  Vision       COCO run-length encoding of a binary mask (pycocotools'
               maskApi.c, re-written from its documented format): runs over
               the mask in column-major order, starting with a run of zeros,
               and the compressed string form (6-bit chunks + 48, each run
               after the second stored as the difference to the one two back).
               The JSON export writes {"size": [h, w], "counts": "<string>"},
               which pycocotools.mask.decode reads.
=============================================================================*/

package ai.vai.app.vision

object Rle {

    /** Uncompressed counts: alternating run lengths, zeros first, column-major. */
    fun counts(mask: BinaryMask): IntArray {
        val runs = ArrayList<Int>()
        var current = false
        var run = 0
        for (x in 0 until mask.width) for (y in 0 until mask.height) {
            val v = mask.bits[y * mask.width + x]
            if (v != current) {
                runs.add(run)
                run = 0
                current = v
            }
            run++
        }
        runs.add(run)
        return runs.toIntArray()
    }

    /** The mask back from its counts. */
    fun decode(counts: IntArray, width: Int, height: Int): BinaryMask {
        val bits = BooleanArray(width * height)
        var i = 0
        var v = false
        for (run in counts) {
            repeat(run) {
                val x = i / height
                val y = i % height
                if (v) bits[y * width + x] = true
                i++
            }
            v = !v
        }
        require(i == width * height) { "counts cover $i of ${width * height} pixels" }
        return BinaryMask(width, height, bits)
    }

    /** Compressed string form (rleToString). */
    fun toCocoString(counts: IntArray): String {
        val sb = StringBuilder()
        for (i in counts.indices) {
            var x = counts[i].toLong()
            if (i > 2) x -= counts[i - 2].toLong()
            var more = true
            while (more) {
                var c = (x and 0x1f).toInt()
                x = x shr 5
                more = if (c and 0x10 != 0) x != -1L else x != 0L
                if (more) c = c or 0x20
                sb.append((c + 48).toChar())
            }
        }
        return sb.toString()
    }

    /** Counts from the compressed string (rleFrString). */
    fun fromCocoString(s: String): IntArray {
        val out = ArrayList<Int>()
        var p = 0
        while (p < s.length) {
            var x = 0L
            var k = 0
            var more = true
            while (more) {
                val c = s[p].code - 48
                x = x or ((c and 0x1f).toLong() shl (5 * k))
                more = c and 0x20 != 0
                p++
                k++
                if (!more && (c and 0x10) != 0) x = x or (-1L shl (5 * k))
            }
            if (out.size > 2) x += out[out.size - 2]
            out.add(x.toInt())
        }
        return out.toIntArray()
    }

    fun encode(mask: BinaryMask): String = toCocoString(counts(mask))
}
