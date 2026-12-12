/*=============================================================================
  Written by   (contributor)
  Source       SAM 3.1's answer as the JNI hands it over (one float array,
               vai_app_jni.cpp sam3Segment) into a SegResult:
                 [0] presence  [1] maskSize M  [2] n  [3] promptMs
                 then n x (query, score, x0, y0, x1, y1)   image pixels
                 then n x M*M mask probabilities, row-major
               Every instance keeps its query index as its id, so a colour or a
               toggle follows the query, not its rank.
=============================================================================*/

package ai.vai.app.vision

object Sam3Packed {
    const val HEADER = 4
    const val PER_INSTANCE = 6

    fun parse(packed: FloatArray, imageWidth: Int, imageHeight: Int, prompt: String, backend: String): SegResult {
        require(packed.size >= HEADER) { "sam3: ${packed.size} floats" }
        val presence = packed[0]
        val m = packed[1].toInt()
        val n = packed[2].toInt()
        val millis = packed[3].toDouble()
        val plane = m * m
        val masksAt = HEADER + n * PER_INSTANCE
        require(n >= 0 && m >= 0 && packed.size == masksAt + n * plane) {
            "sam3: ${packed.size} floats for $n instances of ${m}x$m"
        }
        val instances = (0 until n).map { i ->
            val o = HEADER + i * PER_INSTANCE
            SegInstance(
                id = packed[o].toInt(),
                label = prompt,
                score = packed[o + 1],
                box = Box(packed[o + 2], packed[o + 3], packed[o + 4], packed[o + 5]),
                mask = SoftMask(m, m, packed.copyOfRange(masksAt + i * plane, masksAt + (i + 1) * plane)),
            )
        }
        return SegResult(imageWidth, imageHeight, prompt, instances, presence, backend, millis)
    }

    /** sam3Click's floats: K, maskSize, objectScore, ms, iou[K], logits[K * maskSize^2]. */
    fun parseClick(f: FloatArray, width: Int, height: Int): ClickResult {
        require(f.size >= 4) { "click: ${f.size} floats" }
        val k = f[0].toInt()
        val m = f[1].toInt()
        val plane = m * m
        require(f.size == 4 + k + k * plane) { "click: ${f.size} floats for $k masks of ${m}x$m" }
        return ClickResult(width, height, m, (0 until k).map { f.copyOfRange(4 + k + it * plane, 4 + k + (it + 1) * plane) },
            f.copyOfRange(4, 4 + k), f[2], f[3].toDouble())
    }
}
