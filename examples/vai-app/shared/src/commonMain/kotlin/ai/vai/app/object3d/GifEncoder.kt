/*=============================================================================
  Written by   (contributor)
  3D           An animated GIF (GIF89a, loops forever) from 0xAARRGGBB frames,
               in plain Kotlin for platforms with no GIF writer (Android).

               One palette for all frames: the 255 most common colours on a
               5-bit-per-channel grid (each the mean of its cell), every pixel
               mapped to the nearest. Index 255 is spare. LZW as in the GIF89a
               spec (variable code size up to 12 bits, a clear code when full).
=============================================================================*/

package ai.vai.app.object3d

object GifEncoder
{
    fun encode(frames: List<IntArray>, width: Int, height: Int, delayMs: Int): ByteArray
    {
        require(frames.isNotEmpty() && width in 1..65535 && height in 1..65535)
        frames.forEach { require(it.size == width * height) { "frame size" } }
        val (palette, lut) = palette(frames)
        val out = Bytes()
        out.ascii("GIF89a")
        out.u16(width); out.u16(height)
        out.u8(0xF7)            // global colour table, 8 bits per primary, 256 entries
        out.u8(0); out.u8(0)    // background index, aspect
        for (c in palette) { out.u8(c shr 16 and 0xFF); out.u8(c shr 8 and 0xFF); out.u8(c and 0xFF) }
        // NETSCAPE2.0: loop forever.
        out.u8(0x21); out.u8(0xFF); out.u8(11); out.ascii("NETSCAPE2.0"); out.u8(3); out.u8(1); out.u16(0); out.u8(0)
        val delay = (delayMs / 10).coerceIn(0, 65535)
        val idx = ByteArray(width * height)
        for (f in frames) {
            out.u8(0x21); out.u8(0xF9); out.u8(4); out.u8(0x04); out.u16(delay); out.u8(0); out.u8(0)
            out.u8(0x2C); out.u16(0); out.u16(0); out.u16(width); out.u16(height); out.u8(0)
            for (i in f.indices) idx[i] = lut[key(f[i])]
            lzw(idx, out)
        }
        out.u8(0x3B)
        return out.toByteArray()
    }

    private fun key(argb: Int): Int = (argb shr 9 and 0x7C00) or (argb shr 6 and 0x3E0) or (argb shr 3 and 0x1F)

    /** The 256-entry palette (0xRRGGBB) and the 15-bit-cell to index map. */
    private fun palette(frames: List<IntArray>): Pair<IntArray, ByteArray>
    {
        val count = LongArray(32768); val r = LongArray(32768); val g = LongArray(32768); val b = LongArray(32768)
        for (f in frames) for (p in f) {
            val k = key(p)
            count[k]++; r[k] += (p shr 16 and 0xFF).toLong(); g[k] += (p shr 8 and 0xFF).toLong(); b[k] += (p and 0xFF).toLong()
        }
        val used = (0 until 32768).filter { count[it] > 0 }.sortedByDescending { count[it] }.take(255)
        val palette = IntArray(256)
        used.forEachIndexed { i, k ->
            val n = count[k]
            palette[i] = ((r[k] / n).toInt() shl 16) or ((g[k] / n).toInt() shl 8) or (b[k] / n).toInt()
        }
        val lut = ByteArray(32768)
        for (k in 0 until 32768) {
            if (count[k] == 0L) continue
            val cr = (k shr 10 and 31) * 8 + 4; val cg = (k shr 5 and 31) * 8 + 4; val cb = (k and 31) * 8 + 4
            var best = 0; var bestD = Int.MAX_VALUE
            for (i in used.indices) {
                val c = palette[i]
                val dr = (c shr 16 and 0xFF) - cr; val dg = (c shr 8 and 0xFF) - cg; val db = (c and 0xFF) - cb
                val d = 2 * dr * dr + 4 * dg * dg + 3 * db * db
                if (d < bestD) { bestD = d; best = i }
            }
            lut[k] = best.toByte()
        }
        return palette to lut
    }

    /** One image's data: min code size 8, then the LZW codes in sub-blocks of at most 255 bytes. */
    private fun lzw(idx: ByteArray, out: Bytes)
    {
        val clear = 256; val end = 257
        out.u8(8)
        val blocks = Bytes()
        var acc = 0; var bits = 0
        fun emit(code: Int, size: Int) {
            acc = acc or (code shl bits); bits += size
            while (bits >= 8) { blocks.u8(acc and 0xFF); acc = acc ushr 8; bits -= 8 }
        }
        val table = HashMap<Int, Int>(8192)
        var next = 258; var size = 9
        emit(clear, size)
        var prefix = idx[0].toInt() and 0xFF
        for (i in 1 until idx.size) {
            val c = idx[i].toInt() and 0xFF
            val k = (prefix shl 8) or c
            val hit = table[k]
            if (hit != null) { prefix = hit; continue }
            emit(prefix, size)
            if (next < 4096) {
                table[k] = next++
                if (next > (1 shl size) && size < 12) size++
            } else {
                emit(clear, size)
                table.clear(); next = 258; size = 9
            }
            prefix = c
        }
        emit(prefix, size)
        emit(end, size)
        if (bits > 0) blocks.u8(acc and 0xFF)
        val data = blocks.toByteArray()
        var p = 0
        while (p < data.size) {
            val n = minOf(255, data.size - p)
            out.u8(n); out.bytes(data, p, n); p += n
        }
        out.u8(0)
    }

    private class Bytes
    {
        private var buf = ByteArray(1 shl 16)
        private var n = 0
        private fun room(k: Int) { if (n + k > buf.size) buf = buf.copyOf(maxOf(buf.size * 2, n + k)) }
        fun u8(v: Int) { room(1); buf[n++] = v.toByte() }
        fun u16(v: Int) { u8(v and 0xFF); u8(v shr 8 and 0xFF) }
        fun ascii(s: String) { for (ch in s) u8(ch.code) }
        fun bytes(src: ByteArray, from: Int, len: Int) { room(len); src.copyInto(buf, n, from, from + len); n += len }
        fun toByteArray(): ByteArray = buf.copyOf(n)
    }
}
