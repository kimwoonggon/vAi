/*=============================================================================
  Written by   (contributor)
  Test         GifEncoder (Android's GIF writer) read back by the JDK's GIF
               reader: frame count, size, loop, delay, and colours close.
=============================================================================*/

package ai.vai.app

import ai.vai.app.object3d.GifEncoder
import java.io.ByteArrayInputStream
import javax.imageio.ImageIO
import javax.imageio.metadata.IIOMetadataNode
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class GifEncoderTest {
    private fun frame(w: Int, h: Int, k: Int) = IntArray(w * h) { i ->
        val x = i % w; val y = i / w
        val inside = (x - w / 2 - k * 3) * (x - w / 2 - k * 3) + (y - h / 2) * (y - h / 2) < (w / 4) * (w / 4)
        if (inside) (0xFF shl 24) or ((200 + y % 40) shl 16) or ((120 + x % 60) shl 8) or 40 else 0xFFFFFFFF.toInt()
    }

    @Test
    fun readsBackAsTheFramesWereWritten() {
        val w = 97; val h = 61
        val frames = (0 until 6).map { frame(w, h, it) }
        val bytes = GifEncoder.encode(frames, w, h, 66)
        val reader = ImageIO.getImageReadersByFormatName("gif").next()
        reader.input = ImageIO.createImageInputStream(ByteArrayInputStream(bytes))
        assertEquals(6, reader.getNumImages(true))
        for (n in frames.indices) {
            val img = reader.read(n)
            assertEquals(w, img.width); assertEquals(h, img.height)
            var worst = 0
            for (y in 0 until h) for (x in 0 until w) {
                val a = img.getRGB(x, y); val b = frames[n][y * w + x]
                for (s in listOf(16, 8, 0)) worst = maxOf(worst, abs((a shr s and 0xFF) - (b shr s and 0xFF)))
            }
            assertTrue(worst <= 12, "frame $n: a channel off by $worst")
            val gce = (reader.getImageMetadata(n).getAsTree("javax_imageio_gif_image_1.0") as IIOMetadataNode)
                .getElementsByTagName("GraphicControlExtension").item(0) as IIOMetadataNode
            assertEquals("6", gce.getAttribute("delayTime"))
        }
        val text = String(bytes, Charsets.ISO_8859_1)
        assertTrue("NETSCAPE2.0" in text, "loops forever")
    }

    @Test
    fun aLargeNoisyFrameFillsTheCodeTable() {
        // Many distinct runs: the LZW table fills and clears more than once.
        val w = 360; val h = 360
        var seed = 12345
        val f = IntArray(w * h) { seed = seed * 1103515245 + 12345; (0xFF shl 24) or (seed ushr 8 and 0xFFFFFF) }
        val bytes = GifEncoder.encode(listOf(f, f), w, h, 100)
        val img = ImageIO.read(ByteArrayInputStream(bytes))
        assertEquals(w, img.width)
        // Same quantized index per pixel as an exact re-encode: compare the decoded frame with itself encoded again.
        val again = ImageIO.read(ByteArrayInputStream(GifEncoder.encode(listOf(f), w, h, 100)))
        for (y in 0 until h step 7) for (x in 0 until w step 5) assertEquals(again.getRGB(x, y), img.getRGB(x, y))
    }
}
