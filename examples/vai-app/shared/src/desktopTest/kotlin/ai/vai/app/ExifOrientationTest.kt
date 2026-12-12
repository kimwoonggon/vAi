/*=============================================================================
  Written by   (contributor)
  Test         A phone photo is stored sideways with an EXIF orientation tag
               (the emulator's camera: 1280 x 960, orientation 6). The desktop
               decode turns it upright like Android's, so a photo copied from
               the phone shows (and segments) the same way on both.
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.DesktopVisionIo
import java.awt.image.BufferedImage
import java.io.ByteArrayOutputStream
import java.io.File
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertEquals

class ExifOrientationTest {
    /** A 4 x 2 JPEG: left half red, right half blue; with an APP1 Exif orientation tag when [o] != null. */
    private fun jpeg(o: Int?, bigEndian: Boolean = true): File {
        val img = BufferedImage(40, 20, BufferedImage.TYPE_INT_RGB)
        for (y in 0 until 20) for (x in 0 until 40) img.setRGB(x, y, if (x < 20) 0xFF0000 else 0x0000FF)
        val raw = ByteArrayOutputStream().also { ImageIO.write(img, "jpg", it) }.toByteArray()
        val f = File.createTempFile("exif", ".jpg").apply { deleteOnExit() }
        if (o == null) { f.writeBytes(raw); return f }
        fun u16(v: Int) = if (bigEndian) byteArrayOf((v shr 8).toByte(), v.toByte()) else byteArrayOf(v.toByte(), (v shr 8).toByte())
        fun u32(v: Int) = if (bigEndian) byteArrayOf(0, 0, (v shr 8).toByte(), v.toByte()) else byteArrayOf(v.toByte(), (v shr 8).toByte(), 0, 0)
        val tiff = (if (bigEndian) "MM".toByteArray() else "II".toByteArray()) + u16(42) + u32(8) +
            u16(1) + u16(0x0112) + u16(3) + u32(1) + u16(o) + u16(0) + u32(0)
        val body = "Exif".toByteArray() + byteArrayOf(0, 0) + tiff
        val app1 = byteArrayOf(0xFF.toByte(), 0xE1.toByte(), ((body.size + 2) shr 8).toByte(), (body.size + 2).toByte()) + body
        f.writeBytes(raw.copyOfRange(0, 2) + app1 + raw.copyOfRange(2, raw.size))
        return f
    }

    private fun red(argb: Int) = (argb shr 16 and 0xFF) > 128 && (argb and 0xFF) < 128

    @Test
    fun noTagKeepsTheStoredPixels() {
        val img = DesktopVisionIo().loadImage(jpeg(null).path)
        assertEquals(40 to 20, img.width to img.height)
        assertEquals(true, red(img.argb[5 * 40 + 2]))
    }

    @Test
    fun orientation6IsTurnedClockwise() {
        for (be in listOf(true, false)) {
            val img = DesktopVisionIo().loadImage(jpeg(6, be).path)
            assertEquals(20 to 40, img.width to img.height, "big endian $be")
            // Turned 90 degrees clockwise: the stored left (red) is now on top.
            assertEquals(true, red(img.argb[2 * 20 + 10]), "top is red")
            assertEquals(false, red(img.argb[37 * 20 + 10]), "bottom is blue")
        }
    }

    @Test
    fun orientation3And8() {
        val r180 = DesktopVisionIo().loadImage(jpeg(3).path)
        assertEquals(40 to 20, r180.width to r180.height)
        assertEquals(false, red(r180.argb[5 * 40 + 2]), "180: left is blue")
        val r270 = DesktopVisionIo().loadImage(jpeg(8).path)
        assertEquals(20 to 40, r270.width to r270.height)
        assertEquals(false, red(r270.argb[2 * 20 + 10]), "270: top is blue")
        val flip = DesktopVisionIo().loadImage(jpeg(2).path)
        assertEquals(false, red(flip.argb[5 * 40 + 2]), "mirrored: left is blue")
    }
}
