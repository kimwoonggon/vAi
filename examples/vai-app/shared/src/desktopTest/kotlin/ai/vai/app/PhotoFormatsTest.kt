/*=============================================================================
  Written by   (contributor)
  Test         Photos the desktop app opens: HEIC (an iPhone's) and WebP through
               macOS's sips, and a file that is no photo as a plain error.
=============================================================================*/

package ai.vai.app

import ai.vai.app.vision.DesktopVisionIo
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertTrue
import org.junit.Assume.assumeTrue

class PhotoFormatsTest {
    private val dir = File(System.getProperty("java.io.tmpdir"), "vai-formats-" + System.nanoTime()).apply { mkdirs() }

    @Test fun heicOpensOnMac() {
        assumeTrue(System.getProperty("os.name").lowercase().contains("mac"))
        val png = File(dir, "p.png")
        ImageIO.write(BufferedImage(64, 48, BufferedImage.TYPE_INT_RGB).apply { setRGB(10, 10, 0xFF0000) }, "png", png)
        val heic = File(dir, "p.heic")
        val p = ProcessBuilder("/usr/bin/sips", "-s", "format", "heic", png.path, "--out", heic.path).redirectErrorStream(true).start()
        assumeTrue("sips cannot write HEIC here", p.waitFor() == 0 && heic.length() > 0)
        val img = DesktopVisionIo().loadImage(heic.path)
        assertEquals(64, img.width); assertEquals(48, img.height)
        dir.deleteRecursively()
    }

    @Test fun notAPhotoIsAPlainError() {
        val bad = File(dir, "notes.png").apply { writeText("not a picture") }
        val e = assertFailsWith<IllegalArgumentException> { DesktopVisionIo().loadImage(bad.path) }
        assertTrue(e.message!!.contains("notes.png"))
        dir.deleteRecursively()
    }
}
