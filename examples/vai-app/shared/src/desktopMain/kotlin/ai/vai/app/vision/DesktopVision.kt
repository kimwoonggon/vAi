/*=============================================================================
  Written by   (contributor)
  Vision       Desktop pieces of the Vision tab:
                 DesktopVisionIo     ImageIO decode, turned upright by the JPEG's
                                     EXIF orientation like Android's decode (a
                                     phone photo is stored sideways with a tag),
                                     the folder listing, PNG with Java2D labels
                 NativeSam3Backend   SAM 3.1 (models/experimental/sam3) through
                                     libvai_app: loads on first use (FP16), the
                                     image's ViT + FPN once per image, then
                                     each prompt on the cached features. It
                                     returns every query scoring >= FLOOR with
                                     its 288 x 288 probability mask, so the
                                     sliders re-filter on the host
                 visionBackend()     SAM 3.1 once installed (no restart); VAI_APP_VISION=stub,
                                     a debug flag, the stub with a STUB badge
=============================================================================*/

package ai.vai.app.vision

import ai.vai.app.desktop.DesktopPaths
import ai.vai.app.model.ModelCatalog
import java.awt.BasicStroke
import java.awt.Font
import java.awt.RenderingHints
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO

class DesktopVisionIo : VisionIo {
    override fun loadImage(path: String): RgbImage {
        val f = File(path)
        require(f.isFile) { "no such file: $path" }
        val img = runCatching { ImageIO.read(f) }.getOrNull() ?: viaSips(f)
            ?: throw IllegalArgumentException("not a photo this app can open (JPEG, PNG, HEIC, WebP, TIFF, BMP, GIF): ${f.name}")
        val w = img.width
        val h = img.height
        val argb = img.getRGB(0, 0, w, h, null, 0, w)
        for (i in argb.indices) argb[i] = argb[i] or (0xFF shl 24)
        return orient(RgbImage(w, h, argb), exifOrientation(File(path)))
    }

    companion object {
        val IMAGE_EXTENSIONS = setOf("jpg", "jpeg", "png", "bmp", "gif", "heic", "heif", "webp", "tif", "tiff")

        /** Formats ImageIO cannot read (HEIC from an iPhone, WebP, ...): macOS's sips makes a PNG. Null elsewhere or when it fails. */
        fun viaSips(f: File): java.awt.image.BufferedImage? = runCatching {
            if (!System.getProperty("os.name").lowercase().contains("mac")) return null
            val tmp = File.createTempFile("vai-photo-", ".png")
            try {
                val p = ProcessBuilder("/usr/bin/sips", "-s", "format", "png", f.path, "--out", tmp.path)
                    .redirectErrorStream(true).redirectOutput(ProcessBuilder.Redirect.DISCARD).start()
                if (!p.waitFor(60, java.util.concurrent.TimeUnit.SECONDS)) { p.destroyForcibly(); return null }
                if (p.exitValue() != 0 || tmp.length() == 0L) null else ImageIO.read(tmp)
            } finally { tmp.delete() }
        }.getOrNull()

        /** The EXIF orientation (1..8) of a JPEG's APP1 segment; 1 when there is none. */
        fun exifOrientation(f: File): Int = runCatching {
            val b = f.inputStream().use { it.readNBytes(128 * 1024) }
            fun u8(i: Int) = b[i].toInt() and 0xFF
            if (b.size < 4 || u8(0) != 0xFF || u8(1) != 0xD8) return 1
            var p = 2
            while (p + 4 <= b.size && u8(p) == 0xFF) {
                val marker = u8(p + 1)
                val len = (u8(p + 2) shl 8) or u8(p + 3)
                if (marker == 0xDA || marker == 0xD9) break   // image data: no more metadata
                val t = p + 10                                 // after "Exif\0\0"
                if (marker == 0xE1 && len >= 16 && String(b, p + 4, 4, Charsets.US_ASCII) == "Exif") {
                    val le = u8(t) == 'I'.code
                    fun u16(i: Int) = if (le) u8(i) or (u8(i + 1) shl 8) else (u8(i) shl 8) or u8(i + 1)
                    fun u32(i: Int) = if (le) u16(i) or (u16(i + 2) shl 16) else (u16(i) shl 16) or u16(i + 2)
                    val ifd = t + u32(t + 4)
                    for (k in 0 until u16(ifd)) {
                        val e = ifd + 2 + 12 * k
                        if (u16(e) == 0x0112) return u16(e + 8).takeIf { it in 1..8 } ?: 1
                    }
                    return 1
                }
                p += 2 + len
            }
            1
        }.getOrDefault(1)

        /** [img] as EXIF [orientation] says to show it (2..8: mirrored and / or turned). */
        fun orient(img: RgbImage, orientation: Int): RgbImage {
            if (orientation !in 2..8) return img
            val w = img.width
            val h = img.height
            val swap = orientation >= 5
            val ow = if (swap) h else w
            val oh = if (swap) w else h
            val out = IntArray(w * h)
            for (y in 0 until oh) for (x in 0 until ow) {
                // Source pixel for output (x, y), per the EXIF definitions.
                val (sx, sy) = when (orientation) {
                    2 -> (w - 1 - x) to y
                    3 -> (w - 1 - x) to (h - 1 - y)
                    4 -> x to (h - 1 - y)
                    5 -> y to x
                    6 -> y to (h - 1 - x)
                    7 -> (w - 1 - y) to (h - 1 - x)
                    else -> (w - 1 - y) to x   // 8
                }
                out[y * ow + x] = img.argb[sy * w + sx]
            }
            return RgbImage(ow, oh, out)
        }
    }

    override fun listImages(folder: String): List<String> {
        val dir = File(folder)
        require(dir.isDirectory) { "not a folder: $folder" }
        return dir.listFiles().orEmpty()
            .filter { it.isFile && it.extension.lowercase() in IMAGE_EXTENSIONS }
            .sortedBy { it.name.lowercase() }
            .map { it.path }
    }

    override fun fileName(path: String): String = File(path).name

    override fun writeOverlayPng(path: String, argb: IntArray, width: Int, height: Int, labels: List<OverlayLabel>) {
        val img = BufferedImage(width, height, BufferedImage.TYPE_INT_RGB)
        img.setRGB(0, 0, width, height, argb, 0, width)
        val g = img.createGraphics()
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON)
        val size = maxOf(12, maxOf(width, height) / 60)
        g.font = Font(Font.SANS_SERIF, Font.BOLD, size)
        g.stroke = BasicStroke(1f)
        val fm = g.fontMetrics
        for (l in labels) {
            val tw = fm.stringWidth(l.text) + 8
            val th = fm.height
            val x = l.x.toInt().coerceIn(0, maxOf(0, width - tw))
            val y = (l.y.toInt() - th).coerceAtLeast(0)
            g.color = java.awt.Color(l.color, false)
            g.fillRect(x, y, tw, th)
            g.color = java.awt.Color.WHITE
            g.drawString(l.text, x + 4, y + fm.ascent)
        }
        g.dispose()
        File(path).parentFile?.mkdirs()
        if (!ImageIO.write(img, "png", File(path))) throw IllegalStateException("no PNG writer")
    }

    override fun writeText(path: String, text: String) {
        File(path).parentFile?.mkdirs()
        File(path).writeText(text)
    }

    override fun join(dir: String, name: String): String = File(dir, name).path

    override fun ensureDir(dir: String) {
        File(dir).mkdirs()
    }
}

/**
 * The backend the Vision tab uses: SAM 3.1 (picked up as soon as it is installed, no restart);
 * not installed, the tab says so. VAI_APP_VISION=stub (a debug flag) gives the synthetic stub,
 * shown with a STUB badge.
 */
fun visionBackend(
    sam3Dir: String = File(DesktopPaths.models, ModelCatalog.sam3.id).path,
    choice: String? = System.getenv("VAI_APP_VISION"),
): SegmentationBackend =
    if (choice == "stub") StubSegmentationBackend(delayMillis = 350, sleep = { Thread.sleep(it) })
    else InstalledSam3Backend(sam3Dir)
