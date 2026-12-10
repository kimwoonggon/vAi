/*=============================================================================
  Written by   (contributor)
  3D           Object3dIo on the desktop: the jobs under <VAI_APP_HOME>/sam3d/
               (the app's data folder, never the repo), PNG and GIF by ImageIO.
=============================================================================*/

package ai.vai.app.object3d

import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.IIOImage
import javax.imageio.ImageIO
import javax.imageio.ImageTypeSpecifier
import javax.imageio.metadata.IIOMetadataNode
import javax.imageio.stream.FileImageOutputStream

class DesktopObject3dIo(private val root: File) : Object3dIo {
    override fun workRoot(): String = root.path
    override fun join(dir: String, name: String): String = File(dir, name).path
    override fun ensureDir(dir: String) { File(dir).mkdirs() }

    override fun writeRgbaPng(path: String, argb: IntArray, mask: BooleanArray, width: Int, height: Int) {
        val img = BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB)
        val px = IntArray(argb.size) { i -> (argb[i] and 0xFFFFFF) or (if (mask[i]) 0xFF shl 24 else 0) }
        img.setRGB(0, 0, width, height, px, 0, width)
        check(ImageIO.write(img, "png", File(path))) { "no PNG writer" }
    }

    override fun loadPhoto(path: String): Photo3d {
        val image = ai.vai.app.vision.DesktopVisionIo().loadImage(path)   // opaque, EXIF-oriented, HEIC via sips
        // A cutout: a PNG (or TIFF / WebP via ImageIO) whose alpha marks the object. EXIF orientation does not apply to these.
        val raw = runCatching { ImageIO.read(File(path)) }.getOrNull() ?: ai.vai.app.vision.DesktopVisionIo.viaSips(File(path))
        val cutout = raw?.takeIf { it.colorModel.hasAlpha() && it.width == image.width && it.height == image.height }?.let { r ->
            val a = r.getRGB(0, 0, r.width, r.height, null, 0, r.width)
            val bits = BooleanArray(a.size) { (a[it] ushr 24) >= 128 }
            val on = bits.count { it }
            bits.takeIf { on in 1 until bits.size }   // fully opaque: not a cutout
        }
        return Photo3d(path, image, cutout)
    }

    override fun readText(path: String): String? = File(path).takeIf { it.isFile && it.length() < (1 shl 20) }?.readText()

    override fun copyFile(from: String, to: String) {
        File(from).copyTo(File(to), overwrite = true)
    }

    override fun writeGif(path: String, frames: List<IntArray>, width: Int, height: Int, delayMs: Int): Boolean {
        val writer = ImageIO.getImageWritersByFormatName("gif").asSequence().firstOrNull() ?: return false
        FileImageOutputStream(File(path)).use { stream ->
            writer.output = stream
            writer.prepareWriteSequence(null)
            for ((i, f) in frames.withIndex()) {
                val img = BufferedImage(width, height, BufferedImage.TYPE_INT_RGB).apply { setRGB(0, 0, width, height, f, 0, width) }
                val meta = writer.getDefaultImageMetadata(ImageTypeSpecifier.createFromRenderedImage(img), null)
                val fmt = meta.nativeMetadataFormatName
                val tree = meta.getAsTree(fmt) as IIOMetadataNode
                fun child(name: String) = (0 until tree.length).map { tree.item(it) }.firstOrNull { it.nodeName == name } as IIOMetadataNode?
                    ?: IIOMetadataNode(name).also { tree.appendChild(it) }
                child("GraphicControlExtension").apply {
                    setAttribute("disposalMethod", "none"); setAttribute("userInputFlag", "FALSE")
                    setAttribute("transparentColorFlag", "FALSE"); setAttribute("delayTime", (delayMs / 10).toString())
                    setAttribute("transparentColorIndex", "0")
                }
                if (i == 0) child("ApplicationExtensions").appendChild(IIOMetadataNode("ApplicationExtension").apply {
                    setAttribute("applicationID", "NETSCAPE"); setAttribute("authenticationCode", "2.0")
                    userObject = byteArrayOf(1, 0, 0)   // loop forever
                })
                meta.setFromTree(fmt, tree)
                writer.writeToSequence(IIOImage(img, null, meta), null)
            }
            writer.endWriteSequence()
        }
        writer.dispose()
        return true
    }
}
