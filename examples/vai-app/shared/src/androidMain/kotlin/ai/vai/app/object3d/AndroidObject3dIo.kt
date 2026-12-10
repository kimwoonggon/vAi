/*=============================================================================
  Written by   (contributor)
  3D           Object3dIo on Android: the jobs under the app's files, the
               RGBA PNG by Bitmap.compress, a cutout from a PNG's alpha, the
               turning GIF by GifEncoder.
=============================================================================*/

package ai.vai.app.object3d

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import ai.vai.app.vision.AndroidVisionIo
import java.io.File

class AndroidObject3dIo(private val root: File) : Object3dIo {
    override fun workRoot(): String = root.path
    override fun join(dir: String, name: String): String = File(dir, name).path
    override fun ensureDir(dir: String) { File(dir).mkdirs() }

    override fun writeRgbaPng(path: String, argb: IntArray, mask: BooleanArray, width: Int, height: Int) {
        val px = IntArray(argb.size) { i -> (argb[i] and 0xFFFFFF) or (if (mask[i]) 0xFF shl 24 else 0) }
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        bmp.setHasAlpha(true)
        bmp.setPixels(px, 0, width, 0, 0, width, height)
        File(path).parentFile?.mkdirs()
        File(path).outputStream().use { check(bmp.compress(Bitmap.CompressFormat.PNG, 100, it)) { "PNG encode failed" } }
        bmp.recycle()
    }

    // Android has no GIF writer: the plain-Kotlin one.
    override fun writeGif(path: String, frames: List<IntArray>, width: Int, height: Int, delayMs: Int): Boolean {
        File(path).parentFile?.mkdirs()
        File(path).writeBytes(GifEncoder.encode(frames, width, height, delayMs))
        return true
    }

    override fun readText(path: String): String? = File(path).takeIf { it.isFile && it.length() < (1 shl 20) }?.readText()

    override fun loadPhoto(path: String): Photo3d {
        val image = AndroidVisionIo().loadImage(path)   // opaque, EXIF-oriented
        // A cutout: a PNG / WebP whose alpha marks the object (decoded at full size; no EXIF turn).
        val cutout = runCatching {
            val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888; inScaled = false }
            val raw = BitmapFactory.decodeFile(path, opts) ?: return@runCatching null
            try {
                if (!raw.hasAlpha() || raw.width != image.width || raw.height != image.height) return@runCatching null
                val a = IntArray(raw.width * raw.height)
                raw.getPixels(a, 0, raw.width, 0, 0, raw.width, raw.height)
                val bits = BooleanArray(a.size) { (a[it] ushr 24) >= 128 }
                bits.takeIf { b -> b.count { it } in 1 until b.size }   // fully opaque: not a cutout
            } finally { raw.recycle() }
        }.getOrNull()
        return Photo3d(path, image, cutout)
    }

    override fun copyFile(from: String, to: String) {
        File(from).copyTo(File(to), overwrite = true)
    }

    override fun savedPlys(extraDirs: List<String>): List<SavedPly> {
        fun ply(f: File) = f.isFile && f.name.endsWith(".ply", ignoreCase = true)
        val found = mutableListOf<SavedPly>()
        // A job: jobs/<job>/<name>.ply, its photo jobs/<job>/input.png.
        root.listFiles()?.filter { it.isDirectory }?.forEach { job ->
            val photo = File(job, "input.png").takeIf { it.isFile }?.path
            job.listFiles()?.filter(::ply)?.forEach { found += SavedPly(it.path, when_(it.lastModified()), it.lastModified(), it.length(), photo) }
        }
        extraDirs.map(::File).forEach { d ->
            d.listFiles()?.filter(::ply)?.forEach { found += SavedPly(it.path, it.name, it.lastModified(), it.length(), null) }
        }
        return found.sortedByDescending { it.modifiedMs }
    }

    /** A job's name in the list: when it finished, in the phone's own format. */
    private fun when_(ms: Long): String =
        java.text.DateFormat.getDateTimeInstance(java.text.DateFormat.SHORT, java.text.DateFormat.SHORT).format(java.util.Date(ms))
}
