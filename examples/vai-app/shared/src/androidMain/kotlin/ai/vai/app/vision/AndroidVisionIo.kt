/*=============================================================================
  Written by   (contributor)
  Vision       VisionIo on Android: BitmapFactory decode with the EXIF
               orientation applied (a phone stores most photos sideways and
               says so in EXIF), PNG export with the labels drawn by Canvas.
               Large photos are decoded at a reduced size: the largest power-of-
               two inSampleSize that keeps the shorter side at 1008 px or more
               (SAM 3.1's input side), so a 12 MP photo is not a 48 MB ARGB
               array. PNGs and photos up to 2016 px on the shorter side decode at
               full size, so the golden PNGs give the desktop's exact pixels.
=============================================================================*/

package ai.vai.app.vision

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Typeface
import androidx.exifinterface.media.ExifInterface
import java.io.File

class AndroidVisionIo : VisionIo {
    override fun loadImage(path: String): RgbImage {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        require(bounds.outWidth > 0 && bounds.outHeight > 0) { "not an image Android can decode: $path" }
        var sample = 1
        while (minOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= MIN_SIDE) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inScaled = false
        }
        var bmp = BitmapFactory.decodeFile(path, opts) ?: throw IllegalArgumentException("cannot decode $path")
        val matrix = orientation(path)
        if (!matrix.isIdentity) {
            val turned = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
            if (turned !== bmp) bmp.recycle()
            bmp = turned
        }
        val w = bmp.width
        val h = bmp.height
        val argb = IntArray(w * h)
        bmp.getPixels(argb, 0, w, 0, 0, w, h)
        bmp.recycle()
        for (i in argb.indices) argb[i] = argb[i] or (0xFF shl 24)
        return RgbImage(w, h, argb)
    }

    private fun orientation(path: String): Matrix {
        val m = Matrix()
        val o = runCatching {
            ExifInterface(path).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)
        when (o) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
        }
        return m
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
        val bmp = Bitmap.createBitmap(argb, width, height, Bitmap.Config.ARGB_8888).copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(bmp)
        val size = maxOf(12, maxOf(width, height) / 60).toFloat()
        val text = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.WHITE
            textSize = size
            typeface = Typeface.DEFAULT_BOLD
        }
        val fill = Paint()
        for (l in labels) {
            val tw = text.measureText(l.text) + 8
            val th = size * 1.3f
            val x = l.x.coerceIn(0f, maxOf(0f, width - tw))
            val y = (l.y - th).coerceAtLeast(0f)
            fill.color = l.color or (0xFF shl 24)
            canvas.drawRect(x, y, x + tw, y + th, fill)
            canvas.drawText(l.text, x + 4, y + size, text)
        }
        File(path).parentFile?.mkdirs()
        File(path).outputStream().use { if (!bmp.compress(Bitmap.CompressFormat.PNG, 100, it)) error("PNG encode failed") }
        bmp.recycle()
    }

    override fun writeText(path: String, text: String) {
        File(path).parentFile?.mkdirs()
        File(path).writeText(text)
    }

    override fun join(dir: String, name: String): String = File(dir, name).path

    override fun ensureDir(dir: String) {
        File(dir).mkdirs()
    }

    companion object {
        const val MIN_SIDE = 1008
        val IMAGE_EXTENSIONS = setOf("jpg", "jpeg", "png", "bmp", "gif", "webp", "heic")
    }
}
