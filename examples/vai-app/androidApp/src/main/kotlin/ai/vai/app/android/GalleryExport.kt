/*=============================================================================
  Written by   (contributor)
  Module       Gallery export: a copy of a saved file in the phone's shared
               storage, where the Gallery and Files apps (and a computer over
               USB) find it. Images (png, jpg, gif) go to Pictures/vAi;
               anything else (ply, json) to Download/vAi. The app's own copy
               (in its private folders) stays where it was.
=============================================================================*/

package ai.vai.app.android

import android.content.ContentValues
import android.content.Context
import android.provider.MediaStore
import java.io.File

object GalleryExport {
    /** Copies [file] into shared storage; the folder and name a person finds it under, or null. */
    fun publish(context: Context, file: File): String? {
        if (!file.isFile) return null
        val ext = file.extension.lowercase()
        val image = when (ext) { "png" -> "image/png"; "jpg", "jpeg" -> "image/jpeg"; "gif" -> "image/gif"; else -> null }
        val mime = image ?: if (ext == "json") "application/json" else "application/octet-stream"
        val folder = if (image != null) "Pictures/vAi" else "Download/vAi"
        val collection = if (image != null) MediaStore.Images.Media.EXTERNAL_CONTENT_URI else MediaStore.Downloads.EXTERNAL_CONTENT_URI
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, file.name)
            put(MediaStore.MediaColumns.MIME_TYPE, mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, folder)
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        val resolver = context.contentResolver
        val uri = resolver.insert(collection, values) ?: return null
        return try {
            resolver.openOutputStream(uri)?.use { out -> file.inputStream().use { it.copyTo(out) } } ?: error("no stream")
            resolver.update(uri, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
            // The name it got (a second file of the same name becomes "name (1).ext").
            val name = resolver.query(uri, arrayOf(MediaStore.MediaColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                if (c.moveToFirst()) c.getString(0) else null
            } ?: file.name
            "$folder/$name"
        } catch (e: Exception) {
            resolver.delete(uri, null, null)
            null
        }
    }
}
