/*=============================================================================
  Written by   (contributor)
  UI           What the screens need from the platform: pickers, thumbnails,
               where exports go. Desktop: AWT dialogs and ImageIO (blocking);
               Android: the Photo Picker and CameraX, which answer later, so
               the screens call the *Async forms (by default the blocking ones).
               Given to the screens through LocalPlatform, so tests can pass a
               fake.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.vision.RgbImage
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.ImageBitmap

interface PlatformUi {
    /** Image files the user picks (empty when cancelled). */
    fun pickImages(multiple: Boolean): List<String>

    /** A folder the user picks, or null. */
    fun pickFolder(): String?

    /** A decoded, downscaled image for a thumbnail, or null when it cannot be read. */
    fun thumbnail(path: String, maxSide: Int): ImageBitmap?

    /** Where Vision exports go by default. */
    fun exportDir(): String

    /**
     * A copy of a saved file where the person's other apps see it (Android: Pictures/vAi for
     * images, Download/vAi for the rest); what to show them ("Pictures/vAi/x.png"), or null
     * where the saved file already is in a place they picked (desktop).
     */
    fun publish(path: String): String? = null

    /** Shows a file or folder in the system's file manager (no-op where there is none). */
    fun reveal(path: String) {}

    /** [pickImages] for a platform whose picker answers later (Android's Photo Picker). */
    fun pickImagesAsync(multiple: Boolean, onPicked: (List<String>) -> Unit) = onPicked(pickImages(multiple))

    /** A folder of images for a batch; Android: several photos, copied into a fresh folder. */
    fun pickFolderAsync(onPicked: (String?) -> Unit) = onPicked(pickFolder())

    /** True where the batch comes from picked photos, not a folder (the button says so). */
    val batchFromPhotos: Boolean get() = false

    /** A camera the app can take photos with (Android: CameraX). */
    val canCapture: Boolean get() = false

    /** Opens the camera; one or more shots come back with the folder they were saved in. */
    fun capturePhotos(onCaptured: (paths: List<String>, folder: String) -> Unit) {}

    /**
     * Where to save a file named like [suggestedName] (a save dialog), or null when cancelled.
     * Default: the export folder, under that name (no dialog).
     */
    fun pickSavePath(suggestedName: String): String? = exportDir().trimEnd('/') + "/" + suggestedName

    /** A file with one of [extensions] the user picks, or null (none where there is no picker). */
    fun pickFile(title: String, extensions: Set<String>): String? = null
    /** False where [pickFile] has no picker (Android): the screens list what the app saved instead. */
    val hasFilePicker: Boolean get() = true

    /** An audio file the user picks (a local copy on Android), or null. */
    fun pickAudioAsync(onPicked: (String?) -> Unit) = onPicked(null)

    /** Whether [share] hands text to other apps (Android's share sheet). */
    val canShare: Boolean get() = false

    /** Writes the monitor's session CSV into the export folder; its path, or null where there is none. */
    fun saveMonitorCsv(csv: String): String? = null

    fun share(text: String) {}

    /** Whether [shareFile] hands a file to other apps (Android's share sheet). */
    val canShareFiles: Boolean get() = false

    /** Where to write a file named [name] that is about to be shared, or null where nothing is shared. */
    fun sharePath(name: String): String? = null

    /** The share sheet for a file written to [sharePath]. */
    fun shareFile(path: String, mime: String) {}
}

object NoPlatformUi : PlatformUi {
    override fun pickImages(multiple: Boolean) = emptyList<String>()
    override fun pickFolder(): String? = null
    override fun thumbnail(path: String, maxSide: Int): ImageBitmap? = null
    override fun exportDir() = "results"
}

val LocalPlatform = staticCompositionLocalOf<PlatformUi> { NoPlatformUi }

/** ARGB pixels as an ImageBitmap (desktop: Skia; Android: Bitmap). */
expect fun argbToImageBitmap(argb: IntArray, width: Int, height: Int): ImageBitmap

fun RgbImage.toImageBitmap() = argbToImageBitmap(argb, width, height)
