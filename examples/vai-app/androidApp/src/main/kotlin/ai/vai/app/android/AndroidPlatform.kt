/*=============================================================================
  Written by   (contributor)
  Android      PlatformUi on Android:
                 photos     the Photo Picker (one, or up to 24 for a batch or a
                            VLM turn; no storage permission). Each picked photo
                            is copied into the app's cache (the engines read
                            files), a batch into a fresh folder of its own
                 camera     capturePhotos() asks MainActivity to show the
                            CameraX panel; its shots come back with their folder
                 thumbnails BitmapFactory with inSampleSize
                 exports    external files/exports (Android/data/ai.vai.app)
               Copies run on the IO dispatcher; the callbacks on the main thread.
=============================================================================*/

package ai.vai.app.android

import ai.vai.app.ui.PlatformUi
import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.OpenableColumns
import androidx.activity.ComponentActivity
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

class AndroidPlatform(private val activity: ComponentActivity, private val env: AndroidEnvironment) : PlatformUi {
    private var pending: ((List<Uri>) -> Unit)? = null
    private val pickOne = activity.registerForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        pending?.invoke(listOfNotNull(uri)); pending = null
    }
    private val pickMany = activity.registerForActivityResult(ActivityResultContracts.PickMultipleVisualMedia(24)) { uris ->
        pending?.invoke(uris); pending = null
    }

    /** Non-null while the camera panel is open: where its shots go. */
    var cameraRequest by mutableStateOf<((List<String>, String) -> Unit)?>(null)

    /** Debug builds only (am start ... --ez stillCapture true): photos through ImageCapture, for comparison. */
    var debugStillCapture = false
    /** Debug builds only (--el captureTimeoutMs N): a shorter watchdog, to exercise the timeout path. */
    var debugCaptureTimeoutMs = 0L

    private val images = PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)

    private var pendingAudio: ((String?) -> Unit)? = null
    private val pickAudio = activity.registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        val done = pendingAudio ?: return@registerForActivityResult
        pendingAudio = null
        if (uri == null) { done(null); return@registerForActivityResult }
        activity.lifecycleScope.launch {
            done(withContext(Dispatchers.IO) { copy(uri, freshDir("audio"), 0) })
        }
    }

    /** An audio file through the system's document picker, copied into the app's cache. */
    override fun pickAudioAsync(onPicked: (String?) -> Unit) {
        pendingAudio = onPicked
        pickAudio.launch(arrayOf("audio/*"))
    }

    override val canShare: Boolean get() = true

    override fun saveMonitorCsv(csv: String): String? = ai.vai.app.monitor.writeMonitorCsv(java.io.File(exportDir()), csv)

    override fun share(text: String) {
        val send = android.content.Intent(android.content.Intent.ACTION_SEND).setType("text/plain")
            .putExtra(android.content.Intent.EXTRA_TEXT, text)
        activity.startActivity(android.content.Intent.createChooser(send, null))
    }

    override val canShareFiles: Boolean get() = true

    override fun sharePath(name: String): String =
        File(activity.cacheDir, "share").apply { mkdirs() }.resolve(name).path

    override fun shareFile(path: String, mime: String) {
        val uri = androidx.core.content.FileProvider.getUriForFile(activity, "${activity.packageName}.files", File(path))
        val send = android.content.Intent(android.content.Intent.ACTION_SEND).setType(mime)
            .putExtra(android.content.Intent.EXTRA_STREAM, uri)
            .addFlags(android.content.Intent.FLAG_GRANT_READ_URI_PERMISSION)
        activity.runOnUiThread { activity.startActivity(android.content.Intent.createChooser(send, null)) }
    }

    private fun freshDir(kind: String): File =
        File(activity.cacheDir, "$kind/${System.currentTimeMillis()}").apply { mkdirs() }

    private fun pick(multiple: Boolean, into: File, onDone: (List<String>) -> Unit) {
        pending = { uris ->
            activity.lifecycleScope.launch {
                val paths = withContext(Dispatchers.IO) { uris.mapIndexedNotNull { i, u -> copy(u, into, i) } }
                onDone(paths)
            }
        }
        if (multiple) pickMany.launch(images) else pickOne.launch(images)
    }

    private fun copy(uri: Uri, dir: File, index: Int): String? = runCatching {
        val resolver = activity.contentResolver
        var name = resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        } ?: "photo-$index.jpg"
        // A photo still being written (or in the trash) is named ".pending-<time>-x.jpg": never show that.
        name = name.replace(Regex("^\\.(pending|trashed)-\\d+-"), "").trimStart('.').ifEmpty { "photo-$index.jpg" }
        if (!name.contains('.')) name += when (val type = resolver.getType(uri)) {
            "image/png" -> ".png"; "image/webp" -> ".webp"
            else -> if (type?.startsWith("audio/") == true)
                "." + (android.webkit.MimeTypeMap.getSingleton().getExtensionFromMimeType(type) ?: "audio") else ".jpg"
        }
        var out = File(dir, name)
        if (out.exists()) out = File(dir, "${index}_$name")
        resolver.openInputStream(uri)!!.use { input -> out.outputStream().use { input.copyTo(it) } }
        out.path
    }.getOrNull()

    override fun pickImages(multiple: Boolean): List<String> = emptyList()   // Android answers later
    override fun pickFolder(): String? = null

    override fun pickImagesAsync(multiple: Boolean, onPicked: (List<String>) -> Unit) =
        pick(multiple, freshDir("picked"), onPicked)

    override fun pickFolderAsync(onPicked: (String?) -> Unit) {
        val dir = freshDir("batch")
        pick(true, dir) { paths -> onPicked(if (paths.isEmpty()) null else dir.path) }
    }

    override val batchFromPhotos get() = true
    override val canCapture get() = true

    override fun capturePhotos(onCaptured: (paths: List<String>, folder: String) -> Unit) {
        cameraRequest = onCaptured
    }

    fun newCameraFolder(): File = freshDir("camera")

    override fun thumbnail(path: String, maxSide: Int): ImageBitmap? = runCatching {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= maxSide) sample *= 2
        BitmapFactory.decodeFile(path, BitmapFactory.Options().apply { inSampleSize = sample })!!.asImageBitmap()
    }.getOrNull()

    override fun exportDir(): String = env.exportDir.path
    override fun publish(path: String): String? = GalleryExport.publish(activity, java.io.File(path))
    override val hasFilePicker: Boolean get() = false
}
