/*=============================================================================
  Written by   (contributor)
  Desktop      The Mac's webcam: the vai-camera helper (native/camera, our own
               Swift on AVFoundation, built by tools/build_native.sh next to
               libvai_app) in a subprocess. It sends framed messages on stdout
               (kind byte, big-endian length, payload): S status, F a JPEG
               preview frame, P a saved photo's path; it takes "shot <path>"
               and "quit" on stdin. Photos are written only where the app says
               (<VAI_APP_HOME>/camera/), never anywhere else.

               CameraPanel: the live preview, the shutter, Cancel; a refused
               permission says where to allow it.
=============================================================================*/

package ai.vai.app.desktop

import ai.vai.app.i18n.tr
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.toComposeImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import java.io.DataInputStream
import java.io.EOFException
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.Date

/** The helper's stdout, one message at a time. */
object CameraMessages {
    class Message(val kind: Char, val payload: ByteArray) {
        val text get() = payload.decodeToString()
    }

    /** The next message, or null at the end of the stream. */
    fun read(input: DataInputStream): Message? {
        val kind = try { input.readUnsignedByte() } catch (_: EOFException) { return null }
        val n = input.readInt()
        require(n in 0..(64 shl 20)) { "camera message of $n bytes" }
        val payload = ByteArray(n)
        input.readFully(payload)
        return Message(kind.toChar(), payload)
    }

    /** For tests and fakes: one message as the helper writes it. */
    fun encode(kind: Char, payload: ByteArray): ByteArray {
        val n = payload.size
        return byteArrayOf(kind.code.toByte(), (n ushr 24).toByte(), (n ushr 16).toByte(), (n ushr 8).toByte(), n.toByte()) + payload
    }
}

class DesktopCamera(
    /** Starts the helper: its stdout and stdin, and how to stop it. */
    private val launch: () -> Endpoint = { Endpoint.process(helperFile() ?: error("vai-camera not built")) },
    private val photoDir: File = File(DesktopPaths.home, "camera"),
    private val decode: (ByteArray) -> ImageBitmap? = { bytes ->
        runCatching { org.jetbrains.skia.Image.makeFromEncoded(bytes).toComposeImageBitmap() }.getOrNull()
    },
) {
    class Endpoint(val output: InputStream, val input: OutputStream, val stop: () -> Unit) {
        companion object {
            fun process(helper: File): Endpoint {
                val p = ProcessBuilder(helper.path).redirectError(ProcessBuilder.Redirect.DISCARD).start()
                return Endpoint(p.inputStream, p.outputStream) {
                    runCatching { p.outputStream.write("quit\n".toByteArray()); p.outputStream.flush() }
                    if (!p.waitFor(2, java.util.concurrent.TimeUnit.SECONDS)) p.destroyForcibly()
                }
            }
        }
    }

    sealed interface Status {
        data object Starting : Status
        data class Live(val size: String) : Status
        data object Denied : Status
        data object Restricted : Status
        data object NoDevice : Status
        data class Failed(val message: String) : Status
    }

    var status by mutableStateOf<Status>(Status.Starting)
        private set
    var frame by mutableStateOf<ImageBitmap?>(null)
        private set
    var frames by mutableStateOf(0)
        private set
    var shooting by mutableStateOf(false)
        private set

    private var endpoint: Endpoint? = null
    private var onShot: ((String?, String?) -> Unit)? = null
    private var reader: Thread? = null

    /** Starts the helper and reads it on a thread of its own; [post] runs a block on the UI thread. */
    fun start(post: (() -> Unit) -> Unit) {
        if (endpoint != null) return
        status = Status.Starting
        val ep = try { launch() } catch (e: Throwable) { status = Status.Failed(e.message ?: e.toString()); return }
        endpoint = ep
        reader = Thread({
            val input = DataInputStream(ep.output.buffered())
            try {
                while (true) {
                    val m = CameraMessages.read(input) ?: break
                    when (m.kind) {
                        'S' -> { val t = m.text; post { status = parseStatus(t) } }
                        'F' -> { val img = decode(m.payload); if (img != null) post { frame = img; frames++ } }
                        'P' -> { val t = m.text; post { shot(t) } }
                    }
                }
            } catch (_: Throwable) {}
            post { if (status is Status.Starting || status is Status.Live) status = Status.Failed("camera stopped") }
        }, "vai-camera-reader").apply { isDaemon = true; start() }
    }

    private fun shot(text: String) {
        shooting = false
        val cb = onShot; onShot = null
        if (text.startsWith("error ")) cb?.invoke(null, text.removePrefix("error ")) else cb?.invoke(text, null)
    }

    /** Saves the newest frame; [onDone] gets the path or an error (on the UI thread). */
    fun shoot(onDone: (path: String?, error: String?) -> Unit) {
        val ep = endpoint ?: return onDone(null, "camera not running")
        if (shooting) return
        photoDir.mkdirs()
        val path = File(photoDir, "photo-" + SimpleDateFormat("yyyyMMdd-HHmmss-SSS").format(Date()) + ".jpg").path
        shooting = true
        onShot = onDone
        try {
            ep.input.write("shot $path\n".toByteArray()); ep.input.flush()
        } catch (e: Throwable) {
            shooting = false; onShot = null; onDone(null, e.message ?: e.toString())
        }
    }

    fun stop() {
        val ep = endpoint ?: return
        endpoint = null
        runCatching { ep.stop() }
    }

    companion object {
        fun parseStatus(t: String): Status = when {
            t.startsWith("ready") -> Status.Live(t.removePrefix("ready").trim())
            t == "denied" -> Status.Denied
            t == "restricted" -> Status.Restricted
            t == "nodevice" -> Status.NoDevice
            else -> Status.Failed(t.removePrefix("error").trim())
        }

        /** vai-camera next to libvai_app (build/native), or VAI_CAMERA_HELPER. */
        fun helperFile(): File? {
            System.getenv("VAI_CAMERA_HELPER")?.let { return File(it).takeIf { f -> f.canExecute() } }
            val dirs = (System.getProperty("java.library.path") ?: "").split(File.pathSeparator) +
                listOfNotNull(System.getProperty("vai.nativeDir"))
            return dirs.filter { it.isNotBlank() }.map { File(it, "vai-camera") }.firstOrNull { it.canExecute() }
        }
    }
}

/** The camera window's content: the preview, the shutter and Cancel. */
@Composable
fun CameraPanel(camera: DesktopCamera, onPhoto: (String) -> Unit, onCancel: () -> Unit) {
    var error by androidx.compose.runtime.remember { mutableStateOf<String?>(null) }
    Surface(Modifier.fillMaxSize().testTag("camera_panel"), color = Color(0xFF111316)) {
        Column(Modifier.fillMaxSize().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp),
            horizontalAlignment = Alignment.CenterHorizontally) {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                val f = camera.frame
                when (val s = camera.status) {
                    is DesktopCamera.Status.Live, DesktopCamera.Status.Starting ->
                        if (f != null) Image(f, tr("camera.preview"), Modifier.fillMaxSize().testTag("camera_preview"), contentScale = ContentScale.Fit)
                        else CircularProgressIndicator(color = Color.White)
                    DesktopCamera.Status.Denied, DesktopCamera.Status.Restricted ->
                        Message(tr("camera.denied"), "camera_denied")
                    DesktopCamera.Status.NoDevice -> Message(tr("camera.nodevice"), "camera_nodevice")
                    is DesktopCamera.Status.Failed -> Message(tr("camera.failed", s.message), "camera_failed")
                }
            }
            error?.let { Text(tr("camera.failed", it), color = Color(0xFFFFB4AB)) }
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(32.dp)) {
                OutlinedButton(onClick = onCancel, modifier = Modifier.testTag("camera_cancel")) { Text(tr("camera.cancel"), color = Color.White) }
                val live = camera.status is DesktopCamera.Status.Live && camera.frame != null && !camera.shooting
                val shutter = tr("camera.shutter")
                Box(Modifier.size(72.dp).border(4.dp, Color.White, CircleShape).padding(6.dp)
                    .background(if (live) Color.White else Color.Gray, CircleShape)
                    .clickable(enabled = live, onClickLabel = shutter) {
                        error = null
                        camera.shoot { path, err -> if (path != null) onPhoto(path) else error = err }
                    }
                    .semantics { contentDescription = shutter }.testTag("camera_shutter"))
            }
        }
    }
}

@Composable
private fun Message(text: String, tag: String) {
    Text(text, color = Color.White, textAlign = TextAlign.Center, style = MaterialTheme.typography.bodyLarge,
        modifier = Modifier.padding(24.dp).testTag(tag))
}
