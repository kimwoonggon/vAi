/*=============================================================================
  Written by   (contributor)
  Desktop      The macOS window around :shared's App(). Files dropped on the
               window go to the tab that takes them (Vision: an image or a
               folder; VLM: images). The app's Compose scope is the window's
               (the Swing EDT); vAi work runs on the engine thread.

    ./gradlew :desktopApp:run [-Pvai.args="--tab LLM --lang EN --dark"]
    3D: --ply FILE opens the 3D viewer on a 3DGS PLY (e.g. a SAM 3D Objects result)
    QA: --listen (the voice tab starts the microphone once the window is up),
        --play-file PATH (the voice tab transcribes the file at real-time pace),
        --qa-shots DIR [--qa-interval MS] (QaRecorder.kt)
    Environment: VAI_APP_HOME (data), VAI_APP_VISION=stub|sam3, VAI_APP_ARGS (more flags)
=============================================================================*/

package ai.vai.app.desktop

import ai.vai.app.i18n.Lang
import ai.vai.app.ui.App
import ai.vai.app.ui.Tab
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Window
import androidx.compose.ui.window.application
import androidx.compose.ui.window.rememberWindowState
import java.awt.datatransfer.DataFlavor
import java.awt.dnd.DnDConstants
import java.awt.dnd.DropTarget
import java.awt.dnd.DropTargetDropEvent
import java.io.File

fun main(cliArgs: Array<String>) {
    // VAI_APP_ARGS: the same flags through the environment (when gradle passes no arguments).
    val args = cliArgs + (System.getenv("VAI_APP_ARGS")?.split(" ")?.filter { it.isNotBlank() } ?: emptyList())
    fun arg(name: String) = args.indexOf(name).takeIf { it >= 0 && it + 1 < args.size }?.let { args[it + 1] }
    val tab = arg("--tab")?.let { name -> Tab.entries.firstOrNull { it.name.equals(name, true) } } ?: Tab.Vision
    val lang = if (arg("--lang").equals("EN", true)) Lang.EN else Lang.KO
    val dark = "--dark" in args

    application {
        val windowState = rememberWindowState(width = 1360.dp, height = 880.dp)
        Window(onCloseRequest = ::exitApplication, title = "vAi", state = windowState) {
            val scope = rememberCoroutineScope()
            val state = remember {
                DesktopEnvironment(scope, monitor = true).appState(tab).also { it.lang = lang }
            }
            val platform = remember { DesktopPlatformUi { window } }
            remember {
                window.contentPane.dropTarget = object : DropTarget() {
                    @Synchronized
                    override fun drop(e: DropTargetDropEvent) {
                        e.acceptDrop(DnDConstants.ACTION_COPY)
                        @Suppress("UNCHECKED_CAST")
                        val files = e.transferable.getTransferData(DataFlavor.javaFileListFlavor) as List<File>
                        state.onDrop(files.map { it.path }) { File(it).isDirectory }
                        e.dropComplete(true)
                    }
                }
            }
            androidx.compose.runtime.LaunchedEffect(Unit) {
                arg("--ply")?.let { ply -> state.object3d?.openViewer(File(ply).absolutePath) }
                arg("--qa-shots")?.let { dir ->
                    startQaRecorder(state, scope, File(dir), arg("--qa-interval")?.toLongOrNull() ?: 500L, dark)
                }
                arg("--play-file")?.let { path ->
                    // The file through the same frames, VAD and segments as the microphone, at real-time pace.
                    kotlinx.coroutines.delay(1500)
                    state.asr?.transcribeFile(path, paced = true)
                }
                if ("--listen" in args) {
                    kotlinx.coroutines.delay(1500)
                    state.asr?.startMic()
                }
            }
            App(state, platform, dark = dark)
            // The webcam (카메라): a window of its own while the Vision tab asks for a shot.
            CameraWindowHost(platform, state.lang)
        }
    }
}
