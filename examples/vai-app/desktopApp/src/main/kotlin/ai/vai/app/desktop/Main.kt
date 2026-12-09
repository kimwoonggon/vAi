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
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.draganddrop.DragAndDropEvent
import androidx.compose.ui.draganddrop.DragAndDropTarget
import androidx.compose.ui.draganddrop.DragData
import androidx.compose.foundation.draganddrop.dragAndDropTarget
import androidx.compose.ui.draganddrop.dragData
import androidx.compose.ui.window.LocalWindowExceptionHandlerFactory
import androidx.compose.ui.window.WindowExceptionHandler
import androidx.compose.ui.window.WindowExceptionHandlerFactory
import java.io.File
import javax.swing.JOptionPane
import javax.swing.SwingUtilities

fun main(cliArgs: Array<String>) {
    // VAI_APP_ARGS: the same flags through the environment (when gradle passes no arguments).
    val args = cliArgs + (System.getenv("VAI_APP_ARGS")?.split(" ")?.filter { it.isNotBlank() } ?: emptyList())
    fun arg(name: String) = args.indexOf(name).takeIf { it >= 0 && it + 1 < args.size }?.let { args[it + 1] }
    val tab = arg("--tab")?.let { name -> Tab.entries.firstOrNull { it.name.equals(name, true) } } ?: Tab.Vision
    val lang = if (arg("--lang").equals("EN", true)) Lang.EN else Lang.KO
    val dark = "--dark" in args

    application {
        val windowState = rememberWindowState(width = 1360.dp, height = 880.dp)
        // An error anywhere in the window is reported and logged; the app stays up (Compose's
        // default handler closes the window, which quits the app).
        @OptIn(ExperimentalComposeUiApi::class)
        CompositionLocalProvider(LocalWindowExceptionHandlerFactory provides KeepOpenOnError) {
        Window(onCloseRequest = ::exitApplication, title = "vAi", state = windowState) {
            val scope = rememberCoroutineScope()
            val state = remember {
                DesktopEnvironment(scope, monitor = true).appState(tab).also { it.lang = lang }
            }
            val platform = remember { DesktopPlatformUi { window } }
            // Files dropped anywhere on the window go to the tab that takes them.
            @OptIn(ExperimentalComposeUiApi::class)
            val drop = remember {
                object : DragAndDropTarget {
                    override fun onDrop(event: DragAndDropEvent): Boolean {
                        val files = (event.dragData() as? DragData.FilesList)?.readFiles()
                            ?.mapNotNull { runCatching { File(java.net.URI(it)).path }.getOrNull() }.orEmpty()
                        if (files.isEmpty()) return false
                        runCatching { state.onDrop(files) { File(it).isDirectory } }.onFailure { reportError(window, it) }
                        return true
                    }
                }
            }
            androidx.compose.runtime.LaunchedEffect(Unit) {
                arg("--ply")?.let { ply -> state.tab = Tab.Object3d; state.object3d?.openViewer(File(ply).absolutePath) }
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
            @OptIn(ExperimentalComposeUiApi::class)
            Box(Modifier.fillMaxSize().dragAndDropTarget(shouldStartDragAndDrop = { it.dragData() is DragData.FilesList }, target = drop)) {
                App(state, platform, dark = dark)
            }
            // The webcam (카메라): a window of its own while the Vision tab asks for a shot.
            CameraWindowHost(platform, state.lang)
        }
        }
    }
}

/** Logs to <app home>/logs/errors.log and tells the user; the window stays open. */
@OptIn(ExperimentalComposeUiApi::class)
private object KeepOpenOnError : WindowExceptionHandlerFactory {
    override fun exceptionHandler(window: java.awt.Window) = WindowExceptionHandler { e -> reportError(window, e) }
}

internal fun reportError(window: java.awt.Window?, e: Throwable) {
    val log = File(DesktopPaths.home, "logs/errors.log")
    runCatching {
        log.parentFile.mkdirs()
        log.appendText("${java.time.LocalDateTime.now()} ${e.stackTraceToString()}\n")
    }
    e.printStackTrace()
    SwingUtilities.invokeLater {
        JOptionPane.showMessageDialog(window, "문제가 생겼지만 앱은 계속 쓸 수 있습니다.\n${e.message ?: e.javaClass.simpleName}\n\n기록: ${log.path}",
            "vAi", JOptionPane.WARNING_MESSAGE)
    }
}
