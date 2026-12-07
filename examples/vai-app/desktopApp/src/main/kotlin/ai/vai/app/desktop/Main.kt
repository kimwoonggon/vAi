/*=============================================================================
  Written by   (contributor)
  Desktop      The macOS window around :shared's App(). Files dropped on the
               window go to the tab that takes them (Vision: an image or a
               folder; VLM: images). The app's Compose scope is the window's
               (the Swing EDT); vAi work runs on the engine thread.

    ./gradlew :desktopApp:run [-Pvai.args="--tab LLM --lang EN --dark"]
    Environment: VAI_APP_HOME (data), VAI_APP_VISION=stub|sam3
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

fun main(args: Array<String>) {
    fun arg(name: String) = args.indexOf(name).takeIf { it >= 0 && it + 1 < args.size }?.let { args[it + 1] }
    val tab = arg("--tab")?.let { name -> Tab.entries.firstOrNull { it.name.equals(name, true) } } ?: Tab.Vision
    val lang = if (arg("--lang").equals("EN", true)) Lang.EN else Lang.KO
    val dark = "--dark" in args

    application {
        val windowState = rememberWindowState(width = 1360.dp, height = 880.dp)
        Window(onCloseRequest = ::exitApplication, title = "vAi", state = windowState) {
            val scope = rememberCoroutineScope()
            val state = remember {
                DesktopEnvironment(scope).appState(tab).also { it.lang = lang }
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
            App(state, platform, dark = dark)
        }
    }
}
