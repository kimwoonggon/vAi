/*=============================================================================
  Written by   (contributor)
  Desktop      QA only (--qa-shots DIR): the live app drawn off screen every
               interval to DIR/NNNN_<ms>.png (the same AppState the window
               shows; no screen-recording permission needed), and the voice
               tab's lines as they change to DIR/timeline.jsonl: each partial
               and final line with the ms since the recording started.
=============================================================================*/

package ai.vai.app.desktop

import ai.vai.app.ui.App
import ai.vai.app.ui.AppState
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.ImageComposeScene
import androidx.compose.ui.unit.Density
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import org.jetbrains.skia.EncodedImageFormat
import java.io.File

fun startQaRecorder(state: AppState, scope: CoroutineScope, dir: File, intervalMs: Long, dark: Boolean) {
    dir.mkdirs()
    val t0 = System.nanoTime()
    fun ms() = (System.nanoTime() - t0) / 1_000_000
    val timeline = File(dir, "timeline.jsonl").also { it.writeText("") }
    fun esc(s: String) = s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")
    fun log(line: String) = timeline.appendText(line + "\n")

    val asr = state.asr
    if (asr != null) {
        scope.launch {
            snapshotFlow { Triple(asr.partial, asr.lines.toList(), asr.recording) }.collect { (p, lines, rec) ->
                val last = lines.lastOrNull()
                log("{\"ms\":${ms()},\"recording\":$rec,\"level\":${"%.3f".format(asr.level)},\"speaking\":${asr.speaking}," +
                    "\"partial\":${p?.let { "{\"seg\":${it.segment},\"streaming\":${it.streaming},\"stableChars\":${it.stableChars},\"meanAgeMs\":${it.meanAgeMs},\"text\":\"${esc(it.text)}\"}" } ?: "null"}," +
                    "\"finals\":${lines.size},\"lastFinal\":${last?.let { "{\"seg\":${it.segment},\"text\":\"${esc(it.text)}\",\"latencyMs\":${it.latencyMs},\"meanAgeMs\":${it.meanAgeMs},\"revisedFrom\":${it.revisedFrom?.let { r -> "\"${esc(r)}\"" }}}" } ?: "null"}}")
            }
        }
        scope.launch {
            // The microphone's level once a second (all zero: macOS gave the process no microphone).
            while (true) { delay(1000); if (asr.recording) log("{\"ms\":${ms()},\"level\":${"%.4f".format(asr.level)},\"vadP\":${"%.3f".format(asr.probability)}}") }
        }
    }
    scope.launch {
        val scene = ImageComposeScene(1360, 880, Density(1f)) { App(state, dark = dark) }
        var n = 0
        try {
            while (true) {
                val img = scene.render(System.nanoTime())
                val data = img.encodeToData(EncodedImageFormat.PNG)
                if (data != null) File(dir, "%04d_%06dms.png".format(n++, ms())).writeBytes(data.bytes)
                delay(intervalMs)
            }
        } finally {
            scene.close()
        }
    }
}
