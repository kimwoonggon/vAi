/*=============================================================================
  Written by   (contributor)
  UI           The camera panel's state (Vision and VLM tabs) and its
               controls, apart from the camera itself so both are tested on
               the desktop:

                 Live ──shutter──▶ Capturing ──saved──▶ Review(shot)
                  ▲                    │ failed               │
                  └────────────────────┘                      │
                  ◀── retake (shot deleted) ──────────────────┤
                  ◀── keep (shot added to the kept ones) ─────┤
                 exit (from anywhere): the panel closes; a shot under
                 review was never kept, so it is deleted; kept ones are
                 handed over, as "Use n photos" does.

               Each capture carries a number. A capture the camera never
               answers ends after CAPTURE_TIMEOUT_MS (watchdog): back to live
               with a message, and [bindGeneration] moves on so the panel binds
               the camera again. An answer for an older capture (late, or
               after exit) is a file nobody kept: it is deleted.

               The lens (back / front) is remembered while the panel is open.
               Front shots are saved as the sensor sees the scene, NOT
               mirrored like the live preview: text reads the right way and the
               models' processors (HF's included) never flip an image, so a
               mirrored file would be a different picture from the real one.
               The review shows the saved file, so it is what the model gets.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.i18n.tr
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Cameraswitch
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Icon
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp

sealed interface CameraStage {
    data object Live : CameraStage
    data object Capturing : CameraStage
    data class Review(val shot: String) : CameraStage
}

class CameraSession(
    /** Deletes a shot that was not kept (Android: the file). */
    private val discard: (String) -> Unit,
) {
    var stage by mutableStateOf<CameraStage>(CameraStage.Live)
        private set
    var front by mutableStateOf(false)
        private set
    val kept = mutableStateListOf<String>()
    var error by mutableStateOf<String?>(null)
        private set

    /** Back <-> front; only while live (not mid-capture or under review). */
    fun flip(): Boolean {
        if (stage != CameraStage.Live) return false
        front = !front
        return true
    }

    /** True when the last capture got no answer in time (the bar says so). */
    var timedOut by mutableStateOf(false)
        private set
    /** Moves on when the camera should be bound again. */
    var bindGeneration by mutableStateOf(0)
        private set
    private var captureId = 0

    /** The shutter: the capture's number when one may start now, else -1. */
    fun shutter(): Int {
        if (stage != CameraStage.Live) return -1
        error = null
        timedOut = false
        stage = CameraStage.Capturing
        return ++captureId
    }

    fun captured(path: String, id: Int = captureId) {
        if (stage == CameraStage.Capturing && id == captureId) stage = CameraStage.Review(path) else discard(path)
    }

    fun captureFailed(message: String, id: Int = captureId) {
        if (id != captureId) return
        if (stage == CameraStage.Capturing) stage = CameraStage.Live
        error = message
        bindGeneration++
    }

    /** Capture [id] got no answer: back to live, rebind. A no-op once it was answered. */
    fun captureTimedOut(id: Int) {
        if (stage != CameraStage.Capturing || id != captureId) return
        captureId++   // its answer, should it still come, is now stale
        stage = CameraStage.Live
        timedOut = true
        bindGeneration++
    }

    /** Waits [timeoutMs], then times capture [id] out if it is still pending (run it per capture). */
    suspend fun watchdog(id: Int, timeoutMs: Long = CAPTURE_TIMEOUT_MS) {
        kotlinx.coroutines.delay(timeoutMs)
        captureTimedOut(id)
    }

    /** 다시 찍기: the shot goes, back to live. */
    fun retake() {
        val r = stage as? CameraStage.Review ?: return
        discard(r.shot)
        stage = CameraStage.Live
    }

    /** 사용: the shot joins the kept ones, back to live for more. */
    fun keep() {
        val r = stage as? CameraStage.Review ?: return
        kept += r.shot
        stage = CameraStage.Live
    }

    /** 나가기: a shot under review is deleted; what was kept is handed over (maybe nothing). */
    fun exit(): List<String> {
        (stage as? CameraStage.Review)?.let { discard(it.shot) }
        if (stage == CameraStage.Capturing) captureId++   // its late answer gets deleted
        stage = CameraStage.Live
        return kept.toList()
    }

    /** "Use n photos": only while live, with at least one kept. */
    val canFinish: Boolean get() = stage == CameraStage.Live && kept.isNotEmpty()

    companion object {
        const val CAPTURE_TIMEOUT_MS = 5_000L
    }
}

private val big = Modifier.heightIn(min = 56.dp)

/** Under the live preview: flip, shutter, "Use n photos". Large targets for a phone in portrait. */
@Composable
fun CameraLiveBar(s: CameraSession, canFlip: Boolean, onShutter: () -> Unit, onFinish: () -> Unit) {
    Column(Modifier.fillMaxWidth().padding(12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        if (s.timedOut) Text(tr("camera.timeout"), color = Color(0xFFFF8A80), modifier = Modifier.testTag("camera_timeout"))
        s.error?.let { Text(it, color = Color(0xFFFF8A80)) }
        if (s.kept.isNotEmpty()) Text(tr("camera.kept", s.kept.size), color = Color.White, modifier = Modifier.testTag("camera_kept"))
        Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.fillMaxWidth().padding(top = 8.dp)) {
            OutlinedButton({ s.flip() }, big.weight(1f).testTag("camera_flip"), enabled = canFlip && s.stage == CameraStage.Live) {
                Icon(Icons.Outlined.Cameraswitch, null, Modifier.size(20.dp), tint = Color.White)
                Spacer(Modifier.width(6.dp))
                Text(tr(if (s.front) "camera.useBack" else "camera.useFront"), color = Color.White, maxLines = 1)
            }
            Button(onShutter, big.weight(1.2f).testTag("camera_capture"), enabled = s.stage == CameraStage.Live) {
                Text(tr("camera.shoot"))
            }
            Button(onFinish, big.weight(1f).testTag("camera_done"), enabled = s.canFinish) {
                Text(tr("camera.done", s.kept.size), textAlign = TextAlign.Center, maxLines = 1)
            }
        }
    }
}

/** Under the captured photo: retake, keep, exit. */
@Composable
fun CameraReviewBar(s: CameraSession, onSave: ((String) -> String?)? = null, onExit: () -> Unit) {
    val r = s.stage as? CameraStage.Review
    if (onSave != null && r != null) {
        // A copy for the gallery (to run the same photo elsewhere); the shot itself stays the app's.
        var savedAs by androidx.compose.runtime.remember(r.shot) { androidx.compose.runtime.mutableStateOf<String?>(null) }
        androidx.compose.material3.TextButton({ savedAs = onSave(r.shot) ?: "" }, enabled = savedAs == null,
            modifier = Modifier.padding(horizontal = 12.dp).testTag("camera_save")) {
            Text(when (val p = savedAs) { null -> tr("camera.save"); "" -> tr("camera.saveFailed"); else -> tr("camera.saved", p) },
                color = Color.White)
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.fillMaxWidth().padding(12.dp)) {
        OutlinedButton({ s.retake() }, big.weight(1f).testTag("camera_retake")) { Text(tr("camera.retake"), color = Color.White) }
        Button({ s.keep() }, big.weight(1.2f).testTag("camera_keep")) { Text(tr("camera.keep")) }
        OutlinedButton(onExit, big.weight(1f).testTag("camera_exit"),
            colors = ButtonDefaults.outlinedButtonColors(contentColor = Color(0xFFFF8A80))) { Text(tr("camera.exit")) }
    }
}
