/*=============================================================================
  Written by   (contributor)
  UI           The 3D feature in the Vision tab (where AppState.object3d is
               set: the desktop for now):
                 Object3dCard    "3D로 만들기" for the masks shown on the
                                 photo; the job's stage, step, elapsed time
                                 and Cancel; the backend's label (the interim
                                 one says it is slow and that the vAi port is
                                 coming); "3D 보기" when done
                 Object3dViewer  vAi's splat renderer, drawn on demand: drag
                                 orbits, the wheel zooms, a double-click goes
                                 back to the first view; the background
                                 (white / black / checker), PLY and GIF saves
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.i18n.tr
import ai.vai.app.object3d.Obj3dStage
import ai.vai.app.object3d.Object3dViewModel
import ai.vai.app.object3d.SplatBackground
import ai.vai.app.vision.VisionViewModel
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material3.Button
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.snapshotFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import ai.vai.app.vision.InputMode
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

/** "3D로 만들기" and its job, in the Vision panel. */
@Composable
fun Object3dCard(o: Object3dViewModel, vm: VisionViewModel) {
    Surface(Modifier.fillMaxWidth().testTag("obj3d_card"), shape = RoundedCornerShape(12.dp), color = MaterialTheme.colorScheme.surfaceContainer) {
        Column(Modifier.padding(horizontal = 16.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Outlined.ViewInAr, null, Modifier.size(20.dp), tint = MaterialTheme.colorScheme.primary)
                Spacer(Modifier.width(8.dp))
                Text(tr("obj3d.title"), style = MaterialTheme.typography.titleMedium)
            }
            // What runs, plainly: the interim backend is slow and not vAi yet.
            Text(tr(o.backend.labelKey), style = MaterialTheme.typography.labelMedium, color = Color(0xFFA63C00),
                modifier = Modifier.background(Color(0x1AA63C00), RoundedCornerShape(6.dp)).padding(horizontal = 8.dp, vertical = 2.dp)
                    .testTag("obj3d_backend_label"))
            val unavailable = o.backend.unavailableReason
            val hasMask = vm.shown.isNotEmpty()
            val scope = rememberCoroutineScope()
            val platform = LocalPlatform.current
            var auto by remember { mutableStateOf(false) }
            var autoNote by remember { mutableStateOf<String?>(null) }
            // One press from a photo: no photo -> pick one; no object -> the one at the photo's centre.
            fun autoMake() = scope.launch {
                auto = true; autoNote = null
                try { autoNote = photoTo3d(o, vm, newPhoto = vm.image == null) { pickPhoto(platform) } } finally { auto = false }
            }
            when {
                o.running -> Running(o)
                else -> {
                    if (unavailable != null) Text(tr("obj3d.unavailable", unavailable), style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.error, modifier = Modifier.testTag("obj3d_unavailable"))
                    else Text(tr(if (hasMask) "obj3d.uses" else "obj3d.needMask"), style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Button(onClick = {
                            val img = vm.image; val m = vm.objectMask()
                            if (img != null && m != null) o.start(img, m.bits) else autoMake()
                        }, enabled = unavailable == null && !vm.busy && !vm.clicking && !auto, modifier = Modifier.testTag("obj3d_make")) {
                            Text(tr(when { auto -> "obj3d.autoWorking"; vm.image == null -> "obj3d.makeFromPhoto"; else -> "obj3d.make" }))
                        }
                        if (o.result != null) OutlinedButton(onClick = { o.result?.let { o.openViewer(it.plyPath) } },
                            modifier = Modifier.testTag("obj3d_view")) { Text(tr("obj3d.view")) }
                        // A PLY from before (a saved result, the reference harness's): straight into the viewer.
                        val pickTitle = tr("obj3d.openPly")
                        TextButton(onClick = { platform.pickFile(pickTitle, setOf("ply"))?.let { o.openViewer(it) } },
                            modifier = Modifier.testTag("obj3d_open_ply")) { Text(pickTitle) }
                    }
                    autoNote?.let { Text(tr(it), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error) }
                    when (o.phase) {
                        Object3dViewModel.Phase.Done -> o.result?.let { r ->
                            Text(tr("obj3d.done", clock(o.elapsedSeconds ?: r.seconds), r.gaussians), style = MaterialTheme.typography.bodySmall,
                                modifier = Modifier.testTag("obj3d_done"))
                        }
                        Object3dViewModel.Phase.Failed -> Text(tr("obj3d.failed", o.error ?: ""), style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.error, modifier = Modifier.testTag("obj3d_error"))
                        Object3dViewModel.Phase.Cancelled -> Text(tr("obj3d.cancelled"), style = MaterialTheme.typography.bodySmall)
                        else -> {}
                    }
                }
            }
        }
    }
}

@Composable
private fun Running(o: Object3dViewModel) {
    val p = o.progress
    val secs = ticking(o.started)
    val stage = p?.stage ?: Obj3dStage.Load
    val text = when (stage) {
        Obj3dStage.Shape, Obj3dStage.Texture -> tr("obj3d.stage.$stage", p!!.step, p.total)
        else -> tr("obj3d.stage.$stage")
    }
    // The whole job as one bar: load, condition, 25 shape steps, 25 texture steps, Gaussians.
    val fraction = when (stage) {
        Obj3dStage.Load -> 0.02f
        Obj3dStage.Condition -> 0.06f
        Obj3dStage.Shape -> 0.08f + 0.30f * p!!.step / p.total.coerceAtLeast(1)
        Obj3dStage.Texture -> 0.38f + 0.57f * p!!.step / p.total.coerceAtLeast(1)
        Obj3dStage.Gaussians -> 0.96f
        Obj3dStage.Done -> 1f
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(text, style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium, modifier = Modifier.weight(1f).testTag("obj3d_stage"))
        Text(tr("obj3d.elapsed", clock(secs)), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.testTag("obj3d_elapsed"))
    }
    LinearProgressIndicator(progress = { fraction }, modifier = Modifier.fillMaxWidth().testTag("obj3d_progress"))
    o.lastLog?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1) }
    OutlinedButton(onClick = { o.cancel() }, modifier = Modifier.testTag("obj3d_cancel")) { Text(tr("obj3d.cancel")) }
}

@Composable
private fun ticking(start: kotlin.time.TimeSource.Monotonic.ValueTimeMark?): Double {
    var secs by remember(start) { mutableStateOf(0.0) }
    LaunchedEffect(start) {
        while (start != null) {
            secs = start.elapsedNow().inWholeMilliseconds / 1000.0
            kotlinx.coroutines.delay(500)
        }
    }
    return secs
}

/** 75 s -> "1:15"; an hour or more "1:02:03". */
fun clock(seconds: Double): String {
    val s = seconds.roundToInt().coerceAtLeast(0)
    val h = s / 3600; val m = (s / 60) % 60; val r = s % 60
    return if (h > 0) "$h:${m.toString().padStart(2, '0')}:${r.toString().padStart(2, '0')}" else "$m:${r.toString().padStart(2, '0')}"
}

/** One photo from the platform's picker; null: none picked. */
suspend fun pickPhoto(platform: PlatformUi): String? {
    val picked = kotlinx.coroutines.CompletableDeferred<String?>()
    platform.pickImagesAsync(false) { picked.complete(it.firstOrNull()) }
    return picked.await()
}

/**
 * Photo -> SAM 3D Objects in one go: [newPhoto] opens one from [pick]; with no object picked,
 * the one at the photo's centre (SAM 3.1, the largest of its candidates: the whole object).
 * Returns a string key to show when it could not start, else null.
 */
suspend fun photoTo3d(o: Object3dViewModel, vm: VisionViewModel, newPhoto: Boolean, pick: suspend () -> String?): String? {
    if (newPhoto) {
        val path = pick() ?: return null
        vm.openImage(path).join()
    }
    if (!vm.modelLoaded) vm.loadModel()?.join()
    val img = vm.image ?: return null
    if (vm.objectMask() == null) {
        if (!vm.modelLoaded) return "obj3d.autoNoModel"
        vm.changeInputMode(InputMode.Click)
        vm.addPoint(img.width / 2f, img.height / 2f, positive = true)
        snapshotFlow { vm.clicking }.first { !it }
        // A centre point is ambiguous (part / object / whole): 3D wants the whole object, the largest mask.
        vm.clickResult?.let { r -> r.logits.indices.maxByOrNull { k -> r.logits[k].count { it > 0f } }?.let(vm::pickCandidate) }
    }
    val m = vm.objectMask() ?: return "obj3d.autoNoObject"
    o.start(img, m.bits)
    return null
}

/**
 * The 3D tab: SAM 3D Objects on its own. Open a photo and it starts; the object is the one in
 * the middle (found by SAM 3.1), shown on the photo; the viewer opens when it is done.
 */
@Composable
fun Object3dTab(o: Object3dViewModel, vm: VisionViewModel) {
    val platform = LocalPlatform.current
    val scope = rememberCoroutineScope()
    var auto by remember { mutableStateOf(false) }
    var note by remember { mutableStateOf<String?>(null) }
    fun go(newPhoto: Boolean) = scope.launch {
        auto = true; note = null
        try { note = photoTo3d(o, vm, newPhoto) { pickPhoto(platform) } } finally { auto = false }
    }
    // A photo dropped on the window (AppState.onDrop) arrives with no object: start it.
    LaunchedEffect(vm.imagePath) {
        if (vm.image != null && vm.objectMask() == null && !o.running && !auto && o.pendingDrop) { o.pendingDrop = false; go(newPhoto = false) }
    }
    Box(Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize().padding(24.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Outlined.ViewInAr, null, Modifier.size(28.dp), tint = MaterialTheme.colorScheme.primary)
                Spacer(Modifier.width(10.dp))
                Text("SAM 3D Objects", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.testTag("obj3d_tab_title"))
            }
            Text(tr("obj3d.tab.intro"), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(tr(o.backend.labelKey), style = MaterialTheme.typography.labelMedium, color = Color(0xFFA63C00),
                modifier = Modifier.background(Color(0x1AA63C00), RoundedCornerShape(6.dp)).padding(horizontal = 8.dp, vertical = 2.dp))
            val unavailable = o.backend.unavailableReason
            if (unavailable != null) Text(tr("obj3d.unavailable", unavailable), style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                Button(onClick = { go(newPhoto = true) }, enabled = unavailable == null && !o.running && !auto && !vm.busy && !vm.clicking,
                    modifier = Modifier.testTag("obj3d_tab_open")) { Text(tr("obj3d.tab.open")) }
                if (o.result != null && !o.running) OutlinedButton(onClick = { o.result?.let { o.openViewer(it.plyPath) } },
                    modifier = Modifier.testTag("obj3d_tab_view")) { Text(tr("obj3d.view")) }
                val pickTitle = tr("obj3d.openPly")
                TextButton(onClick = { platform.pickFile(pickTitle, setOf("ply"))?.let { o.openViewer(it) } }) { Text(pickTitle) }
            }
            when {
                auto -> Text(tr(if (vm.busy) "obj3d.tab.loading" else "obj3d.autoWorking"), style = MaterialTheme.typography.bodyMedium)
                o.running -> Running(o)
                o.phase == Object3dViewModel.Phase.Done -> o.result?.let { r ->
                    Text(tr("obj3d.done", clock(o.elapsedSeconds ?: r.seconds), r.gaussians), style = MaterialTheme.typography.bodyMedium) }
                o.phase == Object3dViewModel.Phase.Failed -> Text(tr("obj3d.failed", o.error ?: ""), color = MaterialTheme.colorScheme.error)
                o.phase == Object3dViewModel.Phase.Cancelled -> Text(tr("obj3d.cancelled"))
                else -> {}
            }
            note?.let { Text(tr(it), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium) }
            vm.error?.let { Text(tr("common.error", it), color = MaterialTheme.colorScheme.error) }
            // The photo with the object SAM 3D gets (the mask), as the Vision tab shows it.
            val p = vm.preview
            if (p != null) {
                val bmp = remember(vm.overlay, p) { argbToImageBitmap(vm.overlay ?: p.argb, p.width, p.height) }
                Image(bmp, null, Modifier.weight(1f).fillMaxWidth().testTag("obj3d_tab_photo"), contentScale = ContentScale.Fit)
            } else Box(Modifier.weight(1f).fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(12.dp)),
                contentAlignment = Alignment.Center) { Text(tr("obj3d.tab.empty"), color = MaterialTheme.colorScheme.onSurfaceVariant) }
        }
        if (o.viewerOpen) Object3dViewer(o)
    }
}

/** The viewer, over the whole Vision tab. */
@OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
@Composable
fun Object3dViewer(o: Object3dViewModel) {
    val platform = LocalPlatform.current
    @OptIn(androidx.compose.ui.ExperimentalComposeUiApi::class)
    androidx.compose.ui.backhandler.BackHandler { o.closeViewer() }
    Surface(Modifier.fillMaxSize().testTag("obj3d_viewer"), color = MaterialTheme.colorScheme.background) {
        Column(Modifier.fillMaxSize()) {
            Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = { o.closeViewer() }, modifier = Modifier.testTag("obj3d_close")) {
                    Icon(Icons.AutoMirrored.Outlined.ArrowBack, tr("obj3d.viewer.close"))
                }
                Column(Modifier.weight(1f)) {
                    Text(tr("obj3d.viewer.title"), style = MaterialTheme.typography.titleLarge)
                    val b = o.bounds
                    Text(listOfNotNull(b?.let { tr("obj3d.gaussians", it.count) }, o.frame?.let { tr("obj3d.renderer", fixed1(it.ms)) })
                        .joinToString(" · "), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.testTag("obj3d_info"))
                }
                SingleChoiceSegmentedButtonRow(Modifier.testTag("obj3d_bg")) {
                    SplatBackground.entries.forEachIndexed { i, bg ->
                        SegmentedButton(selected = o.background == bg, onClick = { o.changeBackground(bg) },
                            shape = SegmentedButtonDefaults.itemShape(i, SplatBackground.entries.size),
                            modifier = Modifier.testTag("obj3d_bg_$bg")) { Text(tr("obj3d.bg.$bg")) }
                    }
                }
                Spacer(Modifier.width(8.dp))
                TextButton(onClick = {
                    platform.pickSavePath("object.ply")?.let { o.savePly(it) }
                }, modifier = Modifier.testTag("obj3d_save_ply")) { Text(tr("obj3d.savePly")) }
                TextButton(onClick = {
                    platform.pickSavePath("object-turn.gif")?.let { o.saveTurnGif(it) }
                }, modifier = Modifier.testTag("obj3d_save_gif")) { Text(tr("obj3d.saveGif")) }
            }
            HorizontalDivider()
            Box(Modifier.weight(1f).fillMaxWidth()) {
                SplatView(o, Modifier.fillMaxSize())
                Text(tr("obj3d.viewer.hint"), style = MaterialTheme.typography.labelMedium, color = Color.White,
                    modifier = Modifier.align(Alignment.BottomCenter).padding(12.dp)
                        .background(Color(0xB3191C20), RoundedCornerShape(12.dp)).padding(horizontal = 10.dp, vertical = 4.dp))
                o.viewerError?.let {
                    Text(tr("common.error", it), color = MaterialTheme.colorScheme.error,
                        modifier = Modifier.align(Alignment.TopCenter).padding(12.dp).testTag("obj3d_viewer_error"))
                }
                o.saved?.let {
                    Text(tr("obj3d.saved", it), style = MaterialTheme.typography.bodySmall,
                        modifier = Modifier.align(Alignment.TopStart).padding(12.dp)
                            .background(MaterialTheme.colorScheme.surfaceContainerHigh, RoundedCornerShape(8.dp))
                            .padding(horizontal = 8.dp, vertical = 4.dp).testTag("obj3d_saved"))
                }
            }
        }
    }
}

/** The splat image, drawn by the view model on demand; drag / wheel / double-click drive its camera. */
@Composable
private fun SplatView(o: Object3dViewModel, modifier: Modifier) {
    val f = o.frame
    val bitmap = remember(f) { f?.let { argbToImageBitmap(it.argb, it.width, it.height) } }
    val desc = tr("obj3d.viewer.hint")
    Box(modifier.onSizeChanged { o.resize(it.width, it.height) }
        .semantics { contentDescription = desc }
        .testTag("obj3d_canvas")
        .pointerInput(o) {
            // Drag: orbit (one pointer).
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                var last = down.position
                var moved = false
                while (true) {
                    val ev = awaitPointerEvent()
                    val ch = ev.changes.firstOrNull { it.id == down.id } ?: break
                    if (!ch.pressed) break
                    val d = ch.position - last
                    if (moved || d.getDistance() > viewConfiguration.touchSlop / 2) {
                        moved = true
                        o.dragBy(d.x, d.y)
                        last = ch.position
                        ch.consume()
                    }
                }
                if (moved) o.dragEnd()
            }
        }
        .pointerInput(o) { detectTapGestures(onDoubleTap = { o.resetView() }) }
        .pointerInput(o) {
            // The wheel (or a trackpad's two-finger scroll): zoom.
            awaitPointerEventScope {
                while (true) {
                    val ev = awaitPointerEvent()
                    if (ev.type == PointerEventType.Scroll) {
                        val dy = ev.changes.sumOf { it.scrollDelta.y.toDouble() }.toFloat()
                        if (dy != 0f) o.zoomBy(dy)
                        ev.changes.forEach { it.consume() }
                    }
                }
            }
        }) {
        if (bitmap != null) Image(bitmap, null, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
    }
}

private fun fixed1(x: Double) = ((x * 10).roundToInt() / 10.0).toString()
