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
import androidx.compose.foundation.gestures.detectDragGestures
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
 * The 3D tab: SAM 3D Objects on its own, no other model. A cutout photo (transparent background:
 * macOS "Remove Background" / "Copy Subject") starts at once; a plain photo: drag a box around
 * the object, then "3D로 만들기". The viewer opens when the job is done.
 */
@Composable
fun Object3dTab(o: Object3dViewModel) {
    val platform = LocalPlatform.current
    val scope = rememberCoroutineScope()
    Box(Modifier.fillMaxSize()) {
        Column(Modifier.fillMaxSize().padding(24.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Outlined.ViewInAr, null, Modifier.size(28.dp), tint = MaterialTheme.colorScheme.primary)
                Spacer(Modifier.width(10.dp))
                Text("SAM 3D Objects", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.testTag("obj3d_tab_title"))
                Spacer(Modifier.width(12.dp))
                Text(tr(o.backend.labelKey), style = MaterialTheme.typography.labelMedium, color = Color(0xFFA63C00),
                    modifier = Modifier.background(Color(0x1AA63C00), RoundedCornerShape(6.dp)).padding(horizontal = 8.dp, vertical = 2.dp))
            }
            Text(tr("obj3d.tab.intro"), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            val unavailable = o.backend.unavailableReason
            if (unavailable != null) Text(tr("obj3d.unavailable", unavailable), style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error)
            val photo = o.photo
            val canMake = unavailable == null && !o.running && !o.opening && o.photoMask() != null
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically) {
                OutlinedButton(onClick = { scope.launch { pickPhoto(platform)?.let { o.openPhoto(it) } } },
                    enabled = !o.running && !o.opening, modifier = Modifier.testTag("obj3d_tab_open")) { Text(tr("obj3d.tab.open")) }
                Button(onClick = { o.startPhoto() }, enabled = canMake, modifier = Modifier.testTag("obj3d_tab_make")) { Text(tr("obj3d.make")) }
                if (o.result != null && !o.running) OutlinedButton(onClick = { o.result?.let { o.openViewer(it.plyPath) } },
                    modifier = Modifier.testTag("obj3d_tab_view")) { Text(tr("obj3d.view")) }
                val pickTitle = tr("obj3d.openPly")
                TextButton(onClick = { platform.pickFile(pickTitle, setOf("ply"))?.let { o.openViewer(it) } }) { Text(pickTitle) }
            }
            // What to do next, in one line.
            val step = when {
                o.opening -> "obj3d.tab.opening"
                o.running -> null
                photo == null -> null
                photo.cutout != null -> "obj3d.tab.cutout"
                o.box == null -> "obj3d.tab.dragBox"
                else -> "obj3d.tab.boxReady"
            }
            step?.let { Text(tr(it), style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag("obj3d_tab_step")) }
            when {
                o.running -> Running(o)
                o.phase == Object3dViewModel.Phase.Done -> o.result?.let { r ->
                    Text(tr("obj3d.done", clock(o.elapsedSeconds ?: r.seconds), r.gaussians), style = MaterialTheme.typography.bodyMedium) }
                o.phase == Object3dViewModel.Phase.Failed -> Text(tr("obj3d.failed", o.error ?: ""), color = MaterialTheme.colorScheme.error)
                o.phase == Object3dViewModel.Phase.Cancelled -> Text(tr("obj3d.cancelled"))
                else -> {}
            }
            o.photoError?.let { Text(tr("obj3d.tab.badPhoto", it), color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag("obj3d_tab_error")) }
            if (photo != null) PhotoWithBox(o, photo, Modifier.weight(1f).fillMaxWidth())
            else Box(Modifier.weight(1f).fillMaxWidth().background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(12.dp))
                .testTag("obj3d_tab_drop"), contentAlignment = Alignment.Center) {
                Text(tr("obj3d.tab.empty"), color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.titleMedium)
            }
        }
        if (o.viewerOpen) Object3dViewer(o)
    }
}

/** The photo, its object shown (outside dimmed), and a box dragged on it when it has no cutout. */
@Composable
private fun PhotoWithBox(o: Object3dViewModel, photo: ai.vai.app.object3d.Photo3d, modifier: Modifier) {
    val img = photo.image
    // At most ~1600 px on the long side for the screen.
    val step = maxOf(1, maxOf(img.width, img.height) / 1600)
    val pw = img.width / step; val ph = img.height / step
    val mask = o.photoMask()
    val bmp = remember(photo, mask) {
        val px = IntArray(pw * ph) { i ->
            val x = (i % pw) * step; val y = (i / pw) * step
            val k = y * img.width + x
            val c = img.argb[k]
            if (mask == null || mask[k]) c else {
                val r = ((c shr 16) and 0xFF) / 3; val g = ((c shr 8) and 0xFF) / 3; val b = (c and 0xFF) / 3
                (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        argbToImageBitmap(px, pw, ph)
    }
    var size by remember { mutableStateOf(androidx.compose.ui.unit.IntSize.Zero) }
    // The fitted photo inside the panel: scale and offset (panel px per image px).
    val fit = remember(size, img.width, img.height) {
        if (size.width == 0 || size.height == 0) null else {
            val sc = minOf(size.width.toFloat() / img.width, size.height.toFloat() / img.height)
            Triple(sc, (size.width - img.width * sc) / 2f, (size.height - img.height * sc) / 2f)
        }
    }
    var dragFrom by remember { mutableStateOf<androidx.compose.ui.geometry.Offset?>(null) }
    fun toImage(p: androidx.compose.ui.geometry.Offset): androidx.compose.ui.geometry.Offset? = fit?.let { (sc, ox, oy) ->
        androidx.compose.ui.geometry.Offset(((p.x - ox) / sc).coerceIn(0f, img.width.toFloat()), ((p.y - oy) / sc).coerceIn(0f, img.height.toFloat()))
    }
    Box(modifier.onSizeChanged { size = it }.testTag("obj3d_tab_photo")
        .pointerInput(photo, o.running) {
            if (photo.cutout != null || o.running) return@pointerInput
            detectDragGestures(
                onDragStart = { p -> dragFrom = toImage(p) },
                onDrag = { change, _ ->
                    val a = dragFrom; val b = toImage(change.position)
                    if (a != null && b != null) o.box = ai.vai.app.vision.Box(minOf(a.x, b.x), minOf(a.y, b.y), maxOf(a.x, b.x), maxOf(a.y, b.y))
                },
                onDragEnd = { dragFrom = null },
            )
        }) {
        Image(bmp, null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
        val b = o.box
        if (b != null && photo.cutout == null && fit != null) {
            val (sc, ox, oy) = fit
            val line = MaterialTheme.colorScheme.primary
            androidx.compose.foundation.Canvas(Modifier.fillMaxSize()) {
                drawRect(line, topLeft = androidx.compose.ui.geometry.Offset(ox + b.x0 * sc, oy + b.y0 * sc),
                    size = androidx.compose.ui.geometry.Size((b.x1 - b.x0) * sc, (b.y1 - b.y0) * sc),
                    style = androidx.compose.ui.graphics.drawscope.Stroke(width = 3f))
            }
        }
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
