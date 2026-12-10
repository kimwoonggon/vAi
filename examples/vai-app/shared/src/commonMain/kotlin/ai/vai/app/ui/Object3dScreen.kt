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
import kotlinx.coroutines.launch
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.Image
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ListItem
import androidx.compose.ui.draw.clip
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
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
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.PointerEventType
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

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

/**
 * The 3D tab: SAM 3D Objects on its own, no other model. A cutout photo (transparent background:
 * macOS "Remove Background" / "Copy Subject") starts at once; a plain photo: drag a box around
 * the object, then "3D로 만들기". The viewer opens when the job is done.
 */
@Composable
fun Object3dTab(o: Object3dViewModel, vision: ai.vai.app.vision.VisionViewModel) {
    androidx.compose.foundation.layout.BoxWithConstraints(Modifier.fillMaxSize()) {
        if (maxWidth < 840.dp) {
            // A phone: the controls take the screen; the 3D object opens over them (back closes it).
            if (o.viewerOpen) Object3dViewer(o)
            else Object3dControls(o, vision, Modifier.fillMaxSize().verticalScroll(rememberScrollState()), compact = true)
        } else Row(Modifier.fillMaxSize()) {
            Object3dControls(o, vision, Modifier.width(500.dp).fillMaxHeight())
            androidx.compose.material3.VerticalDivider()
            // The 3D object, rendered by vAi right here when the job is done (or a saved PLY is opened).
            if (o.viewerOpen) Object3dViewer(o, inline = true, modifier = Modifier.weight(1f).fillMaxHeight())
            else Box(Modifier.weight(1f).fillMaxHeight().background(MaterialTheme.colorScheme.surfaceContainerLow).testTag("obj3d_tab_render_empty"),
                contentAlignment = Alignment.Center) {
                Text(tr(if (o.running) "obj3d.tab.renderSoon" else "obj3d.tab.renderHere"), color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = MaterialTheme.typography.titleMedium)
            }
        }
    }
}

/** The tab's left side: how to pick the object, the photo, the job. */
@OptIn(androidx.compose.foundation.layout.ExperimentalLayoutApi::class)
@Composable
private fun Object3dControls(o: Object3dViewModel, vision: ai.vai.app.vision.VisionViewModel, modifier: Modifier, compact: Boolean = false) {
    val platform = LocalPlatform.current
    val jobScope = androidx.compose.runtime.rememberCoroutineScope()
    run {
        Column(modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(Icons.Outlined.ViewInAr, null, Modifier.size(28.dp), tint = MaterialTheme.colorScheme.primary)
                Spacer(Modifier.width(10.dp))
                Text("SAM 3D Objects", style = MaterialTheme.typography.headlineSmall, modifier = Modifier.testTag("obj3d_tab_title"))
            }
            Row {
                Text(tr(o.backend.labelKey), style = MaterialTheme.typography.labelMedium, color = Color(0xFFA63C00),
                    modifier = Modifier.background(Color(0x1AA63C00), RoundedCornerShape(6.dp)).padding(horizontal = 8.dp, vertical = 2.dp))
            }
            Text(tr("obj3d.tab.intro"), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            val unavailable = o.backend.unavailableReason
            if (unavailable != null) Text(tr("obj3d.unavailable", unavailable), style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.error)
            val photo = o.photo
            val sam = o.pick.usesSam
            val samMask = if (sam && vision.imagePath == photo?.path) vision.objectMask() else null
            val canMake = unavailable == null && !o.running && !o.opening &&
                (if (sam) samMask != null && !vision.busy && !vision.clicking else o.photoMask() != null)
            // How to pick the object: SAM 3.1 by text or by clicks (as in the Vision tab), or a dragged box.
            SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().testTag("obj3d_pick")) {
                ai.vai.app.object3d.Pick3d.entries.forEachIndexed { i, m ->
                    SegmentedButton(selected = o.pick == m, onClick = { choosePick(o, vision, m) },
                        enabled = !o.running && (m != ai.vai.app.object3d.Pick3d.Click || !vision.modelLoaded || vision.supportsClicks),
                        shape = SegmentedButtonDefaults.itemShape(i, ai.vai.app.object3d.Pick3d.entries.size),
                        modifier = Modifier.testTag("obj3d_pick_${m.name}")) { Text(tr("obj3d.pick.${m.name}"), maxLines = 1) }
                }
            }
            androidx.compose.foundation.layout.FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp),
                itemVerticalAlignment = Alignment.CenterVertically) {
                // The picker straight from the click: a modal file dialog inside a coroutine breaks Compose's dispatcher.
                OutlinedButton(onClick = { platform.pickImagesAsync(false) { paths -> paths.firstOrNull()?.let { open3dPhoto(o, vision, it) } } },
                    enabled = !o.running && !o.opening, modifier = Modifier.testTag("obj3d_tab_open")) { Text(tr("obj3d.tab.open")) }
                Button(onClick = {
                    // SAM 3.1 goes first: its GPU memory and SAM 3D's together do not fit a phone (nor the emulator's
                    // mappable memory). Its masks stay on the photo; picking again loads it again.
                    if (sam) { val img = vision.image; val bits = samMask?.bits
                        if (img != null && bits != null) jobScope.launch { vision.releaseModel(); o.start(img, bits) } } else o.startPhoto()
                }, enabled = canMake, modifier = Modifier.testTag("obj3d_tab_make")) { Text(tr("obj3d.make")) }
                if (o.result != null && !o.running) OutlinedButton(onClick = { o.result?.let { o.openViewer(it.plyPath) } },
                    modifier = Modifier.testTag("obj3d_tab_view")) { Text(tr("obj3d.view")) }
                val pickTitle = tr("obj3d.openPly")
                var listing by remember { mutableStateOf(false) }
                TextButton(onClick = {
                    if (platform.hasFilePicker) platform.pickFile(pickTitle, setOf("ply"))?.let { o.openViewer(it) }
                    else listing = true
                }, modifier = Modifier.testTag("obj3d_open_ply")) { Text(pickTitle) }
                if (listing) SavedPlyDialog(o, platform, onDismiss = { listing = false })
            }
            // What to do next, in one line.
            val step = when {
                o.opening -> "obj3d.tab.opening"
                o.running -> null
                photo == null -> null
                sam && vision.modelLoading -> "obj3d.tab.samLoading"
                sam && !vision.modelLoaded -> "obj3d.tab.samLoad"
                sam && samMask == null -> if (o.pick == ai.vai.app.object3d.Pick3d.Click) "obj3d.tab.clickPick" else "obj3d.tab.textPick"
                sam -> "obj3d.tab.samReady"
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
            // A phone scrolls the controls: the photo gets a fixed height there.
            val photoMod = if (compact) Modifier.fillMaxWidth().height(440.dp) else Modifier.weight(1f).fillMaxWidth()
            if (sam && photo != null) SamPicker(vision, photoMod, showModes = false)
            else if (photo != null) PhotoWithBox(o, photo, photoMod)
            else Box(photoMod.background(MaterialTheme.colorScheme.surfaceContainer, RoundedCornerShape(12.dp))
                .testTag("obj3d_tab_drop"), contentAlignment = Alignment.Center) {
                Text(tr("obj3d.tab.empty"), color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.titleMedium)
            }
        }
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
    fun toImage(p: androidx.compose.ui.geometry.Offset): androidx.compose.ui.geometry.Offset? = fit?.let { (sc, ox, oy) ->
        androidx.compose.ui.geometry.Offset(((p.x - ox) / sc).coerceIn(0f, img.width.toFloat()), ((p.y - oy) / sc).coerceIn(0f, img.height.toFloat()))
    }
    Box(modifier.onSizeChanged { size = it }.testTag("obj3d_tab_photo")
        .pointerInput(photo, o.running) {
            if (photo.cutout != null || o.running) return@pointerInput
            // From the press itself (detectDragGestures starts after the touch slop, so the box began late).
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                val from = toImage(down.position) ?: return@awaitEachGesture
                while (true) {
                    val ev = awaitPointerEvent()
                    val ch = ev.changes.firstOrNull { it.id == down.id } ?: break
                    val to = toImage(ch.position)
                    if (to != null && (kotlin.math.abs(to.x - from.x) > 1f || kotlin.math.abs(to.y - from.y) > 1f))
                        o.box = ai.vai.app.vision.Box(minOf(from.x, to.x), minOf(from.y, to.y), maxOf(from.x, to.x), maxOf(from.y, to.y))
                    ch.consume()
                    if (!ch.pressed) break
                }
            }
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
@OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class, androidx.compose.foundation.layout.ExperimentalLayoutApi::class)
@Composable
fun Object3dViewer(o: Object3dViewModel, inline: Boolean = false, modifier: Modifier = Modifier.fillMaxSize()) {
    val platform = LocalPlatform.current
    @OptIn(androidx.compose.ui.ExperimentalComposeUiApi::class)
    if (!inline) androidx.compose.ui.backhandler.BackHandler { o.closeViewer() }
    Surface(modifier.testTag("obj3d_viewer"), color = MaterialTheme.colorScheme.background) {
        Column(Modifier.fillMaxSize()) {
            Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                if (!inline) IconButton(onClick = { o.closeViewer() }, modifier = Modifier.testTag("obj3d_close")) {
                    Icon(Icons.AutoMirrored.Outlined.ArrowBack, tr("obj3d.viewer.close"))
                }
                Column(Modifier.weight(1f)) {
                    Text(tr("obj3d.viewer.title"), style = MaterialTheme.typography.titleLarge)
                    val b = o.bounds
                    Text(listOfNotNull(b?.let { tr("obj3d.gaussians", it.count) }, o.frame?.let { tr("obj3d.renderer", fixed1(it.ms)) })
                        .joinToString(" · "), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.testTag("obj3d_info"))
                }
            }
            // The background and the saves: beside the title on a wide window, wrapped under it on a phone.
            androidx.compose.foundation.layout.FlowRow(Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp), itemVerticalAlignment = Alignment.CenterVertically) {
                SingleChoiceSegmentedButtonRow(Modifier.testTag("obj3d_bg")) {
                    SplatBackground.entries.forEachIndexed { i, bg ->
                        SegmentedButton(selected = o.background == bg, onClick = { o.changeBackground(bg) },
                            shape = SegmentedButtonDefaults.itemShape(i, SplatBackground.entries.size),
                            modifier = Modifier.testTag("obj3d_bg_$bg")) { Text(tr("obj3d.bg.$bg")) }
                    }
                }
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
                Text(tr(if (platform.hasFilePicker) "obj3d.viewer.hint" else "obj3d.viewer.hint.touch"), style = MaterialTheme.typography.labelMedium, color = Color.White,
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

/** The splat image, drawn by the view model on demand; drag / pinch / wheel / double-click drive its camera. */
@Composable
private fun SplatView(o: Object3dViewModel, modifier: Modifier) {
    val f = o.frame
    val bitmap = remember(f) { f?.let { argbToImageBitmap(it.argb, it.width, it.height) } }
    val desc = tr(if (LocalPlatform.current.hasFilePicker) "obj3d.viewer.hint" else "obj3d.viewer.hint.touch")
    Box(modifier.onSizeChanged { o.resize(it.width, it.height) }
        .semantics { contentDescription = desc }
        .testTag("obj3d_canvas")
        .pointerInput(o) {
            // One finger (or the mouse): orbit. Two fingers: pinch zooms, their midpoint pans.
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                var last = down.position
                var moved = false
                var pair: Pair<Offset, Float>? = null   // the last two-finger midpoint and spread
                while (true) {
                    val ev = awaitPointerEvent()
                    val held = ev.changes.filter { it.pressed }
                    if (held.isEmpty()) break
                    if (held.size >= 2) {
                        val a = held[0].position; val b = held[1].position
                        val mid = (a + b) / 2f; val spread = (a - b).getDistance()
                        val p = pair
                        if (p != null && p.second > 0f && spread > 0f) {
                            val d = mid - p.first
                            o.pinchBy(spread / p.second, d.x, d.y)
                            moved = true
                        }
                        pair = mid to spread
                        ev.changes.forEach { it.consume() }
                        continue
                    }
                    // Back to one finger: carry on orbiting from where it is (no jump).
                    val ch = held[0]
                    if (pair != null) { pair = null; last = ch.position; continue }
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

/** Where there is no file picker (Android): the PLYs the app made or saved, newest first, with the job's photo. */
@Composable
private fun SavedPlyDialog(o: Object3dViewModel, platform: PlatformUi, onDismiss: () -> Unit) {
    val items = remember { o.savedPlys(listOf(platform.exportDir())) }
    AlertDialog(onDismissRequest = onDismiss,
        title = { Text(tr("obj3d.openPly").trimEnd('…')) },
        text = {
            if (items.isEmpty()) Text(tr("obj3d.saved.none"))
            else LazyColumn(Modifier.heightIn(max = 420.dp).testTag("obj3d_saved_list")) {
                items(items, key = { it.path }) { p ->
                    val thumb = remember(p.photo) { p.photo?.let { platform.thumbnail(it, 128) } }
                    ListItem(
                        headlineContent = { Text(p.name, maxLines = 1, overflow = TextOverflow.Ellipsis) },
                        supportingContent = { Text(tr("obj3d.saved.size", fixed1(p.bytes / 1e6))) },
                        leadingContent = {
                            if (thumb != null) Image(thumb, null, Modifier.size(48.dp).clip(RoundedCornerShape(8.dp)), contentScale = ContentScale.Crop)
                            else Icon(Icons.Outlined.ViewInAr, null, Modifier.size(48.dp))
                        },
                        modifier = Modifier.clickable { onDismiss(); o.openViewer(p.path) }.testTag("obj3d_saved_item"))
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text(tr("obj3d.viewer.close")) } })
}

private fun fixed1(x: Double) = ((x * 10).roundToInt() / 10.0).toString()

/** Opens a photo in the 3D tab; picking with SAM 3.1 opens it in SAM 3.1's photo too (one model, shared with the Vision tab). */
fun open3dPhoto(o: Object3dViewModel, vision: ai.vai.app.vision.VisionViewModel, path: String, photoToo: Boolean = true) {
    if (photoToo) o.openPhoto(path)
    if (o.pick.usesSam) {
        vision.mode = ai.vai.app.vision.VisionMode.Single
        vision.openImage(path)
    }
}

/** Text or Click: SAM 3.1 in that input mode, loaded now if it is not (and the 3D photo opened in it). */
fun choosePick(o: Object3dViewModel, vision: ai.vai.app.vision.VisionViewModel, m: ai.vai.app.object3d.Pick3d) {
    o.pick = m
    if (!m.usesSam) return
    vision.changeInputMode(if (m == ai.vai.app.object3d.Pick3d.Click) ai.vai.app.vision.InputMode.Click else ai.vai.app.vision.InputMode.Text)
    if (!vision.modelLoaded && !vision.modelLoading) vision.loadModel()
    o.photo?.let { if (vision.imagePath != it.path) open3dPhoto(o, vision, it.path, photoToo = false) }
}
