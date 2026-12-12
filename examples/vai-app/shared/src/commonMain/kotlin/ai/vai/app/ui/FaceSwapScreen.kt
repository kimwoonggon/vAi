/*=============================================================================
  Written by   (contributor)
  UI           The Face swap tab, laid out like Vision: a phone keeps the
               header, the stage and the action row put and scrolls the panel
               below; a wide window has the stage on the left and a 380 dp
               panel on the right.
                 stage    the photo with its faces boxed (a tap turns one on or
                          off), or the result (holding it shows the original),
                          with the "AI generated" badge and the time
                 action   Swap (n of m faces) or Cancel while it runs, the
                          reason when it cannot start, the photo buttons, and
                          Save / Share / Clear for a result
                 panel    the reference faces (up to 30: album, camera, or a
                          drop; a tap selects the identity, a long press
                          removes it with Undo), options, the models
               The first visit asks for consent (people in the photos agreed,
               on-device only, results are marked, non-commercial licences).
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.faceswap.Face
import ai.vai.app.faceswap.FaceSwapViewModel
import ai.vai.app.faceswap.Reference
import ai.vai.app.i18n.tr
import ai.vai.app.vision.RgbImage
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Redo
import androidx.compose.material.icons.automirrored.outlined.Undo
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.SwapVert
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.IconToggleButton
import androidx.compose.material.icons.outlined.Compare
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Face
import androidx.compose.material.icons.outlined.Language
import androidx.compose.material.icons.outlined.PhotoLibrary
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.SnackbarResult
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

@Composable
fun FaceSwapScreen(vm: FaceSwapViewModel, onOpenModels: (() -> Unit)? = null) {
    val snackbar = remember { SnackbarHostState() }
    val notice = vm.notice
    val message = notice?.let { tr("faceswap.notice.${it.kind}", it.arg) }
    val undo = if (notice?.undo != null) tr("faceswap.undo") else null
    LaunchedEffect(notice?.seq) {
        if (notice == null || message == null) return@LaunchedEffect
        snackbar.currentSnackbarData?.dismiss()
        // A notice that can be undone (a removed reference, a closed photo) stays long enough to reach.
        val duration = if (undo != null) SnackbarDuration.Long else SnackbarDuration.Short
        if (snackbar.showSnackbar(message, undo, duration = duration) == SnackbarResult.ActionPerformed)
            notice.undo?.invoke()
        vm.clearNotice()
    }
    var addSheet by remember { mutableStateOf(false) }
    Box(Modifier.fillMaxSize().testTag("faceswap_screen")) {
        FaceSwapContent(vm, onOpenModels) { addSheet = true }
        SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter).padding(16.dp).testTag("faceswap_snackbar"))
    }
    if (addSheet) AddReferenceSheet(vm) { addSheet = false }
    if (!vm.consented) ConsentDialog(vm)
}

@Composable
private fun FaceSwapContent(vm: FaceSwapViewModel, onOpenModels: (() -> Unit)?, onAddReference: () -> Unit) {
    if (LocalCompact.current) {
        PhoneLayout(
            top = { TopBar(vm) },
            photo = { Stage(vm, Modifier.fillMaxSize().padding(horizontal = 16.dp)) },
            tools = { Column(Modifier.padding(horizontal = 16.dp).padding(top = 8.dp)) { ActionRow(vm) } },
            panel = {
                Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 12.dp)
                    .testTag("faceswap_panel"), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Panel(vm, onOpenModels, onAddReference)
                }
            },
            maxPhoto = 300.dp, minPhoto = 160.dp, minPanel = 140.dp, modifier = Modifier.fillMaxSize(),
        )
    } else {
        Row(Modifier.fillMaxSize()) {
            Column(Modifier.weight(1f).fillMaxHeight()) {
                TopBar(vm)
                Column(Modifier.weight(1f).padding(start = 16.dp, end = 16.dp, bottom = 16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Stage(vm, Modifier.fillMaxWidth().weight(1f))
                    ActionRow(vm)
                }
            }
            VerticalDivider()
            Column(Modifier.width(380.dp).fillMaxHeight().verticalScroll(rememberScrollState()).padding(16.dp)
                .testTag("faceswap_panel"), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Panel(vm, onOpenModels, onAddReference)
            }
        }
    }
}

@Composable
private fun TopBar(vm: FaceSwapViewModel) {
    Column(Modifier.fillMaxWidth().padding(start = 16.dp, end = 8.dp, top = 8.dp, bottom = 8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(tr("faceswap.title"), Modifier.weight(1f).testTag("faceswap_title"), style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.SemiBold, maxLines = 1)
            LocalLangToggle.current?.let { toggle ->
                IconButton(onClick = toggle, modifier = Modifier.testTag("lang_toggle")) { Icon(Icons.Outlined.Language, tr("lang.toggle")) }
            }
        }
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Badge(modelStateText(vm), good = if (vm.modelLoaded) true else if (vm.unavailableReason != null) false else null,
                modifier = Modifier.testTag("faceswap_model_state"))
            vm.selected?.let { Badge(tr("faceswap.identity", it.name), modifier = Modifier.testTag("faceswap_identity_chip")) }
            MonitorChip()
        }
    }
}

@Composable
private fun modelStateText(vm: FaceSwapViewModel): String = when {
    vm.modelLoading -> tr("faceswap.model.loading")
    vm.modelLoaded -> vm.loadMs?.let { tr("faceswap.model.loadedIn", secsText(it)) } ?: tr("faceswap.model.loaded")
    vm.unavailableReason != null -> tr("faceswap.model.missing")
    else -> tr("faceswap.model.notLoaded")
}

private fun secsText(ms: Double) = if (ms < 1000) fixed(ms / 1000, 2) else fixed(ms / 1000, 1)

// ---- the stage ----------------------------------------------------------------------------

/** Where an image of [iw] x [ih] lands when fitted into [w] x [h]: scale and offset. */
private data class Fit(val scale: Float, val dx: Float, val dy: Float) {
    fun x(px: Float) = dx + px * scale
    fun y(py: Float) = dy + py * scale

    companion object {
        fun of(iw: Int, ih: Int, w: Float, h: Float): Fit {
            val s = min(w / iw, h / ih)
            return Fit(s, (w - iw * s) / 2, (h - ih * s) / 2)
        }
    }
}

@Composable
private fun Stage(vm: FaceSwapViewModel, modifier: Modifier) {
    val photo = vm.photo
    Surface(modifier.testTag("faceswap_stage"), shape = RoundedCornerShape(12.dp), color = MaterialTheme.colorScheme.surfaceContainerHighest) {
        if (photo == null) { EmptyStage(vm); return@Surface }
        val showing = if (vm.result != null && !vm.showOriginal) vm.result!! else photo
        val bitmap = remember(showing) { showing.toImageBitmap() }
        val faces = vm.faces
        val enabled = vm.enabled
        val boxes = vm.result == null || vm.showOriginal
        val primary = MaterialTheme.colorScheme.primary
        val outline = MaterialTheme.colorScheme.outline
        val muted = MaterialTheme.colorScheme.onSurfaceVariant
        BoxWithConstraints(Modifier.fillMaxSize()) {
            val w = constraints.maxWidth.toFloat()
            val h = constraints.maxHeight.toFloat()
            val fit = Fit.of(photo.width, photo.height, w, h)
            Canvas(Modifier.fillMaxSize().pointerInput(faces, vm.result) {
                detectTapGestures(
                    onTap = { p ->
                        if (vm.result != null) return@detectTapGestures
                        val ix = (p.x - fit.dx) / fit.scale
                        val iy = (p.y - fit.dy) / fit.scale
                        faces.indices.firstOrNull { i -> val b = faces[i].box; ix in b.x0..b.x1 && iy in b.y0..b.y1 }?.let(vm::toggleFace)
                    },
                    onPress = {
                        if (vm.result != null) {
                            vm.showOriginal = true
                            tryAwaitRelease()
                            vm.showOriginal = false
                        }
                    },
                )
            }) {
                drawImage(bitmap, srcOffset = IntOffset.Zero, srcSize = IntSize(bitmap.width, bitmap.height),
                    dstOffset = IntOffset(fit.dx.roundToInt(), fit.dy.roundToInt()),
                    dstSize = IntSize((photo.width * fit.scale).roundToInt(), (photo.height * fit.scale).roundToInt()))
                if (boxes) faces.forEachIndexed { i, f -> drawFace(f, i in enabled, fit, primary, outline, muted) }
            }
            if (boxes) faces.forEachIndexed { i, f ->
                // The number on each box (a tag per face for tests).
                val on = i in enabled
                Text("${i + 1}", Modifier.offset { IntOffset((fit.x(f.box.x0) + 4f).roundToInt(), (fit.y(f.box.y0) + 1f).roundToInt()) }
                    .testTag("faceswap_face_$i"),
                    color = if (on) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurface,
                    style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold)
            }
            if (vm.result != null) {
                // The original on view is not AI-generated: no badge over it.
                if (!vm.showOriginal)
                    Badge(tr("faceswap.aiGenerated"), modifier = Modifier.align(Alignment.BottomStart).padding(8.dp).testTag("faceswap_ai_badge"))
                vm.stats?.let { s ->
                    Badge(tr("faceswap.secs", secsText(s.totalMs)), good = true,
                        modifier = Modifier.align(Alignment.BottomEnd).padding(8.dp).testTag("faceswap_time"))
                }
                if (vm.showOriginal) Badge(tr("faceswap.original"), modifier = Modifier.align(Alignment.TopStart).padding(8.dp))
            }
            if (!vm.busy) {
                // Closes the photo (the notice's Undo reopens it): on the picture's own top-right corner.
                val density = LocalDensity.current
                val side = with(density) { 42.dp.toPx() }
                val right = fit.dx + photo.width * fit.scale
                Surface(Modifier.offset { IntOffset((right - side).roundToInt().coerceAtLeast(0), fit.dy.roundToInt() + with(density) { 6.dp.roundToPx() }) }
                    .size(36.dp), shape = CircleShape,
                    color = Color.Black.copy(alpha = 0.45f)) {
                    IconButton(onClick = vm::closePhoto, modifier = Modifier.testTag("faceswap_photo_close")) {
                        Icon(Icons.Outlined.Close, tr("faceswap.photo.close"), tint = Color.White, modifier = Modifier.size(20.dp))
                    }
                }
            }
            if (vm.busy) {
                Box(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.scrim.copy(alpha = 0.4f)), contentAlignment = Alignment.Center) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        CircularProgressIndicator()
                        Spacer(Modifier.height(8.dp))
                        Text(tr("faceswap.stage.${vm.stage ?: "work"}"), color = Color.White, modifier = Modifier.testTag("faceswap_stage_text"))
                    }
                }
            }
        }
    }
}

private fun androidx.compose.ui.graphics.drawscope.DrawScope.drawFace(f: Face, on: Boolean, fit: Fit, primary: Color, outline: Color, muted: Color) {
    val tl = Offset(fit.x(f.box.x0), fit.y(f.box.y0))
    val size = Size(f.box.width * fit.scale, f.box.height * fit.scale)
    val stroke = 2.dp.toPx()
    when {
        !f.swappable -> drawRect(muted, tl, size, style = Stroke(stroke, pathEffect = PathEffect.dashPathEffect(floatArrayOf(6f, 6f))))
        on -> {
            drawRect(primary, tl, size, style = Stroke(stroke))
            drawRect(primary, tl, Size(18.dp.toPx(), 16.dp.toPx()))
        }
        else -> drawRect(outline, tl, size, style = Stroke(stroke, pathEffect = PathEffect.dashPathEffect(floatArrayOf(10f, 8f))))
    }
}

@Composable
private fun EmptyStage(vm: FaceSwapViewModel) {
    val platform = LocalPlatform.current
    Column(Modifier.fillMaxSize().padding(16.dp), horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
        Icon(Icons.Outlined.Face, null, Modifier.size(40.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(8.dp))
        Text(tr(if (vm.references.isEmpty()) "faceswap.empty.noRefs" else "faceswap.empty.noPhoto"),
            style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(12.dp))
        PhotoButtons(vm, platform)
    }
}

@Composable
private fun PhotoButtons(vm: FaceSwapViewModel, platform: PlatformUi) {
    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = { platform.pickImagesAsync(false) { it.firstOrNull()?.let(vm::openPhoto) } },
            enabled = !vm.busy && vm.consented, modifier = Modifier.testTag("faceswap_photo_album")) {
            Icon(Icons.Outlined.PhotoLibrary, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("faceswap.photo.album"))
        }
        if (platform.canCapture) OutlinedButton(onClick = { platform.capturePhotos { paths, _ -> paths.firstOrNull()?.let(vm::openPhoto) } },
            enabled = !vm.busy && vm.consented, modifier = Modifier.testTag("faceswap_photo_camera")) {
            Icon(Icons.Outlined.CameraAlt, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("faceswap.photo.camera"))
        }
    }
}

// ---- the action row -----------------------------------------------------------------------

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ActionRow(vm: FaceSwapViewModel) {
    val platform = LocalPlatform.current
    val scope = rememberCoroutineScope()
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            if (vm.busy) {
                OutlinedButton(onClick = vm::cancel, modifier = Modifier.testTag("faceswap_cancel")) { Text(tr("faceswap.cancel")) }
            } else {
                val on = vm.enabled.size
                val all = vm.faces.size
                Button(onClick = { vm.swap() }, enabled = vm.canSwap, modifier = Modifier.testTag("faceswap_swap")) {
                    Text(if (all > 0) tr("faceswap.swapN", on.toString(), all.toString()) else tr("faceswap.swap"))
                }
            }
            if (vm.photo != null) {
                IconButton(onClick = vm::undo, enabled = vm.canUndo, modifier = Modifier.testTag("faceswap_undo")) {
                    Icon(Icons.AutoMirrored.Outlined.Undo, tr("faceswap.history.undo"))
                }
                IconButton(onClick = vm::redo, enabled = vm.canRedo, modifier = Modifier.testTag("faceswap_redo")) {
                    Icon(Icons.AutoMirrored.Outlined.Redo, tr("faceswap.history.redo"))
                }
                // The photo and the chosen reference trade places (the photo above, the references below).
                IconButton(onClick = { vm.swapRoles() }, enabled = !vm.busy && vm.selected != null,
                    modifier = Modifier.testTag("faceswap_swap_roles")) {
                    Icon(Icons.Outlined.SwapVert, tr("faceswap.swapRoles"))
                }
                // The photo as it was opened (every swap starts from it); pressing and holding the
                // picture shows it too.
                IconToggleButton(checked = vm.showOriginal, onCheckedChange = { vm.showOriginal = it },
                    enabled = vm.result != null, modifier = Modifier.testTag("faceswap_show_original")) {
                    Icon(Icons.Outlined.Compare, tr("faceswap.showOriginal"),
                        tint = if (vm.showOriginal) MaterialTheme.colorScheme.primary else LocalContentColor.current)
                }
                OutlinedButton(onClick = { platform.pickImagesAsync(false) { it.firstOrNull()?.let(vm::openPhoto) } }, enabled = !vm.busy,
                    modifier = Modifier.testTag("faceswap_change_photo")) {
                    Icon(Icons.Outlined.PhotoLibrary, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("faceswap.photo.change"))
                }
                // A new photo straight from the camera, swapped as soon as its faces are found when auto-run is on.
                if (platform.canCapture) OutlinedButton(onClick = { platform.capturePhotos { paths, _ -> paths.firstOrNull()?.let(vm::openPhoto) } },
                    enabled = !vm.busy, modifier = Modifier.testTag("faceswap_retake")) {
                    Icon(Icons.Outlined.CameraAlt, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("faceswap.photo.camera"))
                }
            }
            if (vm.result != null && !vm.busy) {
                TextButton(onClick = {
                    scope.launch {
                        val path = vm.saveResult(platform.exportDir()) ?: return@launch
                        vm.savedNote = platform.publish(path) ?: path
                    }
                }, modifier = Modifier.testTag("faceswap_save")) { Text(tr("faceswap.save")) }
                if (platform.canShareFiles) TextButton(onClick = {
                    scope.launch {
                        val dir = platform.sharePath("x.png")?.substringBeforeLast('/') ?: return@launch
                        vm.saveResult(dir)?.let { platform.shareFile(it, "image/png") }
                    }
                }, modifier = Modifier.testTag("faceswap_share")) { Text(tr("faceswap.share")) }
                TextButton(onClick = vm::clearResult, modifier = Modifier.testTag("faceswap_clear")) { Text(tr("faceswap.clear")) }
            }
        }
        if (vm.busy) LinearProgressIndicator(Modifier.fillMaxWidth().testTag("faceswap_progress"))
        val line = vm.error ?: vm.savedNote?.let { tr("faceswap.saved", it) } ?: if (!vm.busy) vm.blocker?.let { tr("faceswap.why.$it") } else null
        line?.let {
            Text(it, style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag("faceswap_line"),
                color = if (vm.error != null) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant)
        }
        if (!vm.busy && vm.stats != null && vm.result != null) {
            val s = vm.stats!!
            Text(tr("faceswap.timing", s.swapped.toString(), ms(vm.detectMs ?: 0.0), ms(s.generatorMs), ms(s.totalMs)),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.testTag("faceswap_timing"))
        }
    }
}

private fun ms(v: Double) = "${v.roundToInt()} ms"

// ---- the panel ----------------------------------------------------------------------------

@Composable
private fun Panel(vm: FaceSwapViewModel, onOpenModels: (() -> Unit)?, onAddReference: () -> Unit) {
    if (!vm.modelLoaded) ModelCard(vm, onOpenModels)
    ReferencesCard(vm, onAddReference)
    OptionsCard(vm)
    if (vm.modelLoaded) ModelCard(vm, onOpenModels)
}

@Composable
private fun FCard(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Surface(modifier.fillMaxWidth(), shape = RoundedCornerShape(12.dp), color = MaterialTheme.colorScheme.surfaceContainer) {
        Column(Modifier.padding(horizontal = 16.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(6.dp), content = content)
    }
}

@OptIn(ExperimentalLayoutApi::class, ExperimentalFoundationApi::class)
@Composable
private fun ReferencesCard(vm: FaceSwapViewModel, onAdd: () -> Unit) {
    FCard(Modifier.testTag("faceswap_refs")) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(tr("faceswap.refs.title"), Modifier.weight(1f), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
            Text("${vm.references.size} / ${FaceSwapViewModel.MAX_REFERENCES}", style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.testTag("faceswap_refs_count"))
        }
        Text(tr("faceswap.refs.hint"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        if (LocalCompact.current) {
            // A phone: one row that scrolls sideways (30 references would be 8 rows of a grid
            // under the fixed photo), the chosen one kept in view.
            val tile = 72.dp
            val row = rememberLazyListState()
            val chosen = vm.references.indexOfFirst { it.id == vm.selectedId }
            LaunchedEffect(chosen, vm.references.size) { if (chosen >= 0) row.animateScrollToItem(chosen + 1) }
            LazyRow(state = row, horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth().testTag("faceswap_refs_row")) {
                item(key = "add") {
                    Surface(Modifier.size(tile).clip(RoundedCornerShape(8.dp)).clickable(enabled = !vm.busy && vm.consented, onClick = onAdd)
                        .testTag("faceswap_ref_add"), color = MaterialTheme.colorScheme.surfaceContainerHighest) {
                        Box(contentAlignment = Alignment.Center) { Icon(Icons.Outlined.Add, tr("faceswap.refs.add")) }
                    }
                }
                items(vm.references, key = { it.id }) { r -> RefTile(vm, r, tile) }
                items(vm.adding) {
                    Box(Modifier.size(tile).clip(RoundedCornerShape(8.dp)).background(MaterialTheme.colorScheme.surfaceContainerHighest),
                        contentAlignment = Alignment.Center) { CircularProgressIndicator(Modifier.size(24.dp)) }
                }
            }
        } else BoxWithConstraints(Modifier.fillMaxWidth()) {
            val cols = 4
            val gap = 8.dp
            val tile = (maxWidth - gap * (cols - 1)) / cols
            FlowRow(horizontalArrangement = Arrangement.spacedBy(gap), verticalArrangement = Arrangement.spacedBy(gap), maxItemsInEachRow = cols) {
                Surface(Modifier.size(tile).clip(RoundedCornerShape(8.dp)).clickable(enabled = !vm.busy && vm.consented, onClick = onAdd)
                    .testTag("faceswap_ref_add"), color = MaterialTheme.colorScheme.surfaceContainerHighest) {
                    Box(contentAlignment = Alignment.Center) { Icon(Icons.Outlined.Add, tr("faceswap.refs.add")) }
                }
                for (r in vm.references) RefTile(vm, r, tile)
                repeat(vm.adding) {
                    Box(Modifier.size(tile).clip(RoundedCornerShape(8.dp)).background(MaterialTheme.colorScheme.surfaceContainerHighest),
                        contentAlignment = Alignment.Center) { CircularProgressIndicator(Modifier.size(24.dp)) }
                }
            }
        }
        if (vm.references.isNotEmpty()) Text(tr("faceswap.refs.longPress"), style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@OptIn(ExperimentalFoundationApi::class)
@Composable
private fun RefTile(vm: FaceSwapViewModel, r: Reference, tile: androidx.compose.ui.unit.Dp) {
    val platform = LocalPlatform.current
    val thumb: ImageBitmap? = remember(r.photo) { platform.thumbnail(r.photo, 512) }
    val selected = vm.selectedId == r.id
    val primary = MaterialTheme.colorScheme.primary
    Box(Modifier.size(tile).clip(RoundedCornerShape(8.dp))
        .border(if (selected) BorderStroke(2.dp, primary) else BorderStroke(0.dp, Color.Transparent), RoundedCornerShape(8.dp))
        .combinedClickable(enabled = !vm.busy, onClick = { vm.select(r.id) }, onLongClick = { vm.removeReference(r.id) })
        .testTag("faceswap_ref_${r.id}")) {
        if (thumb != null) Canvas(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.surfaceContainerHighest)) {
            // The face, centred: a square around its box (1.6 x its larger side), in the thumbnail's pixels.
            val k = thumb.width.toFloat() / r.width
            val b = r.identity.face.box
            val side = max(b.width, b.height) * 1.6f * k
            val cx = (b.x0 + b.x1) / 2 * k
            val cy = (b.y0 + b.y1) / 2 * k
            val s = side.coerceAtMost(min(thumb.width, thumb.height).toFloat())
            val x0 = (cx - s / 2).coerceIn(0f, thumb.width - s)
            val y0 = (cy - s / 2).coerceIn(0f, thumb.height - s)
            drawImage(thumb, IntOffset(x0.roundToInt(), y0.roundToInt()), IntSize(s.roundToInt(), s.roundToInt()),
                dstSize = IntSize(size.width.roundToInt(), size.height.roundToInt()))
        }
        if (selected) Icon(Icons.Outlined.CheckCircle, null, Modifier.align(Alignment.TopEnd).padding(4.dp).size(18.dp)
            .background(MaterialTheme.colorScheme.surface, RoundedCornerShape(9.dp)), tint = primary)
    }
}

@Composable
private fun OptionsCard(vm: FaceSwapViewModel) {
    FCard(Modifier.testTag("faceswap_options")) {
        Text(tr("faceswap.options"), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(tr("faceswap.autoRun"), style = MaterialTheme.typography.bodyMedium)
                Text(tr("faceswap.autoRun.hint"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
            Switch(vm.autoRun, vm::changeAutoRun, Modifier.testTag("faceswap_autorun"))
        }
        if (vm.faces.isNotEmpty()) Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            TextButton(onClick = { vm.setAllFaces(true) }, enabled = !vm.busy, modifier = Modifier.testTag("faceswap_faces_all")) { Text(tr("faceswap.faces.all")) }
            TextButton(onClick = { vm.setAllFaces(false) }, enabled = !vm.busy, modifier = Modifier.testTag("faceswap_faces_none")) { Text(tr("faceswap.faces.none")) }
        }
    }
}

@Composable
private fun ModelCard(vm: FaceSwapViewModel, onOpenModels: (() -> Unit)?) {
    FCard(Modifier.testTag("faceswap_model")) {
        Text(tr("faceswap.model.title"), style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.SemiBold)
        Text(vm.modelName, style = MaterialTheme.typography.bodyMedium)
        Text(modelStateText(vm), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(tr("faceswap.model.parts"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        val missing = vm.unavailableReason
        when {
            missing != null -> {
                Text(tr("faceswap.model.notInstalled"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
                onOpenModels?.let { TextButton(onClick = it, modifier = Modifier.testTag("faceswap_open_models")) { Text(tr("faceswap.model.openModels")) } }
            }
            vm.modelLoaded -> OutlinedButton(onClick = { vm.unloadModel() }, enabled = !vm.busy, modifier = Modifier.testTag("faceswap_unload")) {
                Text(tr("faceswap.model.unload"))
            }
            else -> Button(onClick = { vm.loadModel() }, enabled = !vm.busy && !vm.modelLoading, modifier = Modifier.testTag("faceswap_load")) {
                Text(tr("faceswap.model.load"))
            }
        }
        Text(tr("faceswap.licence"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

// ---- sheets and dialogs ---------------------------------------------------------------------

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun AddReferenceSheet(vm: FaceSwapViewModel, onDismiss: () -> Unit) {
    val platform = LocalPlatform.current
    ModalBottomSheet(onDismissRequest = onDismiss, modifier = Modifier.exposeTestTags().testTag("faceswap_add_sheet")) {
        Text(tr("faceswap.refs.addTitle"), Modifier.padding(horizontal = 24.dp), style = MaterialTheme.typography.titleMedium)
        Text(tr("faceswap.refs.addHint"), Modifier.padding(horizontal = 24.dp, vertical = 4.dp), style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        SheetRow(Icons.Outlined.PhotoLibrary, tr("faceswap.refs.fromAlbum"), "faceswap_add_album") {
            onDismiss(); platform.pickImagesAsync(true) { vm.addReferences(it) }
        }
        if (platform.canCapture) SheetRow(Icons.Outlined.CameraAlt, tr("faceswap.refs.fromCamera"), "faceswap_add_camera") {
            onDismiss(); platform.capturePhotos { paths, _ -> vm.addReferences(paths) }
        }
        Spacer(Modifier.height(24.dp))
    }
}

@Composable
private fun SheetRow(icon: androidx.compose.ui.graphics.vector.ImageVector, text: String, tag: String, onClick: () -> Unit) {
    Row(Modifier.fillMaxWidth().height(56.dp).clickable(onClick = onClick).padding(horizontal = 24.dp).testTag(tag),
        verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, tint = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.width(16.dp))
        Text(text, style = MaterialTheme.typography.bodyLarge)
    }
}

@Composable
private fun ConsentDialog(vm: FaceSwapViewModel) {
    var checked by remember { mutableStateOf(false) }
    AlertDialog(
        onDismissRequest = {},
        modifier = Modifier.exposeTestTags().testTag("faceswap_consent"),
        title = { Text(tr("faceswap.consent.title")) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                for (k in listOf("agreed", "device", "marked", "illegal", "licence")) Text("• " + tr("faceswap.consent.$k"), style = MaterialTheme.typography.bodyMedium)
                Row(Modifier.clickable { checked = !checked }.testTag("faceswap_consent_check"), verticalAlignment = Alignment.CenterVertically) {
                    Checkbox(checked, { checked = it })
                    Text(tr("faceswap.consent.check"))
                }
            }
        },
        confirmButton = {
            Button(onClick = vm::acceptConsent, enabled = checked, modifier = Modifier.testTag("faceswap_consent_ok")) { Text(tr("faceswap.consent.ok")) }
        },
    )
}
