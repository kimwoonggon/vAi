/*=============================================================================
  Written by   (contributor)
  UI           The Vision tab (SAM 3, text concept): controls on the left
               (mode, image / folder, concept, run, the two sliders, the
               instance list with toggles, export), the image with its
               overlay on the right: masks blended, boxes and "label score"
               drawn over it. Batch mode shows the folder's rows instead.
               Input: Text (a concept) or Click: on the image a tap is a
               positive point, a long-press (or a right-click) a negative
               one, a drag a box; Undo / Clear / Keep as object, and the 3
               candidates of a single point as thumbnails to pick from.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.i18n.tr
import ai.vai.app.i18n.LocalLang
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.Task
import ai.vai.app.vision.Box as ImgBox
import ai.vai.app.vision.Fit
import ai.vai.app.vision.InputMode
import ai.vai.app.vision.Overlay
import ai.vai.app.vision.PostProcess
import ai.vai.app.vision.ShownInstance
import ai.vai.app.vision.VisionMode
import ai.vai.app.vision.VisionViewModel
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.DeleteSweep
import androidx.compose.material.icons.automirrored.outlined.Undo
import androidx.compose.material.icons.outlined.FileOpen
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Save
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material.icons.outlined.ViewList
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.testTag
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.Image
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.isSecondaryPressed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.graphics.drawscope.Stroke as DrawStroke
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

@Composable
fun VisionScreen(vm: VisionViewModel, onOpenModels: (() -> Unit)? = null) {
    if (LocalCompact.current) {
        // A phone: one column, the image (or the batch list) on top of the controls.
        // The image stays pinned on top (outside the scroll), so a tap never scrolls the overlay away
        // and a drag on the image is a box, not a scroll; only the controls below scroll.
        Column(Modifier.fillMaxSize()) {
            ScreenTitle(tr("vision.title"), trailing = { VisionGear(vm) })
            Box(Modifier.fillMaxWidth().height(if (vm.mode == VisionMode.Batch) 300.dp else 360.dp).padding(horizontal = 12.dp)) {
                if (vm.mode == VisionMode.Batch) BatchPanel(vm) else OverlayView(vm)
            }
            Column(Modifier.fillMaxWidth().weight(1f).verticalScroll(rememberScrollState())) {
                VisionControls(vm, onOpenModels)
            }
        }
        return
    }
    Row(Modifier.fillMaxSize()) {
        Column(Modifier.width(360.dp).fillMaxHeight().verticalScroll(rememberScrollState())) {
            ScreenTitle(tr("vision.title"), trailing = { VisionGear(vm) })
            VisionControls(vm, onOpenModels)
        }
        VerticalDivider()
        Box(Modifier.weight(1f).fillMaxHeight().padding(16.dp)) {
            if (vm.mode == VisionMode.Batch) BatchPanel(vm) else OverlayView(vm)
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun VisionControls(vm: VisionViewModel, onOpenModels: (() -> Unit)?) {
    val platform = LocalPlatform.current
    vm.backendUnavailable?.let { reason ->
        // No silent stand-in: without SAM 3.1 the tab says so and points to where it is installed.
        Section(tr("vision.notInstalled.title"), icon = Icons.Outlined.Tune) {
            Text(tr("vision.notInstalled.body"), style = MaterialTheme.typography.bodyMedium,
                modifier = Modifier.testTag("vision_not_installed"))
            Text(reason, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (onOpenModels != null) {
                Spacer(Modifier.height(8.dp))
                Button(onClick = onOpenModels, modifier = Modifier.testTag("vision_open_models")) { Text(tr("vision.notInstalled.action")) }
            }
        }
    }
    if (vm.backendUnavailable == null) ModelCard(vm)
    Section(tr("vision.prompt"), icon = Icons.Outlined.Tune) {
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            VisionMode.entries.forEachIndexed { i, m ->
                SegmentedButton(
                    selected = vm.mode == m,
                    onClick = { vm.mode = m },
                    shape = SegmentedButtonDefaults.itemShape(i, VisionMode.entries.size),
                    modifier = Modifier.testTag("vision_mode_${m.name}"),
                ) { Text(tr(if (m == VisionMode.Single) "vision.mode.single" else "vision.mode.batch")) }
            }
        }
        Spacer(Modifier.height(12.dp))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { platform.pickImagesAsync(false) { it.firstOrNull()?.let { p -> vm.openImage(p) } } },
                enabled = !vm.busy, modifier = Modifier.testTag("vision_open")) {
                Icon(Icons.Outlined.FileOpen, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("vision.open"))
            }
            OutlinedButton(onClick = { platform.pickFolderAsync { it?.let { f -> vm.openFolder(f) } } },
                enabled = !vm.busy, modifier = Modifier.testTag("vision_open_folder")) {
                Icon(Icons.Outlined.FolderOpen, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp))
                Text(tr(if (platform.batchFromPhotos) "vision.openPhotos" else "vision.openFolder"))
            }
            if (platform.canCapture) OutlinedButton(
                onClick = {
                    platform.capturePhotos { paths, folder ->
                        when {
                            paths.size == 1 -> { vm.mode = VisionMode.Single; vm.openImage(paths[0]) }
                            paths.size > 1 -> vm.openFolder(folder)
                        }
                    }
                },
                enabled = !vm.busy, modifier = Modifier.testTag("vision_camera"),
            ) {
                Icon(Icons.Outlined.PhotoCamera, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("vision.camera"))
            }
        }
        if (vm.mode == VisionMode.Single) {
            Spacer(Modifier.height(12.dp))
            SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
                InputMode.entries.forEachIndexed { i, m ->
                    SegmentedButton(
                        selected = vm.inputMode == m,
                        onClick = { vm.changeInputMode(m) },
                        enabled = m == InputMode.Text || vm.supportsClicks,
                        shape = SegmentedButtonDefaults.itemShape(i, InputMode.entries.size),
                        modifier = Modifier.testTag("vision_input_${m.name}"),
                    ) { Text(tr(if (m == InputMode.Text) "vision.input.text" else "vision.input.click")) }
                }
            }
        }
        if (vm.mode == VisionMode.Single && vm.inputMode == InputMode.Click) {
            ClickPanel(vm)
        } else {
        Spacer(Modifier.height(12.dp))
        OutlinedTextField(
            value = vm.prompt,
            onValueChange = { vm.prompt = it },
            label = { Text(tr("vision.prompt")) },
            placeholder = { Text(tr("vision.prompt.hint")) },
            singleLine = true,
            modifier = Modifier.fillMaxWidth().testTag("vision_prompt"),
            // SAM 3.1's text encoder (CLIP) knows English: say so when the concept is not.
            supportingText = if (vm.prompt.any { it.code > 127 && it.isLetter() }) {
                { Text(tr("vision.prompt.englishOnly"), modifier = Modifier.testTag("vision_prompt_english")) }
            } else null,
        )
        Spacer(Modifier.height(12.dp))
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (vm.mode == VisionMode.Single) {
                Button(onClick = { vm.run() }, enabled = !vm.busy && vm.image != null && vm.prompt.isNotBlank() && vm.backendUnavailable == null && vm.modelLoaded,
                    modifier = Modifier.testTag("vision_run")) {
                    Icon(Icons.Outlined.PlayArrow, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("vision.run"))
                }
            } else {
                Button(onClick = { vm.runBatch(platform.exportDir()) }, enabled = !vm.busy && vm.batch.isNotEmpty() && vm.prompt.isNotBlank() && vm.backendUnavailable == null && vm.modelLoaded,
                    modifier = Modifier.testTag("vision_batch_run")) {
                    Icon(Icons.Outlined.PlayArrow, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("vision.batch.run"))
                }
            }
        }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            if (vm.busy && vm.mode == VisionMode.Single) {
                Spacer(Modifier.width(8.dp))
                OutlinedButton(onClick = { vm.cancel() }, modifier = Modifier.testTag("vision_cancel")) { Text(tr("vision.cancel")) }
            }
            if (vm.busy || vm.clicking) {
                Spacer(Modifier.width(12.dp)); CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
                vm.stage?.takeIf { it != "image" }?.let {
                    Spacer(Modifier.width(8.dp))
                    Text(tr("vision.stage.$it"), style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag("vision_stage"))
                }
            }
        }
        if (vm.encodeStarted != null) EncodeStages(vm, Modifier.padding(top = 8.dp))
        if (vm.image != null && vm.backendUnavailable == null && !vm.modelLoaded && !vm.modelLoading) {
            Text(tr("vision.model.needed"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.tertiary,
                modifier = Modifier.padding(top = 8.dp).testTag("vision_needs_model"))
        }
        Spacer(Modifier.height(8.dp))
        // Which model segments: the same dropdown as the Models tab (Vision only; never the stub).
        val visionModels = ModelCatalog.forTask(Task.VISION).filter { it.pendingReason == null }
        ModelDropdown(visionModels, visionModels.firstOrNull { it.displayName == vm.modelName }?.id ?: visionModels.firstOrNull()?.id,
            onSelect = {}, tagPrefix = "vision_model", modifier = Modifier.fillMaxWidth(),
            valueSuffix = if (vm.backendIsReal) " · FP16 · vAi" else "",
            supporting = when {
                vm.backendIsReal -> tr("vision.model.ready")
                vm.backendIsStub -> null
                else -> tr("vision.notInstalled.chip")
            })
        if (vm.backendIsStub) Badge(tr("vision.stub"), good = false, modifier = Modifier.testTag("vision_stub_badge"))
        vm.timings?.let {
            Text(visionTimingLine(LocalLang.current, it), style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp).testTag("vision_timings"))
        }
        vm.error?.let { Spacer(Modifier.height(8.dp)); Text(tr("common.error", it), color = MaterialTheme.colorScheme.error) }
    }
    Section(tr("vision.thresholds"), icon = Icons.Outlined.Tune) {
        Text(tr("vision.confidence", fmt2(vm.confidence)), style = MaterialTheme.typography.bodyMedium)
        Slider(vm.confidence, { vm.changeConfidence(it) }, valueRange = 0f..1f, modifier = Modifier.testTag("vision_confidence"))
        Text(tr("vision.maskThreshold", fmt2(vm.maskThreshold)), style = MaterialTheme.typography.bodyMedium)
        Slider(vm.maskThreshold, { vm.changeMaskThreshold(it) }, valueRange = 0.05f..0.95f, modifier = Modifier.testTag("vision_mask_threshold"))
        Text(tr("vision.sliders.note"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
    if (vm.mode == VisionMode.Single && vm.result != null) {
        val r = vm.result!!
        Section(tr("vision.instances", vm.shown.size, vm.candidates.size), icon = Icons.Outlined.ViewList, action = {
            Row {
                TextButton(onClick = { vm.showAll(true) }) { Text(tr("vision.showAll")) }
                TextButton(onClick = { vm.showAll(false) }) { Text(tr("vision.hideAll")) }
            }
        }) {
            Text(tr("vision.presence", fmt2(r.presenceScore)), style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (vm.candidates.isEmpty()) Text(tr("vision.noneFound"), style = MaterialTheme.typography.bodyMedium)
            for (inst in vm.candidates) {
                val on = inst.id !in vm.hidden
                Row(Modifier.fillMaxWidth().clickable { vm.toggle(inst.id) }.testTag("vision_instance_${inst.id}"),
                    verticalAlignment = Alignment.CenterVertically) {
                    Checkbox(on, { vm.toggle(inst.id) })
                    Box(Modifier.size(14.dp).background(Color(ai.vai.app.vision.Palette.of(inst.id)), RoundedCornerShape(3.dp)))
                    Spacer(Modifier.width(8.dp))
                    Text(if (inst.label == VisionViewModel.CLICK_LABEL) "#${inst.id} ${tr("vision.click.obj")} ${inst.id}" else "#${inst.id} ${inst.label}", Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                    Text(fmt2(inst.score), style = MaterialTheme.typography.bodyMedium, fontWeight = FontWeight.Medium)
                }
            }
        }
        Section(tr("vision.export"), icon = Icons.Outlined.Save) {
            val platform2 = LocalPlatform.current
            Button(onClick = { vm.export(platform2.exportDir()) }, enabled = !vm.busy, modifier = Modifier.testTag("vision_export")) {
                Icon(Icons.Outlined.Save, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("vision.export"))
            }
            for (f in vm.lastExport) Text(tr("vision.exported", f), style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.clickable { platform2.reveal(f) })
        }
    }
}

/** Click mode's controls: how to click, what is placed, Undo / Clear / Keep, the candidates. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ClickPanel(vm: VisionViewModel) {
    Spacer(Modifier.height(8.dp))
    if (!vm.supportsClicks) {
        Text(tr("vision.click.unsupported"), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
        return
    }
    Text(tr("vision.click.help"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    val r = vm.clickResult
    if (r != null) {
        val k = vm.candidate.coerceIn(0, r.iou.size - 1)
        Text(tr("vision.click.status", vm.points.size, if (vm.clickBox != null) tr("vision.click.box") else "",
            fmt2(r.iou[k]), r.millis.toInt()), style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.testTag("vision_click_status"))
    }
    if (vm.kept.isNotEmpty()) Text(tr("vision.click.kept", vm.kept.size), style = MaterialTheme.typography.bodySmall)
    Spacer(Modifier.height(8.dp))
    val any = vm.points.isNotEmpty() || vm.clickBox != null
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = { vm.undoClick() }, enabled = any, modifier = Modifier.testTag("vision_click_undo")) { Text(tr("vision.click.undo")) }
        OutlinedButton(onClick = { vm.clearClicks() }, enabled = any || vm.kept.isNotEmpty(), modifier = Modifier.testTag("vision_click_clear")) { Text(tr("vision.click.clear")) }
        Button(onClick = { vm.keepObject() }, enabled = r != null && !vm.clicking, modifier = Modifier.testTag("vision_click_keep")) { Text(tr("vision.click.keep")) }
    }
    val preview = vm.preview
    if (r != null && r.iou.size > 1 && preview != null) {
        Spacer(Modifier.height(8.dp))
        Text(tr("vision.click.candidates"), style = MaterialTheme.typography.bodySmall)
        val thumbs = remember(r, preview) {
            val small = VisionViewModel.downscale(preview, 160)
            r.iou.indices.map { k ->
                val m = PostProcess.binarize(r.mask(k), small.width, small.height, 0.5f)
                argbToImageBitmap(Overlay.compose(small, listOf(ShownInstance(
                    ai.vai.app.vision.SegInstance(0, "", r.iou[k], ImgBox(0f, 0f, 0f, 0f), r.mask(k)), m, 0xFF1E88E5.toInt())), stroke = 0),
                    small.width, small.height)
            }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            thumbs.forEachIndexed { k, bmp ->
                val on = k == vm.candidate
                Column(Modifier.weight(1f).border(if (on) 3.dp else 1.dp,
                    if (on) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(6.dp))
                    .clickable { vm.pickCandidate(k) }.padding(4.dp).testTag("vision_candidate_$k"),
                    horizontalAlignment = Alignment.CenterHorizontally) {
                    Image(bmp, null, Modifier.fillMaxWidth().height(70.dp))
                    Text("IoU ${fmt2(r.iou[k])}", style = MaterialTheme.typography.labelSmall)
                }
            }
        }
    }
}

@Composable
private fun OverlayView(vm: VisionViewModel) {
    val preview = vm.preview
    val shape = RoundedCornerShape(12.dp)
    Box(Modifier.fillMaxSize().border(1.dp, MaterialTheme.colorScheme.outlineVariant, shape)
        .background(MaterialTheme.colorScheme.surfaceContainerLowest, shape).testTag("vision_canvas"),
        contentAlignment = Alignment.Center) {
        if (preview == null) {
            Text(tr("vision.drop"), style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
            return@Box
        }
        val base = remember(preview) { preview.toImageBitmap() }
        val over = vm.overlay
        val overBitmap = remember(over) { over?.let { argbToImageBitmap(it, preview.width, preview.height) } }
        val measurer = rememberTextMeasurer()
        val clickWord = tr("vision.click.obj")
        val shown = vm.shown
        val clickMode = vm.inputMode == InputMode.Click && vm.supportsClicks
        val img = vm.image
        var drag by remember { mutableStateOf<Pair<Offset, Offset>?>(null) }
        val toImage: (Offset, androidx.compose.ui.unit.IntSize) -> Offset = { o, sz ->
            val fit = Fit.of(preview.width, preview.height, sz.width.toFloat(), sz.height.toFloat())
            val (px, py) = fit.toImage(o.x, o.y)
            val s = (img?.width ?: preview.width).toFloat() / preview.width
            Offset(px * s, py * s)
        }
        val encoding = vm.stage == "image" || vm.stage == "load"
        val input = if (!clickMode || img == null || encoding) Modifier else Modifier.testTag("vision_click_canvas").pointerInput(img) {
            val slop = viewConfiguration.touchSlop
            val longMs = viewConfiguration.longPressTimeoutMillis
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                val secondary = currentEvent.buttons.isSecondaryPressed
                val t0 = down.uptimeMillis
                var last = down.position
                var dragging = false
                while (true) {
                    val ev = awaitPointerEvent(PointerEventPass.Main)
                    val ch = ev.changes.firstOrNull { it.id == down.id } ?: break
                    last = ch.position
                    if (!dragging && (last - down.position).getDistance() > slop) dragging = true
                    if (dragging) { drag = down.position to last; ch.consume() }
                    if (!ch.pressed) break
                }
                val upMs = currentEvent.changes.firstOrNull()?.uptimeMillis ?: t0
                if (dragging) {
                    drag = null
                    val a = toImage(down.position, size)
                    val b = toImage(last, size)
                    vm.setBox(ImgBox(a.x, a.y, b.x, b.y))
                } else {
                    val p = toImage(down.position, size)
                    vm.addPoint(p.x, p.y, positive = !(secondary || upMs - t0 >= longMs))
                }
            }
        }
        Canvas(Modifier.fillMaxSize().padding(8.dp).then(input)) {
            val fit = Fit.of(preview.width, preview.height, size.width, size.height)
            val dst = IntSize((preview.width * fit.scale).toInt(), (preview.height * fit.scale).toInt())
            val at = IntOffset(fit.offsetX.toInt(), fit.offsetY.toInt())
            drawImage(overBitmap ?: base, dstOffset = at, dstSize = dst)
            for (s in shown) {
                val b = fit.toView(s.instance.box)
                val c = Color(s.color)
                drawRect(c, Offset(b.x0, b.y0), Size(b.width, b.height), style = Stroke(2.5f))
                val text = VisionViewModel.label(s.instance, clickWord)
                val layout = measurer.measure(text, TextStyle(fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = Color.White))
                val ty = (b.y0 - layout.size.height).coerceAtLeast(0f)
                drawRect(c, Offset(b.x0, ty), Size(layout.size.width + 8f, layout.size.height.toFloat()))
                drawText(layout, topLeft = Offset(b.x0 + 4f, ty))
            }
            if (clickMode && img != null) {
                // The inputs: the box (dashed look: two strokes), the points (green +, red -).
                val s = preview.width.toFloat() / img.width
                vm.clickBox?.let { cb ->
                    val b = fit.toView(ImgBox(cb.x0 * s, cb.y0 * s, cb.x1 * s, cb.y1 * s))
                    drawRect(Color.White, Offset(b.x0, b.y0), Size(b.width, b.height), style = DrawStroke(4f))
                    drawRect(Color(0xFFFFB300), Offset(b.x0, b.y0), Size(b.width, b.height), style = DrawStroke(2f))
                }
                drag?.let { (a, b) ->
                    drawRect(Color(0xFFFFB300), Offset(minOf(a.x, b.x), minOf(a.y, b.y)),
                        Size(kotlin.math.abs(b.x - a.x), kotlin.math.abs(b.y - a.y)), style = DrawStroke(2f))
                }
                for (p in vm.points) {
                    val v = fit.toView(ImgBox(p.x * s, p.y * s, p.x * s, p.y * s))
                    val c = Offset(v.x0, v.y0)
                    drawCircle(Color.White, 9f, c)
                    drawCircle(if (p.positive) Color(0xFF2E7D32) else Color(0xFFC62828), 7f, c)
                }
            }
        }
        // On the photo itself: Undo / Clear for clicks (top-left), and X to remove the photo (top-right).
        val chip = Modifier.padding(6.dp).background(Color(0xB3000000), RoundedCornerShape(50))
        if (clickMode && img != null && !encoding) {
            val any = vm.points.isNotEmpty() || vm.clickBox != null
            Row(Modifier.align(Alignment.TopStart).padding(8.dp)) {
                IconButton(onClick = { vm.undoClick() }, enabled = any, modifier = chip.size(40.dp).testTag("vision_overlay_undo")) {
                    Icon(Icons.AutoMirrored.Outlined.Undo, tr("vision.click.undo"), tint = if (any) Color.White else Color.Gray)
                }
                IconButton(onClick = { vm.clearClicks() }, enabled = any || vm.kept.isNotEmpty(), modifier = chip.size(40.dp).testTag("vision_overlay_clear")) {
                    Icon(Icons.Outlined.DeleteSweep, tr("vision.click.clear"), tint = if (any || vm.kept.isNotEmpty()) Color.White else Color.Gray)
                }
            }
        }
        IconButton(onClick = { vm.closeImage() }, modifier = chip.align(Alignment.TopEnd).padding(0.dp).size(40.dp).testTag("vision_close_image")) {
            Icon(Icons.Outlined.Close, tr("vision.close"), tint = Color.White)
        }
        if (encoding) {
            // Taps are not taken while the photo encodes: say so on the photo itself.
            Row(Modifier.align(Alignment.Center).background(Color(0xCC000000), RoundedCornerShape(12.dp))
                .padding(horizontal = 16.dp, vertical = 10.dp).testTag("vision_encoding_banner"),
                verticalAlignment = Alignment.CenterVertically) {
                CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp, color = Color.White)
                Spacer(Modifier.width(10.dp))
                val secs = elapsedSeconds(vm.encodeStarted ?: vm.loadStarted)
                Text(if (vm.stage == "load") tr("vision.model.loading", fixed1s(secs))
                    else tr("vision.encode.banner", tr("vision.encode.${vm.encodeStage ?: "resize"}"), fixed1s(secs)),
                    color = Color.White, style = MaterialTheme.typography.bodyMedium)
            }
        }
    }
}

@Composable
private fun BatchPanel(vm: VisionViewModel) {
    Column(Modifier.fillMaxSize()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(vm.batchFolder ?: tr("vision.drop"), Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
            if (vm.busy) OutlinedButton(onClick = { vm.cancelBatch() }, modifier = Modifier.testTag("vision_batch_cancel")) {
                Text(tr("vision.batch.cancel"))
            }
        }
        if (vm.batch.isNotEmpty()) {
            Spacer(Modifier.height(8.dp))
            LinearProgressIndicator(progress = { vm.batchDone.toFloat() / vm.batch.size }, modifier = Modifier.fillMaxWidth())
            Text(tr("vision.batch.progress", vm.batchDone, vm.batch.size), style = MaterialTheme.typography.bodySmall)
        }
        Spacer(Modifier.height(8.dp))
        LazyColumn(Modifier.fillMaxSize().testTag("vision_batch_list")) {
            itemsIndexed(vm.batch) { i, item ->
                Row(Modifier.fillMaxWidth().padding(vertical = 4.dp), verticalAlignment = Alignment.CenterVertically) {
                    Text(item.path.substringAfterLast('/'), Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                    Badge(tr("vision.batch.state.${item.state}"), good = when (item.state) { "done" -> true; "failed" -> false; else -> null })
                    Spacer(Modifier.width(12.dp))
                    Column(Modifier.width(96.dp)) {
                        if (item.state == "done") {
                            Text(tr("vision.batch.found", item.found), style = MaterialTheme.typography.bodyMedium)
                            item.timings?.let {
                                Text(duration(it.totalMs), style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.testTag("vision_batch_time_$i"))
                            }
                        }
                    }
                    TextButton(onClick = { vm.openBatchItem(i) }, enabled = item.result != null) { Text(tr("vision.batch.open")) }
                }
                item.error?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
            }
        }
    }
}


// ---- the model (loaded on request) and the encode's stages ---------------------------------

/** Seconds since [start], ticking while it is set (0 when it is not). */
@Composable
private fun elapsedSeconds(start: kotlin.time.TimeSource.Monotonic.ValueTimeMark?): Double {
    var secs by remember(start) { mutableStateOf(0.0) }
    LaunchedEffect(start) {
        while (start != null) {
            secs = start.elapsedNow().inWholeMilliseconds / 1000.0
            kotlinx.coroutines.delay(100)
        }
    }
    return secs
}

private fun fixed1s(x: Double) = (kotlin.math.round(x * 10) / 10).toString()

/** The model's state, with Load (the tab never loads by itself). */
@Composable
private fun ModelCard(vm: VisionViewModel) {
    Section(tr("vision.model.title"), icon = Icons.Outlined.Tune) {
        Column(Modifier.testTag("vision_model_card")) {
            ModelStateLine(vm)
            if (!vm.modelLoaded) {
                Spacer(Modifier.height(8.dp))
                if (vm.modelLoading) {
                    LinearProgressIndicator(Modifier.fillMaxWidth())
                } else {
                    Button(onClick = { vm.loadModel() }, enabled = !vm.busy, modifier = Modifier.testTag("vision_load")) {
                        Text(tr("vision.model.load"))
                    }
                    Text(tr("vision.model.hint"), style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
                }
            }
        }
    }
}

@Composable
private fun ModelStateLine(vm: VisionViewModel) {
    val text = when {
        vm.modelLoading -> tr("vision.model.loading", fixed1s(elapsedSeconds(vm.loadStarted))) +
            (if (vm.loadStep == "shaders") " · " + tr("vision.model.shaders") else "")
        vm.modelLoaded -> vm.loadMs?.let { tr("vision.model.loadedIn", fixed1s(it / 1000.0)) } ?: tr("vision.model.loaded")
        else -> tr("vision.model.notLoaded")
    }
    val good = vm.modelLoaded && !vm.modelLoading
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(8.dp).background(
            if (good) Color(0xFF1E8E3E) else if (vm.modelLoading) MaterialTheme.colorScheme.tertiary else MaterialTheme.colorScheme.outline,
            androidx.compose.foundation.shape.CircleShape))
        Spacer(Modifier.width(8.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag("vision_model_state"))
    }
}

/** The encode in steps: resize (CPU), then the ViT and the FPN (one GPU submission), with the seconds so far. */
@Composable
private fun EncodeStages(vm: VisionViewModel, modifier: Modifier = Modifier) {
    val secs = elapsedSeconds(vm.encodeStarted)
    val at = if (vm.encodeStage == "vit_fpn") 1 else 0
    Column(modifier.testTag("vision_encode_stages")) {
        Text(tr("vision.encode.title", fixed1s(secs)), style = MaterialTheme.typography.bodySmall)
        listOf("resize", "vit_fpn").forEachIndexed { i, st ->
            val mark = when { i < at -> "✓"; i == at -> "●"; else -> "○" }
            Text("$mark ${i + 1}/2 " + tr("vision.encode.$st"), style = MaterialTheme.typography.bodySmall,
                color = if (i == at) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.testTag("vision_encode_$st"))
        }
        LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 4.dp))
    }
}

/** The gear: the model's state with Load / Unload (like the chat's sheet). */
@OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
@Composable
private fun VisionGear(vm: VisionViewModel) {
    var open by remember { mutableStateOf(false) }
    IconButton(onClick = { open = true }, modifier = Modifier.testTag("vision_settings_toggle")) {
        Icon(Icons.Outlined.Settings, tr("chat.settings.show"))
    }
    if (!open) return
    androidx.compose.material3.ModalBottomSheet(onDismissRequest = { open = false },
        sheetState = androidx.compose.material3.rememberModalBottomSheetState(skipPartiallyExpanded = true),
        modifier = Modifier.testTag("vision_settings_sheet")) {
        Column(Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 24.dp).padding(bottom = 24.dp)) {
            Text(tr("vision.model.title"), style = MaterialTheme.typography.titleMedium)
            Spacer(Modifier.height(8.dp))
            vm.backendUnavailable?.let {
                Text(tr("vision.notInstalled.chip"), style = MaterialTheme.typography.bodyMedium)
            } ?: run {
                ModelStateLine(vm)
                Spacer(Modifier.height(12.dp))
                if (vm.modelLoaded) {
                    OutlinedButton(onClick = { vm.unloadModel() }, enabled = !vm.busy && !vm.clicking,
                        modifier = Modifier.testTag("vision_unload")) { Text(tr("vision.model.unload")) }
                    Text(tr("vision.model.unloadNote"), style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 4.dp))
                } else {
                    Button(onClick = { vm.loadModel() }, enabled = !vm.busy && !vm.modelLoading,
                        modifier = Modifier.testTag("vision_sheet_load")) { Text(tr("vision.model.load")) }
                }
            }
        }
    }
}
