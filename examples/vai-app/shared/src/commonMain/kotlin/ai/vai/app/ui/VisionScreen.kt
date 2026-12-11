/*=============================================================================
  Written by   (contributor)
  UI           The Vision tab (SAM 3.1). A fixed header: the title on its own
               line, the model chip (tap: the model sheet) in a row below, the
               mode selectors (with "change photo": a sheet), the photo (an
               empty placeholder opens the photo picker or camera; the timing
               chip) and the active mode's tools: Click = + point / − point /
               box with Undo / Clear, Text = the concept with Segment and the
               example boxes
               (+ / − box tool: drag to draw, tap to select, delete / clear;
               disabled where the backend has none). Below it one scrolling
               panel: model card, status, help, candidates, Keep, thresholds
               (slider, ±0.05, a number), the results with toggles and export.
               A phone's photo takes what the header leaves (at most 260 dp).
               On a wide window the photo and tools sit left, the panel right.
               On the photo a tap places a point of the chosen tool, a
               long-press (or a right-click) is always a − point, and with the
               box tool a drag is a box. Back takes back the last box / point.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.i18n.LocalLang
import ai.vai.app.i18n.tr
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.Task
import ai.vai.app.vision.Box as ImgBox
import ai.vai.app.vision.ClickTool
import ai.vai.app.vision.Fit
import ai.vai.app.vision.InputMode
import ai.vai.app.vision.VisionMode
import ai.vai.app.vision.VisionViewModel
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Undo
import androidx.compose.material.icons.outlined.AddPhotoAlternate
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.FileOpen
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Language
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.material.icons.outlined.PhotoLibrary
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.VisibilityOff
import androidx.compose.material.icons.outlined.Visibility
import androidx.compose.material3.Button
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedIconButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.foundation.layout.offset
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.material3.SnackbarResult
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.drawBehind
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.PointerEventPass
import androidx.compose.ui.input.pointer.isSecondaryPressed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/** The − marker's fill (the + marker uses the theme's primary). */
private val NegativeMarker = Color(0xFFA63C00)

@Composable
fun VisionScreen(vm: VisionViewModel, onOpenModels: (() -> Unit)? = null) {
    var photoSheet by remember { mutableStateOf(false) }
    var modelSheet by remember { mutableStateOf(false) }
    // System Back (a sheet and the keyboard close themselves first): the last box (Text) or the
    // last point / box (Click), one per press; with none, a selection goes; then the tab history.
    @OptIn(androidx.compose.ui.ExperimentalComposeUiApi::class)
    androidx.compose.ui.backhandler.BackHandler(enabled = vm.backUndoes || vm.selectedExemplar != null) {
        if (!vm.back()) vm.selectedExemplar = null
    }
    // What can be taken back (↶ / Back, a clear, a delete, a photo closed or replaced): a moment of "… · Undo".
    val snackbar = remember { SnackbarHostState() }
    val notice = vm.notice
    val message = notice?.let { tr("vision.notice.${it.kind}") }
    val action = notice?.let { tr(if (it.kind == "undone" || it.kind == "boxUndone") "vision.notice.redo" else "vision.exemplar.restore") }
    LaunchedEffect(notice) {
        if (notice == null || message == null) return@LaunchedEffect
        snackbar.currentSnackbarData?.dismiss()
        if (snackbar.showSnackbar(message, action, duration = SnackbarDuration.Short) == SnackbarResult.ActionPerformed)
            vm.noticeAction(notice)
    }
    Box(Modifier.fillMaxSize()) {
        VisionContent(vm, onOpenModels, onPhotoSheet = { photoSheet = true }, onModelSheet = { modelSheet = true })
        SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter).padding(16.dp).testTag("vision_snackbar"))
    }
    if (photoSheet) PhotoSheet(vm) { photoSheet = false }
    if (modelSheet) ModelSheet(vm, onOpenModels) { modelSheet = false }
}

@Composable
private fun VisionContent(vm: VisionViewModel, onOpenModels: (() -> Unit)?, onPhotoSheet: () -> Unit, onModelSheet: () -> Unit) {
    if (LocalCompact.current) {
        // A phone: the header (bar, selectors, photo, tools) stays put; only the panel below scrolls.
        // The photo takes what the rest leaves (at most 260 dp), so a large font or the keyboard
        // shrinks it instead of pushing the tools off screen.
        val imeOpen = WindowInsets.ime.getBottom(LocalDensity.current) > 0
        PhoneLayout(
            top = {
                Column {
                    VisionTopBar(vm) { onModelSheet() }
                    Column(Modifier.padding(horizontal = 16.dp).padding(bottom = 8.dp)) { ModeSelectors(vm, compact = true) { onPhotoSheet() } }
                }
            },
            photo = { PhotoArea(vm, Modifier.fillMaxSize().padding(horizontal = 16.dp)) { onPhotoSheet() } },
            tools = {
                Column(Modifier.padding(horizontal = 16.dp).padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    ToolRow(vm, compact = true)
                }
            },
            panel = {
                Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState())
                    .padding(horizontal = 16.dp, vertical = 12.dp).testTag("vision_panel"),
                    verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Panel(vm, onOpenModels, compact = true)
                }
            },
            maxPhoto = if (vm.preview == null && vm.mode == VisionMode.Single) 240.dp else 260.dp,
            minPhoto = if (imeOpen) 120.dp else 160.dp,
            minPanel = if (imeOpen) 0.dp else 120.dp,
            modifier = Modifier.fillMaxSize().imePadding(),
        )
    } else {
        Row(Modifier.fillMaxSize()) {
            Column(Modifier.weight(1f).fillMaxHeight()) {
                VisionTopBar(vm) { onModelSheet() }
                Column(Modifier.weight(1f).padding(start = 16.dp, end = 16.dp, bottom = 16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    ModeSelectors(vm, compact = false) { onPhotoSheet() }
                    PhotoArea(vm, Modifier.fillMaxWidth().weight(1f)) { onPhotoSheet() }
                    ToolRow(vm, compact = false)
                }
            }
            VerticalDivider()
            Column(Modifier.width(380.dp).fillMaxHeight().verticalScroll(rememberScrollState()).padding(16.dp)
                .testTag("vision_panel"), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Panel(vm, onOpenModels, compact = false)
            }
        }
    }
}

/**
 * The phone's column: [top] and [tools] at their own height, [photo] gets what is left after
 * [minPanel] (within [minPhoto]..[maxPhoto]), and [panel] the rest.
 */
@Composable
private fun PhoneLayout(
    top: @Composable () -> Unit, photo: @Composable () -> Unit, tools: @Composable () -> Unit, panel: @Composable () -> Unit,
    maxPhoto: androidx.compose.ui.unit.Dp, minPhoto: androidx.compose.ui.unit.Dp, minPanel: androidx.compose.ui.unit.Dp,
    modifier: Modifier,
) {
    androidx.compose.ui.layout.Layout(contents = listOf(top, photo, tools, panel), modifier = modifier) { (topM, photoM, toolsM, panelM), c ->
        val w = c.maxWidth
        val h = c.maxHeight
        val free = androidx.compose.ui.unit.Constraints(minWidth = w, maxWidth = w, maxHeight = h)
        val tops = topM.map { it.measure(free) }
        val toolsP = toolsM.map { it.measure(free) }
        val fixed = tops.sumOf { it.height } + toolsP.sumOf { it.height }
        val photoH = (h - fixed - minPanel.roundToPx()).coerceIn(minPhoto.roundToPx(), maxPhoto.roundToPx())
        val photos = photoM.map { it.measure(androidx.compose.ui.unit.Constraints.fixed(w, photoH)) }
        val panelH = (h - fixed - photoH).coerceAtLeast(0)
        val panels = panelM.map { it.measure(androidx.compose.ui.unit.Constraints.fixed(w, panelH)) }
        layout(w, h) {
            var y = 0
            for (pl in tops) { pl.place(0, y); y += pl.height }
            for (pl in photos) pl.place(0, y)
            y += photoH
            for (pl in toolsP) { pl.place(0, y); y += pl.height }
            for (pl in panels) pl.place(0, y)
        }
    }
}

/** The Photo Picker (desktop: a file dialog): the picked image opens in the single view. */
internal fun openPickedImage(platform: PlatformUi, vm: VisionViewModel) =
    platform.pickImagesAsync(false) { it.firstOrNull()?.let { p -> vm.openImage(p) } }

/** The camera (Android: CameraX): one shot opens in the single view, several as a batch folder. */
internal fun openCapturedPhotos(platform: PlatformUi, vm: VisionViewModel) =
    platform.capturePhotos { paths, folder ->
        when {
            paths.size == 1 -> { vm.mode = VisionMode.Single; vm.openImage(paths[0]) }
            paths.size > 1 -> vm.openFolder(folder)
        }
    }

// ---- the fixed header ---------------------------------------------------------------------

/** The title on its own line (never squeezed), the language switch; the chips in a row below. */
@Composable
private fun VisionTopBar(vm: VisionViewModel, onModel: () -> Unit) {
    Column(Modifier.fillMaxWidth().padding(start = 16.dp, end = 8.dp, top = 8.dp, bottom = 8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(vm.modelName, Modifier.weight(1f).testTag("vision_title"), style = MaterialTheme.typography.headlineSmall,
                fontWeight = FontWeight.SemiBold, maxLines = 1, softWrap = false)
            LocalLangToggle.current?.let { toggle ->
                IconButton(onClick = toggle, modifier = Modifier.testTag("lang_toggle")) {
                    Icon(Icons.Outlined.Language, tr("lang.toggle"))
                }
            }
        }
        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()), verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            ModelChip(vm, onModel)
            MonitorChip()
        }
    }
}

/** "● 로드됨 · FP16 · 9.8초": the model's state; a tap opens the model sheet. */
@Composable
private fun ModelChip(vm: VisionViewModel, onClick: () -> Unit) {
    val text = when {
        vm.backendUnavailable != null -> tr("vision.chip.notInstalled")
        vm.modelLoading -> tr("vision.model.loading", fixed1s(elapsedSeconds(vm.loadStarted)))
        vm.modelLoaded -> vm.loadMs?.let { tr("vision.model.loadedIn", fixed1s(it / 1000.0)) } ?: tr("vision.model.loaded")
        else -> tr("vision.model.notLoaded")
    }
    val dot = when {
        vm.backendUnavailable != null -> MaterialTheme.colorScheme.error
        vm.modelLoaded && !vm.modelLoading -> Color(0xFF1E8E3E)
        vm.modelLoading -> MaterialTheme.colorScheme.tertiary
        else -> MaterialTheme.colorScheme.outline
    }
    val desc = tr("vision.chip.desc", text)
    Surface(onClick = onClick, shape = RoundedCornerShape(8.dp), color = Color.Transparent,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline),
        modifier = Modifier.height(32.dp).semantics { contentDescription = desc }.testTag("vision_model_chip")) {
        Row(Modifier.padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(8.dp).background(dot, CircleShape))
            Spacer(Modifier.width(6.dp))
            Text(text, style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1, modifier = Modifier.testTag("vision_model_state"))
        }
    }
}

/** Single photo / folder batch, and Text / Click. A phone shows one row at a time. */
@Composable
private fun ModeSelectors(vm: VisionViewModel, compact: Boolean, onChangePhoto: () -> Unit) {
    val showMode = !compact || vm.preview == null || vm.mode == VisionMode.Batch
    val showInput = vm.mode == VisionMode.Single && (!compact || vm.preview != null)
    if (showMode) SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
        VisionMode.entries.forEachIndexed { i, m ->
            SegmentedButton(
                selected = vm.mode == m,
                onClick = { vm.mode = m },
                shape = SegmentedButtonDefaults.itemShape(i, VisionMode.entries.size),
                icon = { if (!compact) SegmentedButtonDefaults.Icon(vm.mode == m) },
                contentPadding = if (compact) PaddingValues(horizontal = 6.dp) else SegmentedButtonDefaults.ContentPadding,
                modifier = Modifier.testTag("vision_mode_${m.name}"),
            ) { Text(tr(if (m == VisionMode.Single) "vision.mode.single" else "vision.mode.batch"), maxLines = 1) }
        }
    }
    if (showInput) Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        SingleChoiceSegmentedButtonRow(Modifier.weight(1f)) {
            InputMode.entries.forEachIndexed { i, m ->
                SegmentedButton(
                    selected = vm.inputMode == m,
                    onClick = { vm.changeInputMode(m) },
                    enabled = m == InputMode.Text || vm.supportsClicks,
                    shape = SegmentedButtonDefaults.itemShape(i, InputMode.entries.size),
                    // A phone: no check mark, so a large font still fits the words.
                    icon = { if (!compact) SegmentedButtonDefaults.Icon(vm.inputMode == m) },
                    contentPadding = if (compact) PaddingValues(horizontal = 6.dp) else SegmentedButtonDefaults.ContentPadding,
                    modifier = Modifier.testTag("vision_input_${m.name}"),
                ) { Text(tr(if (m == InputMode.Text) "vision.input.text" else "vision.input.click"), maxLines = 1) }
            }
        }
        // Off the photo, so a box can be drawn into any corner.
        if (vm.preview != null) FilledTonalIconButton(onClick = onChangePhoto, modifier = Modifier.size(44.dp).testTag("vision_change_photo")) {
            Icon(Icons.Outlined.PhotoLibrary, tr("vision.sheet.change"))
        }
    }
}

@Composable
private fun PhotoArea(vm: VisionViewModel, modifier: Modifier, onSheet: () -> Unit) {
    Box(modifier) {
        when {
            vm.mode == VisionMode.Batch -> BatchPanel(vm)
            vm.preview == null -> EmptyPhoto(vm, Modifier.fillMaxSize(), onSheet)
            else -> OverlayView(vm)
        }
    }
}

/** The tools right under the photo: what a tap does now (Click) or the concept (Text). */
@Composable
private fun ToolRow(vm: VisionViewModel, compact: Boolean, clickBox: Boolean = false) {
    when {
        vm.mode == VisionMode.Batch -> PromptRow(vm, batch = true)
        vm.preview == null -> if (compact) SourceButtons(vm)
        vm.inputMode == InputMode.Click -> if (vm.supportsClicks) ClickToolRow(vm, withBox = clickBox)
            else Text(tr("vision.click.unsupported"), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall)
        else -> {
            PromptRow(vm, batch = false)
            ExemplarRow(vm)
        }
    }
}

/** The empty photo: dashed, tappable (camera: a sheet with Photos / Camera; desktop: the file dialog). */
@Composable
private fun EmptyPhoto(vm: VisionViewModel, modifier: Modifier, onSheet: () -> Unit) {
    val platform = LocalPlatform.current
    val outline = MaterialTheme.colorScheme.outline
    val desc = tr("vision.empty.desc")
    Box(modifier.clip(RoundedCornerShape(16.dp)).background(MaterialTheme.colorScheme.surfaceContainerHigh)
        .drawBehind {
            drawRoundRect(outline, cornerRadius = CornerRadius(16.dp.toPx()),
                style = Stroke(1.5.dp.toPx(), pathEffect = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 4.dp.toPx()))))
        }
        .clickable(enabled = !vm.busy, onClickLabel = desc) { if (platform.canCapture) onSheet() else openPickedImage(platform, vm) }
        .semantics(mergeDescendants = true) { contentDescription = desc }
        .testTag("vision_empty"),
        contentAlignment = Alignment.Center) {
        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Icon(Icons.Outlined.AddPhotoAlternate, null, Modifier.size(36.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            Text(tr("vision.empty.tap"), style = MaterialTheme.typography.titleMedium)
            Text(tr(if (platform.canCapture) "vision.empty.subMobile" else "vision.empty.subDesktop"),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

/** Photos / Camera under the empty photo (a phone). */
@Composable
private fun SourceButtons(vm: VisionViewModel) {
    val platform = LocalPlatform.current
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = { openPickedImage(platform, vm) }, enabled = !vm.busy,
            modifier = Modifier.weight(1f).height(48.dp).testTag("vision_open")) {
            Icon(Icons.Outlined.PhotoLibrary, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp)); Text(tr("vision.source.library"))
        }
        if (platform.canCapture) Button(onClick = { openCapturedPhotos(platform, vm) }, enabled = !vm.busy,
            modifier = Modifier.weight(1f).height(48.dp).testTag("vision_camera")) {
            Icon(Icons.Outlined.PhotoCamera, null, Modifier.size(18.dp)); Spacer(Modifier.width(8.dp)); Text(tr("vision.camera"))
        }
    }
}

/** ＋ 포인트 / − 포인트 / 박스, then Undo and Clear. */
@Composable
private fun ClickToolRow(vm: VisionViewModel, withBox: Boolean = false) {
    val any = vm.points.isNotEmpty() || vm.clickBox != null
    val group = tr("vision.tool.group")
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        SingleChoiceSegmentedButtonRow(Modifier.weight(1f).semantics { contentDescription = group }) {
            // The Vision tab: points only (boxes are drawn in Text mode); the 3D tab adds the box.
            val tools = if (withBox) ClickTool.entries.toList() else listOf(ClickTool.Positive, ClickTool.Negative)
            tools.forEachIndexed { i, t ->
                val on = vm.clickTool == t
                val desc = tr("vision.tool.desc.${t.name}")
                SegmentedButton(
                    selected = on,
                    onClick = { vm.clickTool = t },
                    shape = SegmentedButtonDefaults.itemShape(i, tools.size),
                    icon = {},
                    contentPadding = PaddingValues(horizontal = 4.dp),
                    modifier = Modifier.height(44.dp).semantics { contentDescription = desc }.testTag("vision_tool_${t.name}"),
                ) {
                    Text(tr("vision.tool.${t.name}"), maxLines = 1, style = MaterialTheme.typography.labelLarge,
                        fontWeight = if (on) FontWeight.Bold else FontWeight.Medium)
                }
            }
        }
        FilledTonalIconButton(onClick = { vm.undo() }, enabled = vm.undoDepth > 0, modifier = Modifier.size(44.dp).testTag("vision_click_undo")) {
            Icon(Icons.AutoMirrored.Outlined.Undo, tr("vision.click.undo.desc"))
        }
        FilledTonalIconButton(onClick = { vm.clearClicks() }, enabled = any || vm.kept.isNotEmpty(),
            modifier = Modifier.size(44.dp).testTag("vision_click_clear")) {
            Icon(Icons.Outlined.Close, tr("vision.click.clear.desc"))
        }
        ViewToggle(vm)
    }
}

/** The concept with Segment (Cancel while it runs); batch: Run on folder. */
@Composable
private fun PromptRow(vm: VisionViewModel, batch: Boolean) {
    val platform = LocalPlatform.current
    val nonEnglish = vm.prompt.any { it.code > 127 && it.isLetter() }
    // Single: the text, the example boxes, or both; a batch needs the text.
    val hasPrompt = vm.prompt.isNotBlank() || (!batch && vm.supportsExemplars && vm.exemplars.isNotEmpty())
    val canRun = !vm.busy && hasPrompt && vm.backendUnavailable == null && vm.modelLoaded &&
        (if (batch) vm.batch.isNotEmpty() else vm.image != null)
    // Running closes the keyboard (on a phone it hides the photo and the masks).
    val keyboard = androidx.compose.ui.platform.LocalSoftwareKeyboardController.current
    val focus = androidx.compose.ui.platform.LocalFocusManager.current
    val run = { keyboard?.hide(); focus.clearFocus(); if (batch) vm.runBatch(platform.exportDir()) else vm.run() }
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.Top, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(
            value = vm.prompt,
            onValueChange = { vm.prompt = it },
            label = { Text(tr("vision.prompt"), maxLines = 1) },
            placeholder = { Text(tr("vision.prompt.hint")) },
            singleLine = true,
            isError = nonEnglish,
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
            keyboardActions = KeyboardActions(onSearch = { if (canRun) run() }),
            modifier = Modifier.weight(1f).testTag("vision_prompt"),
            // SAM 3.1's text encoder (CLIP) knows English: say so when the concept is not.
            supportingText = {
                if (nonEnglish) Text(tr("vision.prompt.englishOnly"), modifier = Modifier.testTag("vision_prompt_english"))
                else Text(tr("vision.prompt.support"), maxLines = 1)
            },
        )
        val top = Modifier.padding(top = 8.dp).height(56.dp)
        when {
            batch -> Button(onClick = { run() }, enabled = canRun, modifier = top.testTag("vision_batch_run")) {
                Icon(Icons.Outlined.PlayArrow, null, Modifier.size(18.dp)); Spacer(Modifier.width(4.dp)); Text(tr("vision.batch.run"))
            }
            vm.busy -> OutlinedButton(onClick = { vm.cancel() }, modifier = top.testTag("vision_cancel")) { Text(tr("vision.cancel")) }
            else -> Button(onClick = { run() }, enabled = canRun, modifier = top.testTag("vision_run")) { Text(tr("vision.run")) }
        }
    }
}

/** ＋ 박스 / − 박스 for Text mode in one 44 dp row, then ↶ (the last box) and ✕ (all); disabled where unsupported. */
@Composable
private fun ExemplarRow(vm: VisionViewModel) {
    val ready = vm.supportsExemplars
    Row(Modifier.fillMaxWidth().testTag("vision_exemplar"), verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        SingleChoiceSegmentedButtonRow(Modifier.weight(1f)) {
            listOf(true, false).forEachIndexed { i, pos ->
                val on = vm.exemplarPositive == pos
                SegmentedButton(
                    selected = on,
                    onClick = { vm.exemplarPositive = pos },
                    enabled = ready,
                    shape = SegmentedButtonDefaults.itemShape(i, 2),
                    // − box: orange like its marker, so which box a drag draws is plain.
                    colors = if (pos) SegmentedButtonDefaults.colors() else SegmentedButtonDefaults.colors(
                        activeContainerColor = NegativeMarker.copy(alpha = 0.16f), activeContentColor = NegativeMarker),
                    // No check mark: the fill says which is on, and the label keeps its room at 360 dp.
                    icon = {},
                    contentPadding = PaddingValues(horizontal = 6.dp),
                    modifier = Modifier.height(44.dp).testTag(if (pos) "vision_exemplar_pos" else "vision_exemplar_neg"),
                ) {
                    Text(tr(if (pos) "vision.exemplar.Positive" else "vision.exemplar.Negative"), maxLines = 1,
                        fontWeight = if (on && ready) FontWeight.Bold else FontWeight.Medium)
                }
            }
        }
        FilledTonalIconButton(onClick = { vm.undo() }, enabled = ready && vm.undoDepth > 0,
            modifier = Modifier.size(44.dp).testTag("vision_exemplar_undo")) {
            Icon(Icons.AutoMirrored.Outlined.Undo, tr("vision.exemplar.undo"))
        }
        FilledTonalIconButton(onClick = { vm.clearExemplars() }, enabled = ready && vm.exemplars.isNotEmpty(),
            modifier = Modifier.size(44.dp).testTag("vision_exemplar_clear")) {
            Icon(Icons.Outlined.Close, tr("vision.exemplar.clear"))
        }
        ViewToggle(vm)
    }
}

/** 보기: only the masks on the photo (markers, boxes, labels hidden; taps place nothing). */
@Composable
private fun ViewToggle(vm: VisionViewModel) {
    val desc = tr(if (vm.viewOnly) "vision.view.off" else "vision.view.toggle")
    androidx.compose.material3.FilledTonalIconToggleButton(checked = vm.viewOnly, onCheckedChange = { vm.viewOnly = it },
        modifier = Modifier.size(44.dp).testTag("vision_view_toggle")) {
        Icon(if (vm.viewOnly) Icons.Outlined.VisibilityOff else Icons.Outlined.Visibility, desc)
    }
}

/** Under the tools (Text mode): what the boxes do; the badge while the engine has none. */
@Composable
private fun ExemplarHelp(vm: VisionViewModel) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Text(tr("vision.exemplar.title"), Modifier.weight(1f), style = MaterialTheme.typography.titleSmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        if (!vm.supportsExemplars) Surface(shape = RoundedCornerShape(4.dp), color = MaterialTheme.colorScheme.tertiaryContainer) {
            Text(tr("vision.exemplar.badge"), Modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onTertiaryContainer)
        }
    }
    Text(tr("vision.exemplar.help") + if (vm.supportsExemplars) " " + tr("vision.exemplar.select") else "",
        style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
}

// ---- the photo ----------------------------------------------------------------------------

@Composable
private fun OverlayView(vm: VisionViewModel, onClose: () -> Unit = {}) {
    val preview = vm.preview ?: return
    val shape = RoundedCornerShape(16.dp)
    var viewSize by remember { mutableStateOf(IntSize.Zero) }
    Box(Modifier.fillMaxSize().clip(shape).background(MaterialTheme.colorScheme.surfaceContainerHighest, shape)
        .onSizeChanged { viewSize = it }.testTag("vision_canvas"), contentAlignment = Alignment.Center) {
        val base = remember(preview) { preview.toImageBitmap() }
        val over = vm.overlay
        val overBitmap = remember(over) { over?.let { argbToImageBitmap(it, preview.width, preview.height) } }
        val measurer = rememberTextMeasurer()
        val clickWord = tr("vision.click.obj")
        val exemplarWord = tr("vision.exemplar.word")
        val shown = vm.shown
        val clickMode = vm.inputMode == InputMode.Click && vm.supportsClicks
        val img = vm.image
        val positiveFill = MaterialTheme.colorScheme.primary
        var drag by remember { mutableStateOf<Pair<Offset, Offset>?>(null) }
        val toImage: (Offset, IntSize) -> Offset = { o, sz ->
            val fit = Fit.of(preview.width, preview.height, sz.width.toFloat(), sz.height.toFloat())
            val (px, py) = fit.toImage(o.x, o.y)
            val s = (img?.width ?: preview.width).toFloat() / preview.width
            Offset(px * s, py * s)
        }
        val encoding = vm.stage == "image" || vm.stage == "load"
        // Text mode with exemplars: a drag draws a box of the chosen polarity, a tap selects one.
        val boxMode = vm.inputMode == InputMode.Text && vm.supportsExemplars
        val view = vm.viewOnly
        var peek by remember { mutableStateOf(false) }
        // View mode: no input; holding a finger on the photo shows it without the masks.
        val peekInput = Modifier.testTag("vision_view_canvas").pointerInput("peek", img) {
            awaitEachGesture {
                awaitFirstDown(requireUnconsumed = false).consume()
                peek = true
                do {
                    val ev = awaitPointerEvent()
                    ev.changes.forEach { it.consume() }
                } while (ev.changes.any { it.pressed })
                peek = false
            }
        }
        val pos = vm.points.count { it.positive }
        val posBoxes = vm.exemplars.count { it.positive }
        val canvasDesc = if (boxMode) tr("vision.canvas.boxes", posBoxes, vm.exemplars.size - posBoxes)
            else tr("vision.canvas.desc", pos, vm.points.size - pos)
        // The box tool owns the photo from the first touch (nothing else may take the drag);
        // the rubber band follows the finger; a box under 16 dp is a slip, a tap selects.
        val boxInput = Modifier.testTag("vision_box_canvas").pointerInput("box", img) {
            val slop = viewConfiguration.touchSlop
            val minBox = 16.dp.toPx()
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                down.consume()
                var last = down.position
                var up = false
                while (true) {
                    val ev = awaitPointerEvent(PointerEventPass.Initial)
                    val ch = ev.changes.firstOrNull { it.id == down.id } ?: break
                    last = ch.position
                    ch.consume()
                    if (!ch.pressed) { up = true; break }
                    drag = down.position to last
                }
                drag = null
                if (!up) return@awaitEachGesture
                val w = kotlin.math.abs(last.x - down.position.x)
                val h = kotlin.math.abs(last.y - down.position.y)
                when {
                    w >= minBox && h >= minBox -> {
                        val a = toImage(down.position, size)
                        val b = toImage(last, size)
                        vm.addExemplar(ImgBox(a.x, a.y, b.x, b.y))
                    }
                    (last - down.position).getDistance() <= slop -> {
                        val p = toImage(down.position, size)
                        vm.selectExemplarAt(p.x, p.y)
                    }
                    else -> {}   // a sliver: not a box
                }
            }
        }
        val input = if (img == null || encoding) Modifier else if (view) peekInput else if (boxMode) boxInput else if (!clickMode) Modifier else Modifier.testTag("vision_click_canvas").pointerInput("click", img) {
            val slop = viewConfiguration.touchSlop
            val longMs = viewConfiguration.longPressTimeoutMillis
            val minBox = 16.dp.toPx()
            awaitEachGesture {
                val down = awaitFirstDown(requireUnconsumed = false)
                if (vm.clickTool == ClickTool.Box) {
                    // The box tool: the photo is the drag's from the first touch; the box is the
                    // object's extent for SAM 3.1 (points still refine it).
                    down.consume()
                    var end = down.position
                    var released = false
                    while (true) {
                        val ev = awaitPointerEvent(PointerEventPass.Initial)
                        val ch = ev.changes.firstOrNull { it.id == down.id } ?: break
                        end = ch.position
                        ch.consume()
                        if (!ch.pressed) { released = true; break }
                        drag = down.position to end
                    }
                    drag = null
                    if (released && kotlin.math.abs(end.x - down.position.x) >= minBox && kotlin.math.abs(end.y - down.position.y) >= minBox) {
                        val a = toImage(down.position, size); val b = toImage(end, size)
                        vm.setBox(ImgBox(a.x, a.y, b.x, b.y))
                    }
                    return@awaitEachGesture
                }
                val secondary = currentEvent.buttons.isSecondaryPressed
                var last = down.position
                var dragging = false
                var up = false
                while (true) {
                    val ev = awaitPointerEvent(PointerEventPass.Main)
                    val ch = ev.changes.firstOrNull { it.id == down.id } ?: break
                    last = ch.position
                    if (!dragging && (last - down.position).getDistance() > slop) dragging = true
                    if (dragging) break   // the point tools: a drag places nothing (the Box tool draws)
                    if (!ch.pressed) { up = true; break }
                }
                val held = (currentEvent.changes.firstOrNull()?.uptimeMillis ?: down.uptimeMillis) - down.uptimeMillis
                if (up && !dragging) {
                    val p = toImage(down.position, size)
                    vm.tap(p.x, p.y, negative = secondary || held >= longMs)
                }
            }
        }
        Canvas(Modifier.fillMaxSize().semantics { contentDescription = canvasDesc }.then(input)) {
            val fit = Fit.of(preview.width, preview.height, size.width, size.height)
            val dst = IntSize((preview.width * fit.scale).toInt(), (preview.height * fit.scale).toInt())
            val at = IntOffset(fit.offsetX.toInt(), fit.offsetY.toInt())
            drawImage(if (view && peek) base else overBitmap ?: base, dstOffset = at, dstSize = dst)
            if (view) return@Canvas   // only the masks
            for (s in shown) {
                val b = fit.toView(s.instance.box)
                val c = Color(s.color)
                drawRect(c, Offset(b.x0, b.y0), Size(b.width, b.height), style = Stroke(2.5f))
                val text = VisionViewModel.label(s.instance, clickWord, exemplarWord)
                val layout = measurer.measure(text, TextStyle(fontSize = 12.sp, fontWeight = FontWeight.SemiBold, color = Color.White))
                val ty = (b.y0 - layout.size.height).coerceAtLeast(0f)
                drawRect(c, Offset(b.x0, ty), Size(layout.size.width + 8f, layout.size.height.toFloat()))
                drawText(layout, topLeft = Offset(b.x0 + 4f, ty))
            }
            if (boxMode && img != null) {
                val s = preview.width.toFloat() / img.width
                val dash = PathEffect.dashPathEffect(floatArrayOf(8.dp.toPx(), 5.dp.toPx()))
                vm.exemplars.forEachIndexed { i, e ->
                    val b = fit.toView(ImgBox(e.box.x0 * s, e.box.y0 * s, e.box.x1 * s, e.box.y1 * s))
                    val col = if (e.positive) positiveFill else NegativeMarker
                    val tl = Offset(b.x0, b.y0)
                    val sz = Size(b.width, b.height)
                    drawRect(col.copy(alpha = if (e.positive) 0.18f else 0.14f), tl, sz)
                    if (i == vm.selectedExemplar) drawRect(Color.White, tl, sz, style = Stroke(7.dp.toPx()))
                    drawRect(col, tl, sz, style = Stroke(3.dp.toPx(), pathEffect = if (e.positive) null else dash))
                    marker(tl, e.positive, col)
                }
                drag?.let { (a, b) ->
                    // The rubber band: the box as it will be, its badge at the start corner.
                    val col = if (vm.exemplarPositive) positiveFill else NegativeMarker
                    val tl = Offset(minOf(a.x, b.x), minOf(a.y, b.y))
                    val sz = Size(kotlin.math.abs(b.x - a.x), kotlin.math.abs(b.y - a.y))
                    drawRect(col.copy(alpha = 0.22f), tl, sz)
                    drawRect(Color.White, tl, sz, style = Stroke(5.dp.toPx()))
                    drawRect(col, tl, sz, style = Stroke(3.dp.toPx(), pathEffect = if (vm.exemplarPositive) null else dash))
                    marker(a, vm.exemplarPositive, col)
                }
            }
            if (clickMode && img != null) {
                val s = preview.width.toFloat() / img.width
                vm.clickBox?.let { cb ->
                    val b = fit.toView(ImgBox(cb.x0 * s, cb.y0 * s, cb.x1 * s, cb.y1 * s))
                    drawRect(Color.White, Offset(b.x0, b.y0), Size(b.width, b.height), style = Stroke(4.dp.toPx()))
                    drawRect(positiveFill, Offset(b.x0, b.y0), Size(b.width, b.height), style = Stroke(2.dp.toPx()))
                }
                drag?.let { (a, b) ->
                    drawRect(positiveFill, Offset(minOf(a.x, b.x), minOf(a.y, b.y)),
                        Size(kotlin.math.abs(b.x - a.x), kotlin.math.abs(b.y - a.y)), style = Stroke(2.dp.toPx(),
                            pathEffect = PathEffect.dashPathEffect(floatArrayOf(6.dp.toPx(), 4.dp.toPx()))))
                }
                for (p in vm.points) {
                    val v = fit.toView(ImgBox(p.x * s, p.y * s, p.x * s, p.y * s))
                    marker(Offset(v.x0, v.y0), p.positive, if (p.positive) positiveFill else NegativeMarker)
                }
            }
        }
        // The tapped box: a ✕ on its top-right corner (24 dp to see, 44 dp to hit) deletes it.
        val sel = vm.selectedExemplar?.let { vm.exemplars.getOrNull(it) }
        if (!view && boxMode && img != null && sel != null && viewSize.width > 0) {
            val fit = Fit.of(preview.width, preview.height, viewSize.width.toFloat(), viewSize.height.toFloat())
            val s = preview.width.toFloat() / img.width
            val v = fit.toView(ImgBox(sel.box.x0 * s, sel.box.y0 * s, sel.box.x1 * s, sel.box.y1 * s))
            val half = with(LocalDensity.current) { 22.dp.toPx() }
            val x = (v.x1 - half).coerceIn(0f, (viewSize.width - 2 * half).coerceAtLeast(0f))
            var y = (v.y0 - half).coerceIn(0f, (viewSize.height - 2 * half).coerceAtLeast(0f))
            // Not under the photo's close button (top-right, 48 dp): just below it then.
            val closeZone = with(LocalDensity.current) { 48.dp.toPx() }
            if (x + 2 * half > viewSize.width - closeZone && y < closeZone) y = closeZone
            val i = vm.selectedExemplar!!
            Box(Modifier.align(Alignment.TopStart).offset { IntOffset(x.toInt(), y.toInt()) }.size(44.dp)
                .clickable(onClickLabel = tr("vision.exemplar.delete")) { vm.deleteExemplar(i) }
                .testTag("vision_exemplar_delete"),
                contentAlignment = Alignment.Center) {
                Box(Modifier.size(24.dp).background(MaterialTheme.colorScheme.inverseSurface, CircleShape)
                    .border(1.5.dp, Color.White, CircleShape), contentAlignment = Alignment.Center) {
                    Icon(Icons.Outlined.Close, tr("vision.exemplar.delete"), Modifier.size(16.dp), tint = MaterialTheme.colorScheme.inverseOnSurface)
                }
            }
        }
        // On the photo: which box a drag draws while none is there yet (top-left), the timings (bottom-left).
        if (view) {
            val offDesc = tr("vision.view.off")
            Row(Modifier.align(Alignment.TopStart).padding(8.dp).background(Color(0xB3191C20), RoundedCornerShape(12.dp))
                .clickable(onClickLabel = offDesc) { vm.viewOnly = false }.padding(start = 10.dp, end = 6.dp, top = 4.dp, bottom = 4.dp)
                .testTag("vision_view_chip"), verticalAlignment = Alignment.CenterVertically) {
                Text(tr("vision.view.on"), color = Color.White, style = MaterialTheme.typography.labelMedium)
                Spacer(Modifier.width(4.dp))
                Icon(Icons.Outlined.Close, offDesc, Modifier.size(14.dp), tint = Color.White)
            }
        }
        if (!view && boxMode && img != null && !encoding && vm.exemplars.isEmpty()) {
            Text(tr("vision.exemplar.hint", tr(if (vm.exemplarPositive) "vision.exemplar.Positive" else "vision.exemplar.Negative")),
                color = Color.White, style = MaterialTheme.typography.labelMedium,
                modifier = Modifier.align(Alignment.TopStart).padding(8.dp).background(Color(0xB3191C20), RoundedCornerShape(12.dp))
                    .padding(horizontal = 10.dp, vertical = 4.dp).testTag("vision_exemplar_hint"))
        }
        vm.timings?.takeIf { !view }?.let { t ->
            val parts = listOfNotNull(
                t.imageMs?.let { tr("vision.chip.encode", secs(it)) },
                // Only this mode's own step: no click time under the text prompt before it runs, and back.
                if (clickMode) t.clickMs?.let { tr("vision.chip.click", secs(it)) } else t.promptMs?.let { tr("vision.chip.segment", secs(it)) },
            )
            val full = visionTimingLine(LocalLang.current, t)
            if (parts.isNotEmpty()) Text(parts.joinToString(" · "), color = Color.White, style = MaterialTheme.typography.labelMedium,
                modifier = Modifier.align(Alignment.BottomStart).padding(8.dp).background(Color(0xB3191C20), RoundedCornerShape(12.dp))
                    .padding(horizontal = 10.dp, vertical = 4.dp).semantics { contentDescription = full }.testTag("vision_timings"))
        }
        // Close the photo (as 사진 닫기, with its Undo): 32 dp to see on a dark scrim, 44 dp to hit,
        // 8 dp in from the corner; kept in view mode too. Touches in it are the button's.
        val closeDesc = tr("vision.close")
        Box(Modifier.align(Alignment.TopEnd).padding(2.dp).size(44.dp).clip(CircleShape)
            .clickable(onClickLabel = closeDesc, role = androidx.compose.ui.semantics.Role.Button) { vm.closeImage(); onClose() }
            .semantics { contentDescription = closeDesc }.testTag("vision_photo_close"),
            contentAlignment = Alignment.Center) {
            Box(Modifier.size(32.dp).background(Color.Black.copy(alpha = 0.6f), CircleShape), contentAlignment = Alignment.Center) {
                Icon(Icons.Outlined.Close, null, Modifier.size(20.dp), tint = Color.White)
            }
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

/**
 * A point marker, 28 dp: + is a circle, − a rounded square (not by color alone), each with a
 * white glyph, a white ring and a soft shadow so it reads on any photo. Also the badge for the
 * example boxes' corners once they are on.
 */
private fun DrawScope.marker(c: Offset, positive: Boolean, fill: Color) {
    val half = 14.dp.toPx()
    val ring = 2.5.dp.toPx()
    val shadow = Color.Black.copy(alpha = 0.35f)
    val down = Offset(0f, 1.dp.toPx())
    if (positive) {
        drawCircle(shadow, half + 1.dp.toPx(), c + down)
        drawCircle(Color.White, half, c)
        drawCircle(fill, half - ring, c)
    } else {
        val r = CornerRadius(6.dp.toPx())
        val grow = 1.dp.toPx()
        drawRoundRect(shadow, c - Offset(half + grow, half + grow) + down, Size(2 * (half + grow), 2 * (half + grow)), r)
        drawRoundRect(Color.White, c - Offset(half, half), Size(2 * half, 2 * half), r)
        drawRoundRect(fill, c - Offset(half - ring, half - ring), Size(2 * (half - ring), 2 * (half - ring)), CornerRadius(4.dp.toPx()))
    }
    val a = 6.dp.toPx()
    val w = 2.5.dp.toPx()
    drawLine(Color.White, c - Offset(a, 0f), c + Offset(a, 0f), w, cap = StrokeCap.Round)
    if (positive) drawLine(Color.White, c - Offset(0f, a), c + Offset(0f, a), w, cap = StrokeCap.Round)
}

@Composable
private fun secs(ms: Double) = tr("vision.secs", if (ms < 1000) fixed(ms / 1000, 2) else fixed(ms / 1000, 1))

// ---- sheets ---------------------------------------------------------------------------------

/** Add / change the photo: Photos, Camera, a batch, and (with a photo) Close. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun PhotoSheet(vm: VisionViewModel, onDismiss: () -> Unit) {
    val platform = LocalPlatform.current
    val has = vm.preview != null
    ModalBottomSheet(onDismissRequest = onDismiss, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
        modifier = Modifier.testTag("vision_photo_sheet")) {
        Column(Modifier.fillMaxWidth().navigationBarsPadding().padding(bottom = 16.dp)) {
            Text(tr(if (has) "vision.sheet.change" else "vision.sheet.add"), Modifier.padding(horizontal = 24.dp),
                style = MaterialTheme.typography.headlineSmall)
            if (has) Text(tr("vision.sheet.body"), Modifier.padding(horizontal = 24.dp, vertical = 8.dp),
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
            Spacer(Modifier.height(4.dp))
            SheetItem(Icons.Outlined.PhotoLibrary, tr("vision.sheet.library"), "vision_sheet_library") {
                onDismiss(); openPickedImage(platform, vm)
            }
            if (platform.canCapture) SheetItem(Icons.Outlined.PhotoCamera, tr("vision.sheet.camera"), "vision_sheet_camera") {
                onDismiss(); openCapturedPhotos(platform, vm)
            }
            SheetItem(Icons.Outlined.FolderOpen, tr("vision.sheet.batch"), "vision_sheet_batch") {
                onDismiss(); platform.pickFolderAsync { it?.let { f -> vm.openFolder(f) } }
            }
            if (vm.recent.isNotEmpty()) RecentRow(vm, onDismiss)
            if (has) {
                HorizontalDivider(Modifier.padding(horizontal = 24.dp, vertical = 8.dp))
                SheetItem(Icons.Outlined.DeleteOutline, tr("vision.close"), "vision_close_image", MaterialTheme.colorScheme.error) {
                    onDismiss(); vm.closeImage()
                }
            }
        }
    }
}

/** 최근: the photos left this session (memory only), each with what was on it; a tap brings it back. */
@Composable
private fun RecentRow(vm: VisionViewModel, onDismiss: () -> Unit) {
    HorizontalDivider(Modifier.padding(horizontal = 24.dp, vertical = 8.dp))
    Row(Modifier.padding(horizontal = 24.dp), verticalAlignment = Alignment.CenterVertically) {
        Icon(Icons.Outlined.History, null, Modifier.size(18.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.width(8.dp))
        Text(tr("vision.recent.title"), style = MaterialTheme.typography.titleSmall)
    }
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 20.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        vm.recent.forEachIndexed { i, sess ->
            val thumb = remember(sess.preview) { sess.preview.toImageBitmap() }
            val label = recentLabel(sess)
            Column(Modifier.width(84.dp).clip(RoundedCornerShape(12.dp)).clickable { onDismiss(); vm.openRecent(i) }
                .padding(4.dp).testTag("vision_recent_$i"), horizontalAlignment = Alignment.CenterHorizontally) {
                androidx.compose.foundation.Image(thumb, label, Modifier.size(76.dp).clip(RoundedCornerShape(10.dp)),
                    contentScale = androidx.compose.ui.layout.ContentScale.Crop)
                Spacer(Modifier.height(4.dp))
                Text(label, style = MaterialTheme.typography.labelSmall, maxLines = 1,
                    overflow = androidx.compose.ui.text.style.TextOverflow.Ellipsis)
            }
        }
    }
}

/** "dog · 2개" (Text: the prompt and the instances) or "클릭 3개" (Click: the points). */
@Composable
private fun recentLabel(sess: VisionViewModel.PhotoSession): String {
    val inp = sess.input
    return if (inp.inputMode == InputMode.Click) {
        val n = inp.points.size + inp.kept.size
        if (n == 0) tr("vision.recent.none") else tr("vision.recent.clicks", n)
    } else {
        val r = if (sess.input.inputMode == InputMode.Text) sess.result else sess.stashed
        val what = sess.prompt.ifBlank { if (inp.exemplars.isNotEmpty()) tr("vision.recent.boxes") else "" }
        when {
            what.isBlank() -> tr("vision.recent.none")
            r == null -> what
            else -> tr("vision.recent.found", what, r.instances.size)
        }
    }
}

@Composable
private fun SheetItem(icon: androidx.compose.ui.graphics.vector.ImageVector, text: String, tag: String,
                      color: Color = MaterialTheme.colorScheme.onSurface, onClick: () -> Unit) {
    val iconTint = if (color == MaterialTheme.colorScheme.onSurface) MaterialTheme.colorScheme.onSurfaceVariant else color
    Row(Modifier.fillMaxWidth().height(56.dp).clickable(onClick = onClick).padding(horizontal = 24.dp).testTag(tag),
        verticalAlignment = Alignment.CenterVertically) {
        Icon(icon, null, tint = iconTint)
        Spacer(Modifier.width(16.dp))
        Text(text, style = MaterialTheme.typography.bodyLarge, color = color)
    }
}

/** The model chip's sheet: state, Load / Unload, which model, the Models tab. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ModelSheet(vm: VisionViewModel, onOpenModels: (() -> Unit)?, onDismiss: () -> Unit) {
    ModalBottomSheet(onDismissRequest = onDismiss,
        sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
        modifier = Modifier.testTag("vision_settings_sheet")) {
        Column(Modifier.fillMaxWidth().navigationBarsPadding().padding(horizontal = 24.dp).padding(bottom = 24.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(tr("vision.model.title"), style = MaterialTheme.typography.titleMedium)
            vm.backendUnavailable?.let {
                Text(tr("vision.notInstalled.chip"), style = MaterialTheme.typography.bodyMedium)
            } ?: run {
                ModelStateLine(vm)
                if (vm.modelLoaded) {
                    OutlinedButton(onClick = { vm.unloadModel() }, enabled = !vm.busy && !vm.clicking,
                        modifier = Modifier.testTag("vision_unload")) { Text(tr("vision.model.unload")) }
                    Text(tr("vision.model.unloadNote"), style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                } else {
                    Button(onClick = { vm.loadModel() }, enabled = !vm.busy && !vm.modelLoading,
                        modifier = Modifier.testTag("vision_sheet_load")) { Text(tr("vision.model.load")) }
                }
            }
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
            if (onOpenModels != null) TextButton(onClick = { onDismiss(); onOpenModels() }) { Text(tr("vision.notInstalled.action")) }
        }
    }
}

// ---- the scrolling panel ----------------------------------------------------------------------

@Composable
private fun Panel(vm: VisionViewModel, onOpenModels: (() -> Unit)?, compact: Boolean) {
    val single = vm.mode == VisionMode.Single
    val hasPhoto = vm.preview != null
    if (!compact) WideOpenRow(vm)
    vm.backendUnavailable?.let { reason ->
        // No silent stand-in: without SAM 3.1 the tab says so and points to where it is installed.
        VCard {
            Text(tr("vision.notInstalled.title"), style = MaterialTheme.typography.titleMedium)
            Text(tr("vision.notInstalled.body"), style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag("vision_not_installed"))
            Text(reason, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            if (onOpenModels != null) Button(onClick = onOpenModels, modifier = Modifier.padding(top = 4.dp).testTag("vision_open_models")) {
                Text(tr("vision.notInstalled.action"))
            }
        }
    }
    if (vm.backendIsStub) Badge(tr("vision.stub"), good = false, modifier = Modifier.testTag("vision_stub_badge"))
    if (vm.backendUnavailable == null && (!hasPhoto || !vm.modelLoaded || !single)) ModelCard(vm, onOpenModels)
    StatusRow(vm)
    if (vm.encodeStarted != null) EncodeStages(vm)
    if (vm.image != null && vm.backendUnavailable == null && !vm.modelLoaded && !vm.modelLoading) {
        Text(tr("vision.model.needed"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.tertiary,
            modifier = Modifier.testTag("vision_needs_model"))
    }
    vm.error?.let { Text(tr("common.error", it), color = MaterialTheme.colorScheme.error) }
    if (single && hasPhoto) {
        if (vm.inputMode == InputMode.Click) { if (vm.supportsClicks) ClickDetails(vm) }
        else ExemplarHelp(vm)
    }
    if (hasPhoto || !single) ThresholdsCard(vm, startOpen = !compact)
    if (single && vm.result != null) ResultsCard(vm)
    if (single && !hasPhoto) Text(tr("vision.footer"), Modifier.fillMaxWidth().padding(top = 8.dp), style = MaterialTheme.typography.bodySmall,
        color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = TextAlign.Center)
}

@Composable
private fun VCard(modifier: Modifier = Modifier, content: @Composable ColumnScope.() -> Unit) {
    Surface(modifier.fillMaxWidth(), shape = RoundedCornerShape(12.dp), color = MaterialTheme.colorScheme.surfaceContainer) {
        Column(Modifier.padding(horizontal = 16.dp, vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(4.dp), content = content)
    }
}

/** A wide window: open an image / a folder / the camera, always at hand (and drag and drop). */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun WideOpenRow(vm: VisionViewModel) {
    val platform = LocalPlatform.current
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(onClick = { openPickedImage(platform, vm) }, enabled = !vm.busy, modifier = Modifier.testTag("vision_open")) {
            Icon(Icons.Outlined.FileOpen, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("vision.open"))
        }
        OutlinedButton(onClick = { platform.pickFolderAsync { it?.let { f -> vm.openFolder(f) } } },
            enabled = !vm.busy, modifier = Modifier.testTag("vision_open_folder")) {
            Icon(Icons.Outlined.FolderOpen, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp))
            Text(tr(if (platform.batchFromPhotos) "vision.openPhotos" else "vision.openFolder"))
        }
        if (platform.canCapture) OutlinedButton(onClick = { openCapturedPhotos(platform, vm) }, enabled = !vm.busy,
            modifier = Modifier.testTag("vision_camera")) {
            Icon(Icons.Outlined.PhotoCamera, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("vision.camera"))
        }
    }
}

/** A spinner with the stage while something runs; Cancel where the tool row has none. */
@Composable
private fun StatusRow(vm: VisionViewModel) {
    if (!vm.busy && !vm.clicking) return
    val textRowHasCancel = vm.mode == VisionMode.Single && vm.preview != null && vm.inputMode == InputMode.Text
    Row(verticalAlignment = Alignment.CenterVertically) {
        CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
        vm.stage?.takeIf { it != "image" }?.let {
            Spacer(Modifier.width(8.dp))
            Text(tr("vision.stage.$it"), style = MaterialTheme.typography.bodySmall, modifier = Modifier.testTag("vision_stage"))
        }
        if (vm.busy && vm.mode == VisionMode.Single && !textRowHasCancel) {
            Spacer(Modifier.width(12.dp))
            OutlinedButton(onClick = { vm.cancel() }, modifier = Modifier.testTag("vision_cancel")) { Text(tr("vision.cancel")) }
        }
    }
}

/** Click mode below the tools: help, the inputs so far, the 3 candidates, Keep. */
@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ClickDetails(vm: VisionViewModel) {
    Text(tr("vision.click.help"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    val r = vm.clickResult
    if (r != null) {
        val k = vm.candidate.coerceIn(0, r.iou.size - 1)
        Text(tr("vision.click.status", vm.points.size, if (vm.clickBox != null) tr("vision.click.box") else "",
            fmt2(r.iou[k]), r.millis.toInt()), style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.testTag("vision_click_status"))
    }
    if (vm.kept.isNotEmpty()) Text(tr("vision.click.kept", vm.kept.size), style = MaterialTheme.typography.bodySmall)
    if (r != null && r.iou.size > 1) {
        Text(tr("vision.click.candidates"), style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            r.iou.indices.forEach { k ->
                val on = k == vm.candidate
                FilterChip(selected = on, onClick = { vm.pickCandidate(k) },
                    label = { Text(tr("vision.click.candidate", k + 1, fmt2(r.iou[k]))) },
                    leadingIcon = if (on) { { Icon(Icons.Outlined.Check, null, Modifier.size(18.dp)) } } else null,
                    modifier = Modifier.testTag("vision_candidate_$k"))
            }
        }
    }
    Button(onClick = { vm.keepObject() }, enabled = r != null && !vm.clicking,
        modifier = Modifier.fillMaxWidth().height(48.dp).testTag("vision_click_keep")) { Text(tr("vision.click.keep")) }
}

/** Thresholds, folded to one line with their values; each: − slider + and a number. */
@Composable
private fun ThresholdsCard(vm: VisionViewModel, startOpen: Boolean) {
    var open by remember { mutableStateOf(startOpen) }
    VCard(Modifier.testTag("vision_thresholds")) {
        Row(Modifier.fillMaxWidth().height(44.dp).clickable { open = !open }.testTag("vision_thresholds_toggle"),
            verticalAlignment = Alignment.CenterVertically) {
            Text(tr("vision.thresholds.header", fmt2(vm.confidence), fmt2(vm.maskThreshold)), Modifier.weight(1f),
                style = MaterialTheme.typography.titleSmall)
            Icon(if (open) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore, null)
        }
        if (open) {
            ThresholdRow(tr("vision.conf.label"), tr("vision.conf.hint"), vm.confidence, { vm.changeConfidence(it) }, "vision_confidence")
            Spacer(Modifier.height(8.dp))
            ThresholdRow(tr("vision.mask.label"), tr("vision.mask.hint"), vm.maskThreshold, { vm.changeMaskThreshold(it) }, "vision_mask_threshold")
            Spacer(Modifier.height(4.dp))
            Text(tr("vision.sliders.note"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

private fun step(v: Float, d: Float) = (kotlin.math.round((v + d) * 100f) / 100f).coerceIn(0f, 1f)

@Composable
private fun ThresholdRow(label: String, hint: String, value: Float, onChange: (Float) -> Unit, tag: String) {
    val downDesc = tr("vision.step.down", label)
    val upDesc = tr("vision.step.up", label)
    val sliderDesc = tr("vision.slider.desc", label)
    val valueDesc = tr("vision.value.desc", label)
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Text(label, style = MaterialTheme.typography.labelLarge)
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            OutlinedIconButton(onClick = { onChange(step(value, -0.05f)) },
                modifier = Modifier.size(44.dp).semantics { contentDescription = downDesc }.testTag("${tag}_down")) {
                Text("−", style = MaterialTheme.typography.titleLarge)
            }
            Slider(value, { onChange(it.coerceIn(0f, 1f)) }, valueRange = 0f..1f,
                modifier = Modifier.weight(1f).semantics { contentDescription = sliderDesc }.testTag(tag))
            OutlinedIconButton(onClick = { onChange(step(value, 0.05f)) },
                modifier = Modifier.size(44.dp).semantics { contentDescription = upDesc }.testTag("${tag}_up")) {
                Text("+", style = MaterialTheme.typography.titleLarge)
            }
            NumberField(value, onChange, valueDesc, "${tag}_value")
        }
        Text(hint, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** 0–1 typed in (decimal keyboard); follows the slider and buttons while it is not being edited. */
@Composable
private fun NumberField(value: Float, onChange: (Float) -> Unit, desc: String, tag: String) {
    var text by remember { mutableStateOf(fmt2(value)) }
    var focused by remember { mutableStateOf(false) }
    LaunchedEffect(value, focused) { if (!focused) text = fmt2(value) }
    val shape = RoundedCornerShape(8.dp)
    BasicTextField(
        value = text,
        onValueChange = { t ->
            text = t.filter { it.isDigit() || it == '.' || it == ',' }.take(4)
            text.replace(',', '.').toFloatOrNull()?.let { onChange(it.coerceIn(0f, 1f)) }
        },
        singleLine = true,
        textStyle = MaterialTheme.typography.bodyLarge.copy(color = MaterialTheme.colorScheme.onSurface, textAlign = TextAlign.Center),
        keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal, imeAction = ImeAction.Done),
        cursorBrush = SolidColor(MaterialTheme.colorScheme.primary),
        modifier = Modifier.width(64.dp).height(44.dp).border(1.dp, MaterialTheme.colorScheme.outline, shape)
            .background(MaterialTheme.colorScheme.surface, shape).onFocusChanged { focused = it.isFocused }
            .semantics { contentDescription = desc }.testTag(tag),
        decorationBox = { inner -> Box(contentAlignment = Alignment.Center) { inner() } },
    )
}

/** What was found (Text) or kept (Click): toggles, All / None, export. */
@Composable
private fun ResultsCard(vm: VisionViewModel) {
    val r = vm.result ?: return
    val click = vm.inputMode == InputMode.Click
    val platform = LocalPlatform.current
    VCard(Modifier.testTag("vision_results")) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(if (click) tr("vision.click.results", vm.candidates.size) else tr("vision.instances", vm.shown.size, vm.candidates.size),
                Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
            TextButton(onClick = { vm.showAll(true) }) { Text(tr(if (click) "vision.click.showAll" else "vision.showAll")) }
            TextButton(onClick = { vm.showAll(false) }) { Text(tr(if (click) "vision.click.hideAll" else "vision.hideAll")) }
        }
        if (!click) Text(tr("vision.presence", fmt2(r.presenceScore)), style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        if (vm.candidates.isEmpty()) Text(tr("vision.noneFound"), style = MaterialTheme.typography.bodyMedium)
        for (inst in vm.candidates) {
            val on = inst.id !in vm.hidden
            Row(Modifier.fillMaxWidth().height(44.dp).clickable { vm.toggle(inst.id) }.testTag("vision_instance_${inst.id}"),
                verticalAlignment = Alignment.CenterVertically) {
                Checkbox(on, { vm.toggle(inst.id) })
                Box(Modifier.size(14.dp).background(Color(ai.vai.app.vision.Palette.of(inst.id)), RoundedCornerShape(3.dp)))
                Spacer(Modifier.width(12.dp))
                Text(when (inst.label) {
                    VisionViewModel.CLICK_LABEL -> "#${inst.id} ${tr("vision.click.obj")} ${inst.id}"
                    VisionViewModel.EXEMPLAR_LABEL -> "#${inst.id} ${tr("vision.exemplar.word")}"
                    else -> "#${inst.id} ${inst.label}"
                },
                    Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                Text(if (click) "IoU ${fmt2(inst.score)}" else fmt2(inst.score), style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
        OutlinedButton(onClick = { vm.export(platform.exportDir(), platform::publish) }, enabled = !vm.busy,
            modifier = Modifier.fillMaxWidth().padding(top = 4.dp).testTag("vision_export")) { Text(tr("vision.export")) }
        for (f in vm.lastExport) Text(tr("vision.exported", f), style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.clickable { platform.reveal(f) })
    }
}

@Composable
private fun BatchPanel(vm: VisionViewModel) {
    val platform = LocalPlatform.current
    Column(Modifier.fillMaxSize()) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(vm.batchFolder ?: tr("vision.drop"), Modifier.weight(1f), style = MaterialTheme.typography.titleSmall, maxLines = 2)
            if (vm.busy) OutlinedButton(onClick = { vm.cancelBatch() }, modifier = Modifier.testTag("vision_batch_cancel")) {
                Text(tr("vision.batch.cancel"))
            } else if (LocalCompact.current) OutlinedButton(onClick = { platform.pickFolderAsync { it?.let { f -> vm.openFolder(f) } } },
                modifier = Modifier.testTag("vision_open_folder")) {
                Icon(Icons.Outlined.FolderOpen, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp))
                Text(tr(if (platform.batchFromPhotos) "vision.openPhotos" else "vision.openFolder"))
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

/** The model's state, with Load / Unload and the Models tab (the tab never loads by itself). */
@Composable
private fun ModelCard(vm: VisionViewModel, onOpenModels: (() -> Unit)?, title: String? = null) {
    VCard(Modifier.testTag("vision_model_card")) {
        Text(title ?: tr("vision.model.title"), style = MaterialTheme.typography.titleMedium)
        ModelStateLine(vm)
        if (vm.modelLoading) LinearProgressIndicator(Modifier.fillMaxWidth().padding(vertical = 4.dp))
        else if (!vm.modelLoaded) Text(tr("vision.model.hint"), style = MaterialTheme.typography.bodySmall,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.padding(top = 4.dp)) {
            if (vm.modelLoaded) OutlinedButton(onClick = { vm.unloadModel() }, enabled = !vm.busy && !vm.clicking,
                modifier = Modifier.testTag("vision_card_unload")) { Text(tr("vision.model.unload")) }
            else if (!vm.modelLoading) Button(onClick = { vm.loadModel() }, enabled = !vm.busy, modifier = Modifier.testTag("vision_load")) {
                Text(tr("vision.model.load"))
            }
            if (onOpenModels != null) TextButton(onClick = onOpenModels) { Text(tr("vision.notInstalled.action")) }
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
            CircleShape))
        Spacer(Modifier.width(8.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.testTag("vision_model_line"))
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

/** SAM 3.1 inside the 3D tab: its model line and Load, text or clicks, and the photo with its masks. */
@Composable
internal fun SamPicker(vm: VisionViewModel, photoModifier: Modifier, showModes: Boolean = true, clickBox: Boolean = false,
                       onClose: () -> Unit = {}) {
    // Loaded: one line (the photo needs the room); otherwise the card with Load.
    if (vm.modelLoaded && !vm.modelLoading) Row(verticalAlignment = Alignment.CenterVertically) {
        Text("SAM 3.1", style = MaterialTheme.typography.titleSmall); Spacer(Modifier.width(10.dp))
        Box(Modifier.weight(1f)) { ModelStateLine(vm) }
        TextButton(onClick = { vm.unloadModel() }, enabled = !vm.busy && !vm.clicking,
            modifier = Modifier.testTag("vision_card_unload")) { Text(tr("vision.model.unload")) }
    } else ModelCard(vm, null, title = "SAM 3.1")
    if (vm.modelLoaded && vm.preview != null) {
        if (showModes) Row(verticalAlignment = Alignment.CenterVertically) {
            SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
                InputMode.entries.forEachIndexed { i, m ->
                    SegmentedButton(
                        selected = vm.inputMode == m,
                        onClick = { vm.changeInputMode(m) },
                        enabled = m == InputMode.Text || vm.supportsClicks,
                        shape = SegmentedButtonDefaults.itemShape(i, InputMode.entries.size),
                        modifier = Modifier.testTag("obj3d_sam_input_${m.name}"),
                    ) { Text(tr(if (m == InputMode.Text) "vision.input.text" else "vision.input.click"), maxLines = 1) }
                }
            }
        }
        ToolRow(vm, compact = false, clickBox = clickBox)
        StatusRow(vm)
    }
    Box(photoModifier.testTag("obj3d_sam_photo")) { if (vm.preview != null) OverlayView(vm, onClose) }
}
