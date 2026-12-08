/*=============================================================================
  Written by   (contributor)
  UI           The VLM and LLM tabs (one screen, the view-model's task picks
               the title and whether images can be attached). The conversation
               takes the screen: a slim bar on top (model, status, settings),
               the bubbles, and the composer pinned at the bottom (images,
               text, send / stop). Model, precision, load and sampling live in
               a bottom sheet on a phone and a side panel on a wide window.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.chat.Installed

import ai.vai.app.chat.ChatMessage
import ai.vai.app.chat.ChatViewModel
import ai.vai.app.chat.EngineState
import ai.vai.app.chat.Role
import ai.vai.app.i18n.LocalLang
import ai.vai.app.i18n.tr
import ai.vai.app.model.MemoryBudget
import ai.vai.app.model.Task
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.gestures.scrollBy
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Send
import androidx.compose.material.icons.outlined.AddPhotoAlternate
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.KeyboardArrowDown
import androidx.compose.material.icons.outlined.Language
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.SmallFloatingActionButton
import androidx.compose.material3.Slider
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.material3.VerticalDivider
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.isShiftPressed
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(vm: ChatViewModel, onOpenModels: ((modelId: String) -> Unit)? = null) {
    LaunchedEffect(vm) { vm.refreshInstall() }   // a download in the Models tab may have finished
    androidx.compose.runtime.CompositionLocalProvider(LocalOpenModels provides onOpenModels) { ChatBody(vm) }
}

/** Opens the Models tab on a model (to download it, or download it again). */
private val LocalOpenModels = androidx.compose.runtime.staticCompositionLocalOf<((String) -> Unit)?> { null }

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ChatBody(vm: ChatViewModel) {
    val compact = LocalCompact.current
    Row(Modifier.fillMaxSize()) {
        if (!compact && vm.settingsOpen) {
            // A wide window: the settings stay beside the chat while open.
            Column(Modifier.width(340.dp).fillMaxHeight().verticalScroll(rememberScrollState()).testTag("chat_settings_panel")) {
                Spacer(Modifier.height(8.dp))
                ModelPanel(vm)
                SamplingPanel(vm)
            }
            VerticalDivider()
        }
        Column(Modifier.weight(1f).fillMaxHeight().imePadding()) {
            ChatTopBar(vm, onSettings = { vm.settingsOpen = !vm.settingsOpen })
            HorizontalDivider()
            vm.unavailableReason?.let {
                Text(tr("chat.unavailable", it), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp).testTag("chat_unavailable"))
            }
            Conversation(vm, Modifier.weight(1f))
            Composer(vm)
        }
    }
    if (compact && vm.settingsOpen) {
        // A phone: the settings open as a bottom sheet over the chat.
        ModalBottomSheet(onDismissRequest = { vm.settingsOpen = false }, sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
            modifier = Modifier.testTag("chat_settings_sheet")) {
            Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).navigationBarsPadding().padding(bottom = 16.dp)) {
                ModelPanel(vm)
                SamplingPanel(vm)
            }
        }
    }
}

/** One slim row: which model, whether it is loaded, the settings. */
@Composable
private fun ChatTopBar(vm: ChatViewModel, onSettings: () -> Unit) {
    Row(Modifier.fillMaxWidth().heightIn(min = 56.dp).padding(start = 12.dp, end = 4.dp),
        verticalAlignment = Alignment.CenterVertically) {
        if (!LocalCompact.current) Text(if (vm.task == Task.VLM) "VLM" else "LLM", style = MaterialTheme.typography.titleMedium,
            modifier = Modifier.padding(end = 8.dp))   // on a phone the tab bar already says which
        Row(Modifier.weight(1f), verticalAlignment = Alignment.CenterVertically) {
            AssistChip(
                onClick = onSettings,
                label = { Text(vm.selected.displayName, maxLines = 1, overflow = TextOverflow.Ellipsis) },
                leadingIcon = { Icon(Icons.Outlined.Memory, null, Modifier.size(AssistChipDefaults.IconSize)) },
                modifier = Modifier.weight(1f, fill = false).testTag("chat_model_chip"),
            )
            Spacer(Modifier.width(8.dp))
            StatusDot(vm.engineState)
        }
        MonitorChip()
        LocalLangToggle.current?.let { toggle ->
            IconButton(onClick = toggle, modifier = Modifier.testTag("lang_toggle")) { Icon(Icons.Outlined.Language, tr("lang.toggle")) }
        }
        IconButton(onClick = onSettings, modifier = Modifier.testTag("chat_settings_toggle")) {
            Icon(Icons.Outlined.Settings, tr(if (vm.settingsOpen) "chat.settings.hide" else "chat.settings.show"))
        }
    }
    if (vm.engineState is EngineState.Loading) LinearProgressIndicator(Modifier.fillMaxWidth())
}

@Composable
private fun StatusDot(s: EngineState) {
    val (color, text) = when (s) {
        EngineState.NotLoaded -> MaterialTheme.colorScheme.outline to tr("chat.status.notLoaded")
        is EngineState.Loading -> MaterialTheme.colorScheme.tertiary to tr("chat.status.loading")
        is EngineState.Ready -> Color(0xFF2E9E5B) to tr("chat.status.ready", if (s.fp16) "FP16" else "FP32")
        is EngineState.Failed -> MaterialTheme.colorScheme.error to tr("chat.status.failed")
    }
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.testTag("chat_status")) {
        Box(Modifier.size(8.dp).background(color, CircleShape))
        Spacer(Modifier.width(6.dp))
        Text(text, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1)
    }
}

@Composable
private fun ModelPanel(vm: ChatViewModel) {
    Section(tr("chat.model"), icon = Icons.Outlined.Memory) {
        // The same dropdown as the Models tab, this tab's category only.
        val sel = vm.selected
        ModelDropdown(vm.models, vm.selectedId, { vm.select(it) }, tagPrefix = "chat_model",
            modifier = Modifier.fillMaxWidth(), enabled = !vm.generating,
            supporting = "${sel.licence.name} · ${mib(MemoryBudget.total(sel, true))} FP16 · vAi",
            installNote = { installNote(vm.installed(it)) })
        if (vm.installed(sel) != Installed.Yes) {
            Spacer(Modifier.height(8.dp))
            NotInstalledHint(vm)
        }
        Spacer(Modifier.height(8.dp))
        Text(tr("chat.precision"), style = MaterialTheme.typography.labelLarge)
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(top = 4.dp)) {
            SegmentedButton(vm.fp16, { vm.changeFp16(true) }, SegmentedButtonDefaults.itemShape(0, 2),
                enabled = !vm.generating, modifier = Modifier.testTag("chat_fp16")) { Text(tr("chat.fp16")) }
            SegmentedButton(!vm.fp16, { vm.changeFp16(false) }, SegmentedButtonDefaults.itemShape(1, 2),
                enabled = !vm.generating && vm.selected.supportsFp32, modifier = Modifier.testTag("chat_fp32")) { Text(tr("chat.fp32")) }
        }
        Spacer(Modifier.height(8.dp))
        when (val s = vm.engineState) {
            EngineState.NotLoaded -> Text(tr("chat.notLoaded"), style = MaterialTheme.typography.bodySmall)
            is EngineState.Loading -> {
                Text(tr("chat.loading", tr("chat.stage.${s.stage}")), style = MaterialTheme.typography.bodySmall)
                LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 4.dp))
            }
            is EngineState.Ready -> Badge(tr("chat.ready", s.loadMillis.roundToInt(), if (s.fp16) "FP16" else "FP32"), good = true,
                modifier = Modifier.testTag("chat_ready"))
            is EngineState.Failed -> Text(tr("chat.failed", s.message), color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall)
        }
        Spacer(Modifier.height(8.dp))
        @OptIn(ExperimentalLayoutApi::class)
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            if (vm.engineState is EngineState.Ready) {
                OutlinedButton(onClick = { vm.unload() }, enabled = !vm.generating, modifier = Modifier.testTag("chat_unload")) {
                    Text(tr("chat.unload"))
                }
            } else {
                OutlinedButton(onClick = { vm.load() },
                    enabled = vm.engineState !is EngineState.Loading && !vm.generating && vm.installed(vm.selected) == Installed.Yes,
                    modifier = Modifier.testTag("chat_load")) { Text(tr("chat.load")) }
            }
            OutlinedButton(onClick = { vm.newChat() }, enabled = !vm.generating, modifier = Modifier.testTag("chat_new")) {
                Icon(Icons.Outlined.Refresh, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("chat.newChat"))
            }
        }
    }
}

@Composable
private fun SamplingPanel(vm: ChatViewModel) {
    val p = vm.params
    Section(tr("chat.sampling"), icon = Icons.Outlined.Tune) {
        Text(tr("chat.temperature", fmt2(p.temperature)), style = MaterialTheme.typography.bodyMedium)
        Slider(p.temperature, { vm.params = p.copy(temperature = (it * 20).roundToInt() / 20f) }, valueRange = 0f..2f,
            modifier = Modifier.testTag("chat_temperature"))
        Text(tr("chat.topk", p.topK), style = MaterialTheme.typography.bodyMedium)
        Slider(p.topK.toFloat(), { vm.params = p.copy(topK = it.roundToInt().coerceIn(1, 128)) }, valueRange = 1f..128f,
            modifier = Modifier.testTag("chat_topk"))
        Text(tr("chat.maxTokens", p.maxTokens), style = MaterialTheme.typography.bodyMedium)
        Slider(p.maxTokens.toFloat(), { vm.params = p.copy(maxTokens = (it / 16).roundToInt().coerceAtLeast(1) * 16) },
            valueRange = 16f..2048f, modifier = Modifier.testTag("chat_max_tokens"))
        Text(tr("chat.topp.note"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun Conversation(vm: ChatViewModel, modifier: Modifier) {
    if (vm.messages.isEmpty()) {
        EmptyChat(vm, modifier)
        return
    }
    val list = rememberLazyListState()
    val scope = rememberCoroutineScope()
    // Follow the reply while it streams, until the reader scrolls up; scrolling back down follows again.
    var follow by remember { mutableStateOf(true) }
    val atBottom by remember { derivedStateOf { !list.canScrollForward } }
    LaunchedEffect(list) {
        snapshotFlow { list.isScrollInProgress }.collect { scrolling -> if (!scrolling) follow = !list.canScrollForward }
    }
    val last = vm.messages.lastOrNull()
    LaunchedEffect(vm.messages.size) { follow = true }   // a new turn: back to the bottom
    LaunchedEffect(vm.messages.size, last?.text?.length, last?.stats, follow) {
        if (follow && vm.messages.isNotEmpty()) {
            list.scrollToItem((list.layoutInfo.totalItemsCount - 1).coerceAtLeast(0))
            list.scrollBy(100_000f)
        }
    }
    Box(modifier.fillMaxWidth()) {
        LazyColumn(Modifier.fillMaxSize().testTag("chat_messages"), state = list,
            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 8.dp)) {
            itemsIndexed(vm.messages) { i, m -> Bubble(m, Modifier.testTag("chat_msg_$i")) }
            if (vm.notice == "context_full") item {
                Text(tr("chat.contextFull"), color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(8.dp))
            }
        }
        if (!follow && !atBottom) SmallFloatingActionButton(
            onClick = { follow = true; scope.launch { list.scrollToItem((list.layoutInfo.totalItemsCount - 1).coerceAtLeast(0)); list.scrollBy(100_000f) } },
            modifier = Modifier.align(Alignment.BottomCenter).padding(bottom = 8.dp).testTag("chat_jump"),
        ) { Icon(Icons.Outlined.KeyboardArrowDown, tr("chat.jump")) }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun EmptyChat(vm: ChatViewModel, modifier: Modifier) {
    val vlm = vm.task == Task.VLM
    Column(modifier.fillMaxWidth().padding(24.dp).testTag("chat_empty"), verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally) {
        if (!vm.isLoaded) {
            // Nothing loads by itself: say so, with the load one tap away.
            LoadFirst(vm)
            Spacer(Modifier.height(16.dp))
        }
        Text(tr(if (vlm) "chat.empty.vlm" else "chat.empty"), style = MaterialTheme.typography.bodyLarge,
            color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(12.dp))
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally)) {
            for (k in 1..3) {
                val text = tr("chat.example.${if (vlm) "vlm" else "llm"}.$k")
                SuggestionChip(onClick = { vm.input = text }, label = { Text(text) }, modifier = Modifier.testTag("chat_example_$k"))
            }
        }
    }
}

@Composable
private fun installNote(i: Installed): String? = when (i) {
    Installed.Yes -> null
    Installed.Missing -> tr("chat.notInstalled.short")
    Installed.Partial -> tr("chat.partial.short")
}

/** The selected model's files are not (all) there: say so, with the way to the Models tab. */
@Composable
private fun NotInstalledHint(vm: ChatViewModel) {
    val partial = vm.installed(vm.selected) == Installed.Partial
    Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.testTag("chat_not_installed")) {
        Text(tr(if (partial) "chat.partial" else "chat.notInstalled", vm.selected.displayName),
            color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium,
            textAlign = androidx.compose.ui.text.style.TextAlign.Center)
        LocalOpenModels.current?.let { open ->
            Spacer(Modifier.height(8.dp))
            Button(onClick = { open(vm.selectedId) }, modifier = Modifier.testTag("chat_open_models")) {
                Text(tr(if (partial) "chat.redownload" else "chat.openModels"))
            }
        }
    }
}

/** "Load the model first" with a one-tap Load (or the load's progress / failure). */
@Composable
private fun LoadFirst(vm: ChatViewModel) {
    if (vm.installed(vm.selected) != Installed.Yes) { NotInstalledHint(vm); return }
    Column(horizontalAlignment = Alignment.CenterHorizontally, modifier = Modifier.testTag("chat_load_first")) {
        Text(tr("chat.loadFirst", vm.selected.displayName), style = MaterialTheme.typography.bodyMedium,
            textAlign = androidx.compose.ui.text.style.TextAlign.Center)
        Spacer(Modifier.height(8.dp))
        when (val s = vm.engineState) {
            is EngineState.Loading -> {
                Text(tr("chat.loading", tr("chat.stage.${s.stage}")), style = MaterialTheme.typography.bodySmall)
                LinearProgressIndicator(Modifier.width(200.dp).padding(top = 4.dp))
            }
            else -> {
                if (s is EngineState.Failed) Text(tr("chat.failed", s.message), color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall)
                Button(onClick = { vm.load() }, enabled = !vm.generating, modifier = Modifier.testTag("chat_load_now")) {
                    Text(tr("chat.loadNow", if (vm.fp16) "FP16" else "FP32"))
                }
            }
        }
    }
}

@Composable
private fun Bubble(m: ChatMessage, modifier: Modifier) {
    val user = m.role == Role.User
    var viewing by remember { mutableStateOf<Int?>(null) }
    Column(modifier.fillMaxWidth().padding(vertical = 4.dp), horizontalAlignment = if (user) Alignment.End else Alignment.Start) {
        // At most 86 % of the width; a short message shrinks to its text.
        Box(Modifier.fillMaxWidth(0.86f), contentAlignment = if (user) Alignment.TopEnd else Alignment.TopStart) {
            Surface(
                color = if (user) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceContainerHigh,
                shape = RoundedCornerShape(18.dp, 18.dp, if (user) 4.dp else 18.dp, if (user) 18.dp else 4.dp),
                modifier = Modifier.widthIn(min = 48.dp),
            ) {
                Column(Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                    if (m.images.isNotEmpty()) {
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.padding(bottom = 6.dp).horizontalScroll(rememberScrollState())) {
                            m.images.forEachIndexed { i, path ->
                                NumberedThumb(path, if (m.images.size > 2) 72 else 112, i + 1,
                                    Modifier.clickable { viewing = i }.testTag("chat_thumb_$i"))
                            }
                        }
                    }
                    when {
                        m.streaming && m.text.isEmpty() -> TypingDots()
                        m.text.isNotEmpty() -> SelectionContainer {
                            Text(m.text + if (m.streaming) " ▍" else "", style = MaterialTheme.typography.bodyLarge)
                        }
                    }
                    m.error?.let { Text(tr("common.error", it), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
                }
            }
        }
        m.stats?.let { s ->
            Text(chatTimingLine(LocalLang.current, s), style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.padding(start = 8.dp, top = 2.dp).testTag("chat_stats"))
        }
    }
    viewing?.let { i -> ImageViewer(m.images, i) { viewing = null } }
}

@Composable
private fun TypingDots() {
    val t = rememberInfiniteTransition()
    Row(Modifier.padding(vertical = 6.dp).testTag("chat_typing"), horizontalArrangement = Arrangement.spacedBy(5.dp)) {
        for (k in 0 until 3) {
            val a by t.animateFloat(0.25f, 1f, infiniteRepeatable(tween(600, delayMillis = k * 150), RepeatMode.Reverse))
            Box(Modifier.size(8.dp).alpha(a).background(MaterialTheme.colorScheme.onSurfaceVariant, CircleShape))
        }
    }
}

@Composable
private fun ImageViewer(paths: List<String>, index: Int, onClose: () -> Unit) {
    val platform = LocalPlatform.current
    val path = paths[index]
    val bitmap = remember(path) { platform.thumbnail(path, 1600) }
    Dialog(onDismissRequest = onClose, properties = DialogProperties(usePlatformDefaultWidth = false)) {
        Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = 0.92f)).clickable(onClick = onClose).testTag("chat_image_viewer")) {
            if (bitmap != null) Image(bitmap, path, Modifier.fillMaxSize().padding(16.dp), contentScale = ContentScale.Fit)
            Text(tr("chat.imageN", index + 1, paths.size), color = Color.White, style = MaterialTheme.typography.titleMedium,
                modifier = Modifier.align(Alignment.TopStart).padding(20.dp))
            IconButton(onClick = onClose, modifier = Modifier.align(Alignment.TopEnd).padding(8.dp).testTag("chat_image_close")) {
                Icon(Icons.Outlined.Close, tr("common.close"), tint = Color.White)
            }
        }
    }
}

@Composable
private fun Thumb(path: String, side: Int, modifier: Modifier = Modifier) {
    val platform = LocalPlatform.current
    val bitmap = remember(path, side) { platform.thumbnail(path, side * 2) }
    if (bitmap != null) Image(bitmap, path, modifier.size(side.dp).clip(RoundedCornerShape(10.dp)), contentScale = ContentScale.Crop)
    else Box(modifier.size(side.dp).background(MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape(10.dp)),
        contentAlignment = Alignment.Center) { Text(path.substringAfterLast('/'), style = MaterialTheme.typography.labelSmall) }
}

@Composable
private fun NumberedThumb(path: String, side: Int, n: Int, modifier: Modifier = Modifier) {
    Box(modifier) {
        Thumb(path, side)
        Text("$n", style = MaterialTheme.typography.labelSmall, color = Color.White,
            modifier = Modifier.align(Alignment.BottomStart).padding(4.dp)
                .background(Color.Black.copy(alpha = 0.6f), RoundedCornerShape(6.dp)).padding(horizontal = 5.dp, vertical = 1.dp))
    }
}

@Composable
private fun Composer(vm: ChatViewModel) {
    val platform = LocalPlatform.current
    val vlm = vm.task == Task.VLM
    val max = vm.selected.maxImagesPerTurn
    Surface(color = MaterialTheme.colorScheme.surfaceContainerLow, tonalElevation = 2.dp) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp)) {
            if (vlm && vm.attachments.isNotEmpty()) {
                // In the order they will be sent; each with its own remove button.
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(start = 4.dp, bottom = 6.dp)) {
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.weight(1f).horizontalScroll(rememberScrollState()).testTag("chat_attachments")) {
                        vm.attachments.forEachIndexed { i, path ->
                            Box {
                                NumberedThumb(path, 56, i + 1)
                                Box(Modifier.align(Alignment.TopEnd).size(22.dp).clip(CircleShape)
                                    .background(Color.Black.copy(alpha = 0.6f))
                                    .clickable(enabled = !vm.generating) { vm.removeAttachment(i) }.testTag("chat_remove_$i"),
                                    contentAlignment = Alignment.Center) {
                                    Icon(Icons.Outlined.Close, tr("chat.removeImage", i + 1), Modifier.size(14.dp), tint = Color.White)
                                }
                            }
                        }
                    }
                    Text(tr("chat.attachCount", vm.attachments.size, max), style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(start = 8.dp, end = 4.dp))
                }
            }
            if (vm.messages.isNotEmpty() && !vm.isLoaded) Box(Modifier.fillMaxWidth().padding(bottom = 4.dp),
                contentAlignment = Alignment.Center) { LoadFirst(vm) }
            if (vlm && vm.notice == "attach_limit") Text(tr("chat.attachLimitHit", max), color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall, modifier = Modifier.padding(start = 8.dp, bottom = 4.dp))
            Row(verticalAlignment = Alignment.Bottom) {
                if (vlm) {
                    IconButton(onClick = { platform.pickImagesAsync(max - vm.attachments.size > 1) { vm.attach(it) } },
                        enabled = !vm.generating && vm.canAttachMore, modifier = Modifier.testTag("chat_attach")) {
                        Icon(Icons.Outlined.AddPhotoAlternate, tr("chat.attach"))
                    }
                    if (platform.canCapture) IconButton(onClick = { platform.capturePhotos { paths, _ -> vm.attach(paths) } },
                        enabled = !vm.generating && vm.canAttachMore, modifier = Modifier.testTag("chat_camera")) {
                        Icon(Icons.Outlined.PhotoCamera, tr("chat.camera"))
                    }
                }
                TextField(
                    value = vm.input,
                    onValueChange = { vm.input = it },
                    placeholder = { Text(tr("chat.input.hint")) },
                    modifier = Modifier.weight(1f).padding(horizontal = 4.dp).testTag("chat_input").onPreviewKeyEvent {
                        if (it.type == KeyEventType.KeyDown && it.key == Key.Enter && !it.isShiftPressed) { vm.send(); true } else false
                    },
                    minLines = 1,
                    maxLines = 4,
                    shape = RoundedCornerShape(24.dp),
                    colors = TextFieldDefaults.colors(
                        focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent,
                        disabledIndicatorColor = Color.Transparent,
                    ),
                )
                if (vm.generating) {
                    FilledIconButton(onClick = { vm.stop() }, modifier = Modifier.size(52.dp).testTag("chat_stop"),
                        colors = IconButtonDefaults.filledIconButtonColors(containerColor = MaterialTheme.colorScheme.error)) {
                        Icon(Icons.Outlined.Stop, tr("chat.stop"))
                    }
                } else {
                    FilledIconButton(onClick = { vm.send() }, enabled = vm.input.isNotBlank() || vm.attachments.isNotEmpty(),
                        modifier = Modifier.size(52.dp).testTag("chat_send")) {
                        Icon(Icons.AutoMirrored.Outlined.Send, tr("chat.send"))
                    }
                }
            }
        }
    }
}
