/*=============================================================================
  Written by   (contributor)
  UI           The VLM and LLM tabs (one screen, the view-model's task picks
               the title and whether images can be attached): model, precision
               and sampling on the left, the conversation on the right with
               the streaming reply, its statistics, and the composer (images,
               text, send / stop).
=============================================================================*/

package ai.vai.app.ui

import androidx.compose.runtime.setValue
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.material3.TextButton
import androidx.compose.foundation.layout.heightIn
import ai.vai.app.chat.ChatMessage
import ai.vai.app.chat.ChatViewModel
import ai.vai.app.chat.EngineState
import ai.vai.app.chat.Role
import ai.vai.app.i18n.tr
import ai.vai.app.i18n.LocalLang
import ai.vai.app.model.MemoryBudget
import ai.vai.app.model.Task
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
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
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Send
import androidx.compose.material.icons.outlined.AddPhotoAlternate
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.RadioButton
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.isShiftPressed
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlin.math.roundToInt

@Composable
fun ChatScreen(vm: ChatViewModel) {
    if (LocalCompact.current) {
        // A phone: the model and sampling settings fold away above the conversation.
        var open by remember { mutableStateOf(vm.engineState !is EngineState.Ready) }
        Column(Modifier.fillMaxSize()) {
            ScreenTitle(tr(if (vm.task == Task.VLM) "chat.vlm.title" else "chat.llm.title")) {
                TextButton(onClick = { open = !open }, modifier = Modifier.testTag("chat_settings_toggle")) {
                    Text(tr(if (open) "chat.settings.hide" else "chat.settings.show"))
                }
            }
            if (open) Column(Modifier.fillMaxWidth().heightIn(max = 420.dp).verticalScroll(rememberScrollState())) {
                ModelPanel(vm)
                SamplingPanel(vm)
            }
            Conversation(vm, Modifier.weight(1f))
            Composer(vm)
        }
        return
    }
    Row(Modifier.fillMaxSize()) {
        Column(Modifier.width(340.dp).fillMaxHeight().verticalScroll(rememberScrollState())) {
            ScreenTitle(tr(if (vm.task == Task.VLM) "chat.vlm.title" else "chat.llm.title"))
            ModelPanel(vm)
            SamplingPanel(vm)
        }
        VerticalDivider()
        Column(Modifier.weight(1f).fillMaxHeight()) {
            Conversation(vm, Modifier.weight(1f))
            Composer(vm)
        }
    }
}

@Composable
private fun ModelPanel(vm: ChatViewModel) {
    Section(tr("chat.model"), icon = Icons.Outlined.Memory) {
        // The same dropdown as the Models tab, this tab's category only.
        val sel = vm.selected
        ModelDropdown(vm.models, vm.selectedId, { vm.select(it) }, tagPrefix = "chat_model",
            modifier = Modifier.fillMaxWidth(), enabled = !vm.generating,
            supporting = "${sel.licence.name} · ${mib(MemoryBudget.total(sel, true))} FP16 · vAi")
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
                Text(tr("chat.loading", s.stage), style = MaterialTheme.typography.bodySmall)
                LinearProgressIndicator(Modifier.fillMaxWidth().padding(top = 4.dp))
            }
            is EngineState.Ready -> Badge(tr("chat.ready", s.loadMillis.roundToInt(), if (s.fp16) "FP16" else "FP32"), good = true,
                modifier = Modifier.testTag("chat_ready"))
            is EngineState.Failed -> Text(tr("chat.failed", s.message), color = MaterialTheme.colorScheme.error,
                style = MaterialTheme.typography.bodySmall)
        }
        vm.unavailableReason?.let {
            Spacer(Modifier.height(4.dp))
            Text(tr("chat.unavailable", it), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.testTag("chat_unavailable"))
        }
        Spacer(Modifier.height(8.dp))
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = { vm.load() }, enabled = vm.engineState !is EngineState.Loading && !vm.generating,
                modifier = Modifier.testTag("chat_load")) { Text(tr("chat.load")) }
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
    val list = rememberLazyListState()
    val last = vm.messages.lastOrNull()
    LaunchedEffect(vm.messages.size, last?.text?.length) {
        if (vm.messages.isNotEmpty()) list.scrollToItem(vm.messages.lastIndex)
    }
    if (vm.messages.isEmpty()) {
        Box(modifier.fillMaxWidth(), contentAlignment = Alignment.Center) {
            Text(tr(if (vm.task == Task.VLM) "chat.empty.vlm" else "chat.empty"), style = MaterialTheme.typography.bodyLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
        return
    }
    LazyColumn(modifier.fillMaxWidth().padding(horizontal = 16.dp).testTag("chat_messages"), state = list) {
        itemsIndexed(vm.messages) { i, m -> Bubble(m, Modifier.testTag("chat_msg_$i")) }
        if (vm.notice == "context_full") item {
            Text(tr("chat.contextFull"), color = MaterialTheme.colorScheme.error, modifier = Modifier.padding(8.dp))
        }
    }
}

@Composable
private fun Bubble(m: ChatMessage, modifier: Modifier) {
    val user = m.role == Role.User
    Row(modifier.fillMaxWidth().padding(vertical = 6.dp), horizontalArrangement = if (user) Arrangement.End else Arrangement.Start) {
        Surface(
            color = if (user) MaterialTheme.colorScheme.primaryContainer else MaterialTheme.colorScheme.surfaceContainerHigh,
            shape = RoundedCornerShape(16.dp),
            modifier = Modifier.widthIn(max = 720.dp),
        ) {
            Column(Modifier.padding(12.dp)) {
                Text(tr(if (user) "chat.you" else "chat.model.reply"), style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant)
                if (m.images.isNotEmpty()) Row(horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier.padding(vertical = 4.dp).horizontalScroll(rememberScrollState())) {
                    for (path in m.images) Thumb(path, if (m.images.size > 2) 88 else 120)
                }
                SelectionContainer {
                    Text(m.text + if (m.streaming) " ▍" else "", style = MaterialTheme.typography.bodyLarge)
                }
                m.error?.let { Text(tr("common.error", it), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
                m.stats?.let { s ->
                    Spacer(Modifier.height(4.dp))
                    Text(
                        chatTimingLine(LocalLang.current, s),
                        style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.testTag("chat_stats"),
                    )
                }
            }
        }
    }
}

@Composable
private fun Thumb(path: String, side: Int) {
    val platform = LocalPlatform.current
    val bitmap = remember(path, side) { platform.thumbnail(path, side) }
    if (bitmap != null) Image(bitmap, path, Modifier.size(side.dp).clip(RoundedCornerShape(8.dp)), contentScale = ContentScale.Crop)
    else Box(Modifier.size(side.dp).background(MaterialTheme.colorScheme.surfaceVariant, RoundedCornerShape(8.dp)),
        contentAlignment = Alignment.Center) { Text(path.substringAfterLast('/'), style = MaterialTheme.typography.labelSmall) }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Composer(vm: ChatViewModel) {
    val platform = LocalPlatform.current
    Surface(color = MaterialTheme.colorScheme.surfaceContainerLow) {
        Column(Modifier.fillMaxWidth().padding(12.dp)) {
            if (vm.task == Task.VLM) {
                val max = vm.selected.maxImagesPerTurn
                if (vm.attachments.isNotEmpty()) {
                    // In the order they will be sent; each with its own remove button.
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.horizontalScroll(rememberScrollState()).testTag("chat_attachments")) {
                        vm.attachments.forEachIndexed { i, path ->
                            Box {
                                Thumb(path, 72)
                                IconButton(onClick = { vm.removeAttachment(i) }, enabled = !vm.generating,
                                    modifier = Modifier.size(28.dp).align(Alignment.TopEnd)
                                        .background(MaterialTheme.colorScheme.surface.copy(alpha = 0.8f), RoundedCornerShape(14.dp))
                                        .testTag("chat_remove_$i")) {
                                    Icon(Icons.Outlined.Close, tr("chat.removeImage", i + 1), Modifier.size(16.dp))
                                }
                                Text("${i + 1}", style = MaterialTheme.typography.labelSmall,
                                    modifier = Modifier.align(Alignment.BottomStart)
                                        .background(MaterialTheme.colorScheme.surface.copy(alpha = 0.8f), RoundedCornerShape(4.dp))
                                        .padding(horizontal = 4.dp))
                            }
                        }
                    }
                    Spacer(Modifier.height(8.dp))
                }
                FlowRow(verticalArrangement = Arrangement.spacedBy(4.dp), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilledTonalButton(onClick = { platform.pickImagesAsync(max - vm.attachments.size > 1) { vm.attach(it) } },
                        enabled = !vm.generating && vm.canAttachMore, modifier = Modifier.testTag("chat_attach")) {
                        Icon(Icons.Outlined.AddPhotoAlternate, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("chat.attach"))
                    }
                    if (platform.canCapture) FilledTonalButton(onClick = { platform.capturePhotos { paths, _ -> vm.attach(paths) } },
                        enabled = !vm.generating && vm.canAttachMore, modifier = Modifier.testTag("chat_camera")) {
                        Icon(Icons.Outlined.PhotoCamera, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("chat.camera"))
                    }
                    Text(tr("chat.attachCount", vm.attachments.size, max), style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.align(Alignment.CenterVertically))
                }
                if (vm.notice == "attach_limit") Text(tr("chat.attachLimitHit", max), color = MaterialTheme.colorScheme.error,
                    style = MaterialTheme.typography.bodySmall)
                Spacer(Modifier.height(8.dp))
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    value = vm.input,
                    onValueChange = { vm.input = it },
                    placeholder = { Text(tr("chat.input.hint")) },
                    modifier = Modifier.weight(1f).testTag("chat_input").onPreviewKeyEvent {
                        if (it.type == KeyEventType.KeyDown && it.key == Key.Enter && !it.isShiftPressed) { vm.send(); true } else false
                    },
                    maxLines = 6,
                )
                Spacer(Modifier.width(8.dp))
                if (vm.generating) {
                    Button(onClick = { vm.stop() }, colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
                        modifier = Modifier.testTag("chat_stop")) {
                        Icon(Icons.Outlined.Stop, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("chat.stop"))
                    }
                } else {
                    Button(onClick = { vm.send() }, enabled = vm.input.isNotBlank() || vm.attachments.isNotEmpty(),
                        modifier = Modifier.testTag("chat_send")) {
                        Icon(Icons.AutoMirrored.Outlined.Send, null, Modifier.size(18.dp)); Spacer(Modifier.width(6.dp)); Text(tr("chat.send"))
                    }
                }
            }
        }
    }
}
