/*=============================================================================
  Written by   (contributor)
  UI           The voice tab: a slim bar (model, state, settings), the
               transcript (final lines with their time and timings, the line
               being spoken streaming in, lighter), and at the bottom the
               level meter, the VAD indicator and the microphone. Language,
               end-of-sentence silence and the partial interval live in a
               bottom sheet (a side panel on a wide window), like the chat.
=============================================================================*/

package ai.vai.app.ui

import androidx.compose.ui.text.withStyle
import ai.vai.app.asr.AsrLine
import ai.vai.app.asr.AsrUnavailable
import ai.vai.app.asr.AsrViewModel
import ai.vai.app.i18n.LocalLang
import ai.vai.app.i18n.tr
import ai.vai.app.model.ModelCatalog
import androidx.compose.foundation.background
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
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AudioFile
import androidx.compose.material.icons.outlined.Check
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.DeleteSweep
import androidx.compose.material.icons.outlined.GraphicEq
import androidx.compose.material.icons.outlined.Language
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material.icons.outlined.RecordVoiceOver
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.Share
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.VerticalDivider
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.AlertDialog
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.AnnotatedString
import androidx.compose.ui.text.font.FontStyle
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AsrScreen(vm: AsrViewModel, onOpenModels: (modelId: String) -> Unit) {
    val compact = LocalCompact.current
    LaunchedEffect(Unit) { vm.refresh() }
    Row(Modifier.fillMaxSize()) {
        if (!compact && vm.settingsOpen) {
            Column(Modifier.width(340.dp).fillMaxHeight().verticalScroll(rememberScrollState()).testTag("asr_settings_panel")) {
                Spacer(Modifier.height(8.dp)); AsrSettings(vm)
            }
            VerticalDivider()
        }
        Column(Modifier.weight(1f).fillMaxHeight()) {
            AsrTopBar(vm)
            HorizontalDivider()
            if (vm.isStub) Badge(tr("asr.stub"), good = false, modifier = Modifier.padding(start = 16.dp, top = 6.dp).testTag("asr_stub_badge"))
            when (val u = vm.unavailable) {
                null -> vm.asrMissing?.let { AsrMissing(it, onOpenModels) }
                else -> NotInstalled(u, onOpenModels)
            }
            if (vm.permissionDenied) PermissionCard(vm)
            vm.error?.let {
                Text(tr("common.error", it), color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp).testTag("asr_error"))
            }
            Transcript(vm, Modifier.weight(1f))
            Controls(vm)
        }
    }
    if (compact && vm.settingsOpen) {
        ModalBottomSheet(onDismissRequest = { vm.settingsOpen = false },
            sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true), modifier = Modifier.testTag("asr_settings_sheet")) {
            Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).navigationBarsPadding().padding(bottom = 16.dp)) {
                AsrSettings(vm)
            }
        }
    }
}

@Composable
private fun AsrTopBar(vm: AsrViewModel) {
    Row(Modifier.fillMaxWidth().heightIn(min = 56.dp).padding(start = 12.dp, end = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        if (!LocalCompact.current) Text(tr("asr.title"), style = MaterialTheme.typography.titleMedium, modifier = Modifier.padding(end = 8.dp))
        Row(Modifier.weight(1f), verticalAlignment = Alignment.CenterVertically) {
            AssistChip(
                onClick = { vm.settingsOpen = !vm.settingsOpen },
                label = { Text(ModelCatalog.qwen3asr_06b.displayName, maxLines = 1, overflow = TextOverflow.Ellipsis) },
                leadingIcon = { Icon(Icons.Outlined.GraphicEq, null, Modifier.size(AssistChipDefaults.IconSize)) },
                modifier = Modifier.weight(1f, fill = false).testTag("asr_model_chip"),
            )
            Spacer(Modifier.width(8.dp))
            val (color, text) = when {
                vm.unavailable != null -> MaterialTheme.colorScheme.error to tr("asr.notInstalled")
                vm.loading -> MaterialTheme.colorScheme.tertiary to tr("chat.status.loading")
                vm.recording -> Color(0xFFD93025) to clockTime(vm.elapsedS)
                else -> MaterialTheme.colorScheme.outline to tr("asr.lang.${vm.language}")
            }
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.testTag("asr_status")) {
                Box(Modifier.size(8.dp).background(color, CircleShape))
                Spacer(Modifier.width(6.dp))
                Text(text, style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant, maxLines = 1)
            }
        }
        if (!vm.recording) UnloadSlotButton(ai.vai.app.residency.Slot.Asr)
        MonitorChip()
        LocalLangToggle.current?.let { toggle ->
            IconButton(onClick = toggle, modifier = Modifier.testTag("lang_toggle")) { Icon(Icons.Outlined.Language, tr("lang.toggle")) }
        }
        IconButton(onClick = { vm.settingsOpen = !vm.settingsOpen }, modifier = Modifier.testTag("asr_settings_toggle")) {
            Icon(Icons.Outlined.Settings, tr(if (vm.settingsOpen) "chat.settings.hide" else "chat.settings.show"))
        }
    }
    if (vm.loading) LinearProgressIndicator(Modifier.fillMaxWidth())
}

@Composable
private fun NotInstalled(u: AsrUnavailable, onOpenModels: (String) -> Unit) {
    Card(Modifier.fillMaxWidth().padding(12.dp).testTag("asr_not_installed"),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)) {
        Column(Modifier.padding(16.dp)) {
            Text(tr("asr.notInstalled"), style = MaterialTheme.typography.titleMedium, color = MaterialTheme.colorScheme.onErrorContainer)
            Spacer(Modifier.height(4.dp))
            Text(
                when (u) {
                    is AsrUnavailable.ModelsMissing -> tr("asr.notInstalled.models",
                        u.ids.joinToString(", ") { id -> ModelCatalog.byId(id)?.displayName ?: id })
                    AsrUnavailable.EngineMissing -> tr("asr.notInstalled.engine")
                },
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onErrorContainer,
            )
            Spacer(Modifier.height(8.dp))
            Button(onClick = { onOpenModels((u as? AsrUnavailable.ModelsMissing)?.ids?.first() ?: ModelCatalog.sileroVad.id) }, modifier = Modifier.testTag("asr_open_models")) { Text(tr("asr.openModels")) }
        }
    }
}

/** The VAD runs but there is no ASR: segments are shown with their times only. */
@Composable
private fun AsrMissing(u: AsrUnavailable, onOpenModels: (String) -> Unit) {
    Surface(color = MaterialTheme.colorScheme.secondaryContainer, shape = RoundedCornerShape(12.dp),
        modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp).testTag("asr_asr_missing")) {
        Row(Modifier.padding(start = 14.dp, end = 4.dp, top = 6.dp, bottom = 6.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(tr("asr.asrMissing"), style = MaterialTheme.typography.titleSmall)
                Text(
                    when (u) {
                        is AsrUnavailable.ModelsMissing -> tr("asr.asrMissing.models",
                            u.ids.joinToString(", ") { id -> ModelCatalog.byId(id)?.displayName ?: id })
                        AsrUnavailable.EngineMissing -> tr("asr.asrMissing.engine")
                    },
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            if (u is AsrUnavailable.ModelsMissing) androidx.compose.material3.TextButton(onClick = { onOpenModels(u.ids.first()) }, modifier = Modifier.testTag("asr_open_models_asr")) { Text(tr("asr.openModels")) }
        }
    }
}

@Composable
private fun PermissionCard(vm: AsrViewModel) {
    Card(Modifier.fillMaxWidth().padding(12.dp).testTag("asr_permission")) {
        Column(Modifier.padding(16.dp)) {
            Text(tr("asr.permission"), style = MaterialTheme.typography.bodyMedium)
            Spacer(Modifier.height(8.dp))
            Button(onClick = { vm.startMic() }) { Text(tr("asr.permission.retry")) }
        }
    }
}

@Composable
private fun Transcript(vm: AsrViewModel, modifier: Modifier) {
    val list = rememberLazyListState()
    val p = vm.partial
    LaunchedEffect(vm.lines.size, p?.text?.length) {
        val n = vm.lines.size + (if (p != null) 1 else 0)
        if (n > 0) list.scrollToItem(n - 1)
    }
    if (vm.lines.isEmpty() && p == null) {
        if (vm.unavailable != null) { Spacer(modifier); return }
        Box(modifier.fillMaxWidth().padding(32.dp), contentAlignment = Alignment.Center) {
            Text(tr("asr.empty"), style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant,
                modifier = Modifier.testTag("asr_empty"))
        }
        return
    }
    // A speaker chip opens the names dialog (any time, listening too), that speaker's field focused.
    var naming by remember { mutableStateOf<Int?>(null) }
    naming?.let { n -> SpeakerNamesDialog(vm, n) { naming = null } }
    val chip = SpeakerChipInfo(vm.diarization, vm.speakerNames) { naming = it }
    LazyColumn(modifier.fillMaxWidth().testTag("asr_transcript"), state = list, contentPadding = PaddingValues(12.dp)) {
        // Speaker chips only while diarization is on (lines labelled earlier keep their speaker for later).
        items(vm.lines.size) { i -> TranscriptLine(vm.lines[i], chip, Modifier.testTag("asr_line_$i")) }
        // While diarization is on, the open segment's speaker is not known yet: a pending chip.
        if (p != null) item { TranscriptLine(if (vm.diarization && vm.speakerMissing == null && !p.vadOnly) p.copy(speakerPending = true) else p,
            chip, Modifier.testTag("asr_partial")) }
    }
}

@Composable
private fun TranscriptLine(l: AsrLine, chip: SpeakerChipInfo, modifier: Modifier) {
    Row(modifier.fillMaxWidth().padding(vertical = 6.dp)) {
        Text(clockTime(l.startS), style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.width(56.dp).padding(top = 3.dp))
        Column(Modifier.weight(1f)) {
            if (chip.show && (l.speaker != null || l.speakerPending)) SpeakerChip(l, chip)
            if (l.vadOnly) {
                Text(if (l.final) tr("asr.segment", clockTime(l.endS), duration((l.endS - l.startS) * 1000)) else tr("asr.speaking") + "…",
                    style = MaterialTheme.typography.bodyLarge,
                    color = if (l.final) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant,
                    fontStyle = if (l.final) FontStyle.Normal else FontStyle.Italic)
                Text(tr("asr.noText"), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
            } else if (l.final) {
                FinalText(l)
                if (l.language.isNotEmpty()) LanguageChip(l.language)
                l.stats?.let {
                    Text(asrTimingLine(LocalLang.current, it) +
                        (l.meanAgeMs?.let { ms -> " · " + tr("asr.meanAge", duration(ms)) } ?: "") +
                        (l.latencyMs?.let { ms -> " · " + tr("asr.latency", duration(ms)) } ?: ""), style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(top = 2.dp).testTag("asr_stats"))
                }
            } else {
                // Stable text (it will not change) as final text; the tentative rest dimmed and italic.
                val stableColor = MaterialTheme.colorScheme.onSurface
                val tentativeColor = MaterialTheme.colorScheme.onSurfaceVariant
                Text(androidx.compose.ui.text.buildAnnotatedString {
                    if (l.stableText.isNotEmpty())
                        withStyle(androidx.compose.ui.text.SpanStyle(color = stableColor)) { append(l.stableText) }
                    withStyle(androidx.compose.ui.text.SpanStyle(color = tentativeColor, fontStyle = FontStyle.Italic)) {
                        append(if (l.text.isEmpty()) "…" else l.tentativeText)
                        if (l.streaming) append(" ▍")
                    }
                }, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag("asr_partial_text"))
                Text(tr(when { l.finalizing -> "asr.finalizing"; l.streaming || l.stableChars >= 0 -> "asr.partial"; else -> "asr.revising" }), style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.primary)
            }
        }
    }
    HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f))
}

/**
 * A final line. When the final re-check changed text already shown ([AsrLine.revisedFrom]), the
 * changed part (after the common start) is highlighted for a moment.
 */
@Composable
private fun FinalText(l: AsrLine) {
    val from = l.revisedFrom
    var flash by remember(l.segment, l.text) { mutableStateOf(from != null) }
    if (from != null) LaunchedEffect(l.segment, l.text) { kotlinx.coroutines.delay(1500); flash = false }
    val common = if (from == null) l.text.length else l.text.commonPrefixWith(from).length
    val mark = MaterialTheme.colorScheme.tertiaryContainer
    SelectionContainer {
        Text(androidx.compose.ui.text.buildAnnotatedString {
            append(l.text.take(common))
            if (flash) withStyle(androidx.compose.ui.text.SpanStyle(background = mark)) { append(l.text.drop(common)) }
            else append(l.text.drop(common))
        }, style = MaterialTheme.typography.bodyLarge, modifier = Modifier.testTag(if (flash) "asr_final_revised" else "asr_final_text"))
    }
}

/** The colours speakers 1, 2, ... take (then again from the first). */
private val speakerColors = listOf(
    Color(0xFF1E88E5), Color(0xFFE53935), Color(0xFF43A047), Color(0xFF8E24AA),
    Color(0xFFFB8C00), Color(0xFF00897B), Color(0xFF6D4C41), Color(0xFFD81B60),
)

/** The line's speaker (diarization), above its text: "Speaker 2", or "Speaker …" until it is known. */
/** How the lines show speakers: shown at all (diarization on), the names given, a chip tapped. */
private class SpeakerChipInfo(val show: Boolean, val names: Map<Int, String>, val onName: (Int) -> Unit)

/**
 * Names for this session's speakers, one field each ("Speaker N" as the hint; left blank, it stays that).
 * Saved on OK: every line of a named speaker shows the name, copy and share too.
 */
@Composable
private fun SpeakerNamesDialog(vm: AsrViewModel, focus: Int, onDone: () -> Unit) {
    val speakers = remember { vm.knownSpeakers.ifEmpty { listOf(focus) } }
    val edits = remember { mutableStateMapOf<Int, String>().apply { speakers.forEach { put(it, vm.speakerNames[it] ?: "") } } }
    val focusRequester = remember { FocusRequester() }
    LaunchedEffect(Unit) { runCatching { focusRequester.requestFocus() } }
    AlertDialog(
        onDismissRequest = onDone,
        title = { Text(tr("asr.speakers.title")) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Text(tr("asr.speakers.note"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                speakers.forEach { n ->
                    val color = speakerColors[(n - 1) % speakerColors.size]
                    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 8.dp)) {
                        Box(Modifier.size(10.dp).background(color, CircleShape))
                        Spacer(Modifier.width(8.dp))
                        OutlinedTextField(edits[n] ?: "", { edits[n] = it.take(24) }, singleLine = true,
                            label = { Text(tr("asr.speaker", n)) }, placeholder = { Text(tr("asr.speaker", n)) },
                            modifier = Modifier.weight(1f).testTag("asr_speaker_name_$n")
                                .let { if (n == focus) it.focusRequester(focusRequester) else it })
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = { edits.forEach { (n, name) -> vm.nameSpeaker(n, name) }; onDone() },
                modifier = Modifier.testTag("asr_speaker_names_ok")) { Text(tr("common.ok")) }
        },
        dismissButton = { TextButton(onClick = onDone) { Text(tr("common.cancel")) } },
    )
}

@Composable
private fun SpeakerChip(l: AsrLine, chip: SpeakerChipInfo) {
    val n = l.speaker
    val color = if (n == null) MaterialTheme.colorScheme.outline else speakerColors[(n - 1) % speakerColors.size]
    // A line named in an earlier session keeps its name and is not renamed from here.
    val onClick = if (n != null && l.speakerName == null) { { chip.onName(n) } } else null
    Surface(shape = RoundedCornerShape(6.dp), color = color.copy(alpha = if (n == null) 0.12f else 0.18f),
        onClick = onClick ?: {}, enabled = onClick != null,
        modifier = Modifier.padding(bottom = 3.dp).testTag(if (n == null) "asr_speaker_pending" else "asr_speaker_chip")) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(horizontal = 6.dp, vertical = 1.dp)) {
            Box(Modifier.size(8.dp).background(color, CircleShape))
            Text(if (n == null) tr("asr.speaker.pending") else l.nameOf(chip.names) ?: tr("asr.speaker", n),
                style = MaterialTheme.typography.labelMedium, color = if (n == null) MaterialTheme.colorScheme.onSurfaceVariant else color,
                modifier = Modifier.padding(start = 4.dp))
        }
    }
}

/** The language the model heard, small, under the line. */
@Composable
private fun LanguageChip(language: String) {
    val key = when (language.lowercase()) { "korean" -> "asr.lang.ko"; "english" -> "asr.lang.en"; else -> null }
    Surface(shape = RoundedCornerShape(6.dp), color = MaterialTheme.colorScheme.secondaryContainer,
        modifier = Modifier.padding(top = 3.dp).testTag("asr_lang_chip")) {
        Text(key?.let { tr(it) } ?: language, style = MaterialTheme.typography.labelSmall,
            modifier = Modifier.padding(horizontal = 6.dp, vertical = 1.dp))
    }
}

@Composable
private fun Controls(vm: AsrViewModel) {
    val platform = LocalPlatform.current
    val clipboard = LocalClipboardManager.current
    val speakerWord = tr("asr.speaker", "{0}")
    // Copy and share name the speakers only while diarization is on, as the transcript shows them
    // (by the names the user gave, else "Speaker N").
    val speakerName: ((Int) -> String)? = if (vm.diarization) { n -> speakerWord.replace("{0}", n.toString()) } else null
    var copied by remember { mutableStateOf(false) }
    LaunchedEffect(copied) { if (copied) { delay(1500); copied = false } }
    val ready = vm.unavailable == null
    Surface(color = MaterialTheme.colorScheme.surfaceContainerLow, tonalElevation = 2.dp) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp)) {
            // Level and speech: the meter moves with the input, the dot lights while the VAD hears speech.
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(Modifier.size(10.dp).background(
                    if (vm.speaking) Color(0xFF2E9E5B) else MaterialTheme.colorScheme.outlineVariant, CircleShape).testTag("asr_vad_dot"))
                Spacer(Modifier.width(6.dp))
                Column(Modifier.width(200.dp)) {
                    Text(tr(if (vm.speaking) "asr.speaking" else "asr.silence") + " · " + (vm.probability * 100).toInt() + "%",
                        style = MaterialTheme.typography.labelMedium, modifier = Modifier.testTag("asr_vad"))
                    // Debug line: the VAD's backend and its time per 32 ms frame.
                    Text(tr("asr.vad.${vm.vadBackend.name.lowercase()}") +
                        (if (vm.vadFrameMs > 0) " · " + tr("asr.vad.frame", fixed(vm.vadFrameMs, 2)) else "") +
                        (if (vm.lastPassMs > 0) " · " + tr("asr.lastPass", duration(vm.lastPassMs)) else ""),
                        style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1, modifier = Modifier.testTag("asr_vad_ms"))
                }
                LinearProgressIndicator(progress = { if (vm.recording) vm.level else 0f },
                    modifier = Modifier.weight(1f).height(8.dp).testTag("asr_level"), drawStopIndicator = {})
            }
            Spacer(Modifier.height(8.dp))
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = { platform.pickAudioAsync { p -> if (p != null) vm.transcribeFile(p) } },
                    enabled = ready && !vm.recording, modifier = Modifier.testTag("asr_file")) { Icon(Icons.Outlined.AudioFile, tr("asr.file")) }
                IconButton(onClick = { clipboard.setText(AnnotatedString(vm.transcriptText(speakerName))); copied = true },
                    enabled = vm.lines.isNotEmpty(), modifier = Modifier.testTag("asr_copy")) {
                    // Copied: a check for a moment, in place (the row has no room for a word).
                    Icon(if (copied) Icons.Outlined.Check else Icons.Outlined.ContentCopy, tr(if (copied) "asr.copied" else "asr.copy"))
                }
                if (platform.canShare) IconButton(onClick = { platform.share(vm.transcriptText(speakerName)) }, enabled = vm.lines.isNotEmpty(),
                    modifier = Modifier.testTag("asr_share")) { Icon(Icons.Outlined.Share, tr("asr.share")) }
                // Labelled, not an icon alone: it is the one that empties the transcript.
                TextButton(onClick = { vm.clear() }, enabled = vm.lines.isNotEmpty() && !vm.recording,
                    contentPadding = PaddingValues(horizontal = 8.dp), modifier = Modifier.testTag("asr_clear")) {
                    Icon(Icons.Outlined.DeleteSweep, null)
                    Spacer(Modifier.width(4.dp))
                    Text(tr("asr.clear"))
                }
                Spacer(Modifier.weight(1f))
                // Diarization on/off, next to the mic. Without CAM++ installed it opens the settings,
                // whose note says where to get it.
                val diar = vm.diarization && vm.speakerMissing == null
                FilterChip(selected = diar,
                    onClick = { if (vm.speakerMissing != null) vm.settingsOpen = true else vm.diarization = !vm.diarization },
                    label = { Text(tr("asr.diarization.chip")) },
                    leadingIcon = { Icon(if (diar) Icons.Outlined.Check else Icons.Outlined.RecordVoiceOver, null, Modifier.size(18.dp)) },
                    modifier = Modifier.padding(end = 8.dp).testTag("asr_diarization"))
                FilledIconButton(
                    onClick = { vm.toggleMic() }, enabled = (ready && !vm.loading) || vm.transcribing,
                    modifier = Modifier.size(64.dp).testTag("asr_mic"),
                    colors = if (vm.recording || vm.transcribing) IconButtonDefaults.filledIconButtonColors(containerColor = MaterialTheme.colorScheme.error)
                    else IconButtonDefaults.filledIconButtonColors(),
                ) {
                    val stopping = vm.recording || vm.transcribing
                    Icon(if (stopping) Icons.Outlined.Stop else Icons.Outlined.Mic,
                        tr(if (stopping) "asr.mic.stop" else "asr.mic.start"), Modifier.size(30.dp))
                }
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun AsrSettings(vm: AsrViewModel) {
    Section(tr("asr.settings.language"), icon = Icons.Outlined.Language) {
        val langs = listOf("auto", "ko", "en")
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            langs.forEachIndexed { i, l ->
                SegmentedButton(vm.language == l, { vm.language = l }, SegmentedButtonDefaults.itemShape(i, langs.size),
                    modifier = Modifier.testTag("asr_lang_$l")) { Text(tr("asr.lang.$l")) }
            }
        }
    }
    Section(tr("asr.settings.vad"), icon = Icons.Outlined.GraphicEq) {
        // Where each model runs is fixed (VAD on the CPU, ASR on the GPU); only said here.
        Text(tr("asr.settings.engines") + (vm.vadLoadMs?.let { " " + tr("asr.vad.loaded", duration(it)) } ?: ""),
            style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.testTag("asr_engines_note"))
    }
    Section(tr("asr.settings.diarization"), icon = Icons.Outlined.RecordVoiceOver) {
        val missing = vm.speakerMissing
        // The on/off is the chip next to the mic; here what it does and how it runs.
        Text(tr(if (vm.diarization && missing == null) "asr.diarization.on" else "asr.diarization.off"),
            style = MaterialTheme.typography.bodyLarge)
        Text(when (missing) {
            null -> tr("asr.diarization.note") + (if (vm.speakerOnCpu) " " + tr("asr.diarization.cpu") else "") +
                (if (vm.speakerCount > 0) " " + tr("asr.diarization.count", vm.speakerCount) else "")
            is AsrUnavailable.ModelsMissing -> tr("asr.diarization.missing", ModelCatalog.campplus.displayName)
            AsrUnavailable.EngineMissing -> tr("asr.diarization.engine")
        }, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.testTag("asr_diarization_note"))
    }
    Section(tr("asr.settings.silence"), icon = Icons.Outlined.Tune) {
        val opts = listOf(400, 800, 1200)
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth()) {
            opts.forEachIndexed { i, v ->
                SegmentedButton(vm.silenceMs == v, { vm.silenceMs = v }, SegmentedButtonDefaults.itemShape(i, opts.size),
                    enabled = !vm.recording, modifier = Modifier.testTag("asr_silence_$v")) { Text("$v ms") }
            }
        }
        Spacer(Modifier.height(12.dp))
        Text(tr("asr.settings.interval"), style = MaterialTheme.typography.labelLarge)
        val iv = listOf(500, 1000, 2000)
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(top = 4.dp)) {
            iv.forEachIndexed { i, v ->
                SegmentedButton(vm.intervalMs == v, { vm.intervalMs = v }, SegmentedButtonDefaults.itemShape(i, iv.size),
                    enabled = !vm.recording, modifier = Modifier.testTag("asr_interval_$v")) { Text(duration(v.toDouble())) }
            }
        }
        Spacer(Modifier.height(12.dp))
        Text(tr("asr.settings.cap"), style = MaterialTheme.typography.labelLarge)
        val caps = listOf(12_000, 20_000, 30_000)
        SingleChoiceSegmentedButtonRow(Modifier.fillMaxWidth().padding(top = 4.dp)) {
            caps.forEachIndexed { i, v ->
                SegmentedButton(vm.capMs == v, { vm.capMs = v }, SegmentedButtonDefaults.itemShape(i, caps.size),
                    enabled = !vm.recording, modifier = Modifier.testTag("asr_cap_$v")) { Text("${v / 1000} s") }
            }
        }
        Spacer(Modifier.height(8.dp))
        Text(tr("asr.settings.note"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(tr("asr.file.hint"), style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}
