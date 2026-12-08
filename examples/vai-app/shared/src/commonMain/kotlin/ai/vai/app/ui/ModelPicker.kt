/*=============================================================================
  Written by   (contributor)
  UI           The dropdowns the tabs share: a category (Vision / VLM / VLA /
               LLM) and a model of one category. A model that cannot run yet
               is listed but disabled, with why. Test tags: <tag> on the field,
               <itemTag><id> on each entry.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.i18n.tr
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.Task
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.ExposedDropdownMenuAnchorType
import androidx.compose.material3.ExposedDropdownMenuBox
import androidx.compose.material3.ExposedDropdownMenuDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.style.TextOverflow

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun <T> Dropdown(
    label: String,
    value: String,
    options: List<T>,
    optionText: @Composable (T) -> String,
    onSelect: (T) -> Unit,
    modifier: Modifier = Modifier,
    tag: String,
    itemTag: (T) -> String,
    enabled: Boolean = true,
    optionEnabled: (T) -> Boolean = { true },
    optionNote: @Composable (T) -> String? = { null },
    supporting: String? = null,
) {
    var open by remember { mutableStateOf(false) }
    ExposedDropdownMenuBox(expanded = open, onExpandedChange = { if (enabled) open = it }, modifier = modifier) {
        OutlinedTextField(
            value = value, onValueChange = {}, readOnly = true, singleLine = true, enabled = enabled,
            label = { Text(label) },
            supportingText = supporting?.let { { Text(it, maxLines = 2, overflow = TextOverflow.Ellipsis) } },
            trailingIcon = { ExposedDropdownMenuDefaults.TrailingIcon(expanded = open) },
            modifier = Modifier.menuAnchor(ExposedDropdownMenuAnchorType.PrimaryNotEditable, enabled).fillMaxWidth().testTag(tag),
        )
        DropdownMenu(expanded = open, onDismissRequest = { open = false }, modifier = Modifier.exposedDropdownSize()
            // The menu is a window of its own: expose its tags to UI Automator there too.
            .exposeTestTags()) {
            for (o in options) {
                val note = optionNote(o)
                DropdownMenuItem(
                    text = {
                        Column {
                            Text(optionText(o))
                            if (note != null) Text(note, style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    },
                    onClick = { open = false; onSelect(o) },
                    enabled = optionEnabled(o),
                    modifier = Modifier.testTag(itemTag(o)),
                )
            }
        }
    }
}

/** One category's models; [tagPrefix]_picker on the field, [tagPrefix]_<id> on the entries. */
@Composable
fun ModelDropdown(
    models: List<ModelSpec>,
    selectedId: String?,
    onSelect: (String) -> Unit,
    tagPrefix: String,
    modifier: Modifier = Modifier,
    enabled: Boolean = true,
    label: String = tr("models.k.model"),
    valueSuffix: String = "",
    supporting: String? = null,
    selectablePending: Boolean = false,
    /** A note per option beside "coming soon", e.g. "not installed" (the option stays selectable). */
    installNote: (@Composable (ModelSpec) -> String?)? = null,
) {
    val selected = models.firstOrNull { it.id == selectedId }
    Dropdown(
        label = label,
        value = (selected?.displayName ?: "—") + valueSuffix,
        options = models,
        optionText = { it.displayName },
        onSelect = { onSelect(it.id) },
        modifier = modifier,
        tag = "${tagPrefix}_picker",
        itemTag = { "${tagPrefix}_${it.id}" },
        enabled = enabled,
        optionEnabled = { selectablePending || it.pendingReason == null },
        optionNote = { if (it.pendingReason != null) tr("models.comingSoon") else installNote?.invoke(it) },
        supporting = supporting,
    )
}

@Composable
fun CategoryDropdown(selected: Task, onSelect: (Task) -> Unit, modifier: Modifier = Modifier) {
    Dropdown(
        label = tr("models.k.category"),
        value = tr("models.task.${selected.name}"),
        options = Task.entries.toList(),
        optionText = { tr("models.task.${it.name}") },
        onSelect = onSelect,
        modifier = modifier,
        tag = "models_category",
        itemTag = { "models_category_${it.name}" },
    )
}

/** Android: test tags as resource ids in this subtree (a popup is a window of its own); else nothing. */
expect fun Modifier.exposeTestTags(): Modifier
