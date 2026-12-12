/*=============================================================================
  Written by   (contributor)
  UI           The app's shell: a navigation rail (Vision, VLM, LLM, Models,
               Diagnostics, and the language switch) and the current screen.
               AppState holds the view-models; the platform builds it (desktop:
               Main.kt) with its real or fake engines.
=============================================================================*/

package ai.vai.app.ui

import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.IconButton
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.runtime.mutableStateListOf
import ai.vai.app.chat.ChatViewModel
import ai.vai.app.residency.connect
import ai.vai.app.diag.DiagnosticsViewModel
import ai.vai.app.i18n.Lang
import ai.vai.app.i18n.LocalLang
import ai.vai.app.i18n.tr
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.vision.VisionViewModel
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ChatBubbleOutline
import androidx.compose.material.icons.outlined.Image
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material.icons.outlined.Language
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material.icons.outlined.Storage
import androidx.compose.material.icons.outlined.CenterFocusStrong
import androidx.compose.material.icons.outlined.Face
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

enum class Tab(val key: String, val icon: ImageVector) {
    Vision("tab.vision", Icons.Outlined.CenterFocusStrong),
    FaceSwap("tab.faceswap", Icons.Outlined.Face),
    Object3d("tab.obj3d", Icons.Outlined.ViewInAr),
    Vlm("tab.vlm", Icons.Outlined.Image),
    Llm("tab.llm", Icons.Outlined.ChatBubbleOutline),
    Asr("tab.asr", Icons.Outlined.Mic),
    Models("tab.models", Icons.Outlined.Storage),
    Diagnostics("tab.diag", Icons.Outlined.Info),
}

class AppState(
    val vision: VisionViewModel,
    val vlm: ChatViewModel,
    val llm: ChatViewModel,
    val models: ModelsViewModel,
    val diagnostics: DiagnosticsViewModel,
    /** The voice tab; null where the platform has none (then the tab is not shown). */
    val asr: ai.vai.app.asr.AsrViewModel? = null,
    /** The resource monitor (chip, strip, Diagnostics panel); null: none (tests). */
    val monitor: ai.vai.app.monitor.ResourceMonitor? = null,
    /** Every model in memory across the tabs, and the check before each load; null: none (tests). */
    val residency: ai.vai.app.residency.ModelResidency? = null,
    /** Photo + mask to a 3D object and its viewer (desktop only for now); null: not offered. */
    val object3d: ai.vai.app.object3d.Object3dViewModel? = null,
    /** The Face swap tab (SimSwap + SCRFD on vAi); null: not offered. */
    val faceswap: ai.vai.app.faceswap.FaceSwapViewModel? = null,
    initialTab: Tab = Tab.Vision,
    initialLang: Lang = Lang.KO,
) {
    private var current by mutableStateOf(initialTab)
    /** The tabs visited before this one (most recent last, each once): system Back walks it. */
    private val tabHistory = mutableStateListOf<Tab>()

    /** The shown tab; switching remembers the one left for Back. */
    var tab: Tab
        get() = current
        set(v) {
            if (v == current) return
            tabHistory.remove(current)
            tabHistory += current
            tabHistory.remove(v)
            while (tabHistory.size > 8) tabHistory.removeAt(0)
            current = v
        }

    /** True when Back has a previous tab to go to. */
    val canGoBack: Boolean get() = tabHistory.isNotEmpty()

    /** Back: the previous tab (not recorded again); false when there is none (the app may close). */
    fun goBack(): Boolean {
        val t = tabHistory.removeLastOrNull() ?: return false
        current = t
        return true
    }
    val tabs: List<Tab> get() = Tab.entries.filter {
        (it != Tab.Asr || asr != null) && (it != Tab.Object3d || object3d != null) && (it != Tab.FaceSwap || faceswap != null)
    }
    var lang by mutableStateOf(initialLang)

    init {
        residency?.let { connectResidency(it) }
        // A model's files go only once no tab holds it loaded.
        models.beforeDelete = { spec ->
            when (spec.task) {
                ai.vai.app.model.Task.VISION -> vision.releaseModel()
                ai.vai.app.model.Task.FACE -> faceswap?.releaseModel() ?: true
                ai.vai.app.model.Task.ASR -> asr?.releaseModel() ?: true
                else -> vlm.releaseModel(spec.id) && llm.releaseModel(spec.id)
            }
        }
    }

    private fun connectResidency(r: ai.vai.app.residency.ModelResidency) {
        r.connect(vision, vlm, llm, asr, faceswap)
    }

    /** Files dropped on the window go to the tab that can take them. */
    fun onDrop(paths: List<String>, isDirectory: (String) -> Boolean) {
        if (paths.isEmpty()) return
        when (tab) {
            Tab.Vision -> {
                val dir = paths.firstOrNull(isDirectory)
                if (dir != null) vision.openFolder(dir) else vision.openImage(paths.first())
            }
            Tab.Object3d -> paths.firstOrNull { !isDirectory(it) }?.let { p -> object3d?.let { open3dPhoto(it, vision, p) } }
            Tab.FaceSwap -> faceswap?.let { f ->
                val files = paths.filterNot(isDirectory)
                // Dropped photos become references; with references already there, one photo opens to swap.
                if (files.size == 1 && f.references.isNotEmpty()) f.openPhoto(files[0]) else f.addReferences(files)
            }
            Tab.Vlm -> vlm.attach(paths.filterNot(isDirectory))
            Tab.Asr -> paths.firstOrNull { !isDirectory(it) }?.let { asr?.transcribeFile(it) }
            else -> {
                if (paths.none(isDirectory)) {
                    tab = Tab.Vlm
                    vlm.attach(paths)
                }
            }
        }
    }
}

/** True on a narrow window (a phone in portrait): bottom navigation, one column per screen. */
val LocalCompact = staticCompositionLocalOf { false }

/** The 3D feature (Vision's "3D로 만들기" and the viewer); null where the platform has none. */
val LocalObject3d = staticCompositionLocalOf<ai.vai.app.object3d.Object3dViewModel?> { null }

/** On a compact screen the language switch sits in each screen's title row. */
val LocalLangToggle = staticCompositionLocalOf<(() -> Unit)?> { null }

@Composable
fun App(state: AppState, platform: PlatformUi = NoPlatformUi, dark: Boolean = false) {
    CompositionLocalProvider(LocalLang provides state.lang, LocalPlatform provides platform, LocalMonitor provides state.monitor,
        LocalResidency provides state.residency, LocalObject3d provides state.object3d) {
        VaiTheme(dark = dark) {
            Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                // System Back: a screen's own handlers (sheets, selections) come first, then the previous tab.
                @OptIn(androidx.compose.ui.ExperimentalComposeUiApi::class)
                androidx.compose.ui.backhandler.BackHandler(enabled = state.canGoBack) { state.goBack() }
                BoxWithConstraints(Modifier.fillMaxSize()) {
                    if (maxWidth < 600.dp) CompactShell(state) else WideShell(state)
                    state.residency?.let { ResidencyOverlays(it) }
                }
            }
        }
    }
}

@Composable
private fun TabContent(state: AppState) {
    when (state.tab) {
        Tab.Vision -> VisionScreen(state.vision) { state.models.selectModel(ai.vai.app.model.ModelCatalog.sam3.id); state.tab = Tab.Models }
        Tab.Vlm -> ChatScreen(state.vlm) { id -> state.models.selectModel(id); state.tab = Tab.Models }
        Tab.Llm -> ChatScreen(state.llm) { id -> state.models.selectModel(id); state.tab = Tab.Models }
        Tab.Asr -> state.asr?.let { a -> AsrScreen(a) { id -> state.models.selectModel(id); state.tab = Tab.Models } }
        Tab.Object3d -> state.object3d?.let { Object3dTab(it, state.vision) }
        Tab.FaceSwap -> state.faceswap?.let { f ->
            FaceSwapScreen(f) { state.models.selectModel(ai.vai.app.model.ModelCatalog.faceswap.id); state.tab = Tab.Models }
        }
        Tab.Models -> ModelsScreen(state.models)
        Tab.Diagnostics -> DiagnosticsScreen(state.diagnostics)
    }
}

@Composable
private fun WideShell(state: AppState) {
    Row(Modifier.fillMaxSize()) {
        NavigationRail(Modifier.fillMaxHeight().padding(vertical = 8.dp)) {
            Text("vAi", Modifier.padding(vertical = 12.dp), style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.Bold, color = MaterialTheme.colorScheme.primary)
            for (t in state.tabs) {
                NavigationRailItem(
                    selected = state.tab == t,
                    onClick = { state.tab = t },
                    icon = { Icon(t.icon, null) },
                    label = { Text(tr(t.key)) },
                    modifier = Modifier.testTag("tab_${t.name}"),
                )
            }
            Spacer(Modifier.weight(1f))
            NavigationRailItem(
                selected = false,
                onClick = { state.lang = if (state.lang == Lang.KO) Lang.EN else Lang.KO },
                icon = { Icon(Icons.Outlined.Language, null) },
                label = { Text(tr("lang.toggle")) },
                modifier = Modifier.testTag("lang_toggle"),
            )
            Spacer(Modifier.height(8.dp))
        }
        VerticalDivider()
        Column(Modifier.weight(1f).fillMaxHeight()) {
            state.monitor?.takeIf { it.overlay }?.let { MonitorStrip(it) { state.tab = Tab.Diagnostics } }
            Box(Modifier.weight(1f).fillMaxWidth()) { TabContent(state) }
        }
    }
}

@Composable
private fun CompactShell(state: AppState) {
    CompositionLocalProvider(
        LocalCompact provides true,
        LocalLangToggle provides { state.lang = if (state.lang == Lang.KO) Lang.EN else Lang.KO },
    ) {
        Column(Modifier.fillMaxSize()) {
            state.monitor?.takeIf { it.overlay }?.let { MonitorStrip(it) { state.tab = Tab.Diagnostics } }
            Box(Modifier.weight(1f).fillMaxWidth()) { TabContent(state) }
            // With the keyboard up, the tab bar steps aside: the chat composer sits right on the keyboard.
            val imeOpen = androidx.compose.foundation.layout.WindowInsets.ime.getBottom(androidx.compose.ui.platform.LocalDensity.current) > 0
            if (!imeOpen) NavigationBar {
                for (t in state.tabs) {
                    NavigationBarItem(
                        selected = state.tab == t,
                        onClick = { state.tab = t },
                        icon = { Icon(t.icon, null) },
                        label = { Text(tr(t.key), maxLines = 1) },
                        modifier = Modifier.testTag("tab_${t.name}"),
                    )
                }
            }
        }
    }
}

/** A screen's title row. */
@Composable
fun ScreenTitle(text: String, modifier: Modifier = Modifier, subtitle: (@Composable () -> Unit)? = null,
                trailing: (@Composable () -> Unit)? = null) {
    Row(modifier.padding(start = 24.dp, end = 16.dp, top = 16.dp, bottom = 8.dp),
        verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(text, style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.SemiBold)
            subtitle?.invoke()   // under the title: never squeezes it on a narrow phone
        }
        trailing?.invoke()
        MonitorChip()
        LocalLangToggle.current?.let { toggle ->
            IconButton(onClick = toggle, modifier = Modifier.testTag("lang_toggle")) {
                Icon(Icons.Outlined.Language, tr("lang.toggle"))
            }
        }
    }
}
