/*=============================================================================
  Written by   (contributor)
  Android      UI Automator sees Compose test tags as resource ids only where
               testTagsAsResourceId is set: the activity sets it at the root,
               popups (dropdown menus) set it again through this.
=============================================================================*/

package ai.vai.app.ui

import androidx.compose.ui.ExperimentalComposeUiApi
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.testTagsAsResourceId

@OptIn(ExperimentalComposeUiApi::class)
actual fun Modifier.exposeTestTags(): Modifier = semantics { testTagsAsResourceId = true }
