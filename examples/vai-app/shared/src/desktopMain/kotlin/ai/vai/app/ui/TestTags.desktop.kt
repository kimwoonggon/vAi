/*=============================================================================
  Written by   (contributor)
  Desktop      Compose test tags need no exposing on the desktop.
=============================================================================*/

package ai.vai.app.ui

import androidx.compose.ui.Modifier

actual fun Modifier.exposeTestTags(): Modifier = this
