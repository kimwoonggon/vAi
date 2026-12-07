/*=============================================================================
  Written by   (contributor)
  UI           ARGB pixels as a Compose ImageBitmap on Android (Bitmap).
=============================================================================*/

package ai.vai.app.ui

import android.graphics.Bitmap
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap

actual fun argbToImageBitmap(argb: IntArray, width: Int, height: Int): ImageBitmap =
    Bitmap.createBitmap(argb, width, height, Bitmap.Config.ARGB_8888).asImageBitmap()
