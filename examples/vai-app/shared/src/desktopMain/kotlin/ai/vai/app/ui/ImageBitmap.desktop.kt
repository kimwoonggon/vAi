/*=============================================================================
  Written by   (contributor)
  UI           ARGB pixels -> ImageBitmap through Skia (desktop).
=============================================================================*/

package ai.vai.app.ui

import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.toComposeImageBitmap
import org.jetbrains.skia.ColorAlphaType
import org.jetbrains.skia.ColorType
import org.jetbrains.skia.Image
import org.jetbrains.skia.ImageInfo
import java.nio.ByteBuffer
import java.nio.ByteOrder

actual fun argbToImageBitmap(argb: IntArray, width: Int, height: Int): ImageBitmap {
    // 0xAARRGGBB stored little-endian is B, G, R, A: Skia's BGRA_8888.
    val bytes = ByteBuffer.allocate(argb.size * 4).order(ByteOrder.LITTLE_ENDIAN)
    bytes.asIntBuffer().put(argb)
    val info = ImageInfo(width, height, ColorType.BGRA_8888, ColorAlphaType.OPAQUE)
    return Image.makeRaster(info, bytes.array(), width * 4).toComposeImageBitmap()
}
