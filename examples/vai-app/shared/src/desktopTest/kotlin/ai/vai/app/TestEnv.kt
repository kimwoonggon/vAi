/*=============================================================================
  Written by   (contributor)
  Test         Shared by the desktop tests: where results go (vai.resultDir,
               git-ignored), the repo's sample images, screenshots of a
               Compose test's root, a fake platform, a UI-thread stand-in.
=============================================================================*/

package ai.vai.app

import ai.vai.app.ui.PlatformUi
import ai.vai.app.ui.argbToImageBitmap
import ai.vai.app.vision.DesktopVisionIo
import ai.vai.app.vision.VisionViewModel
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.toAwtImage
import androidx.compose.ui.test.ComposeUiTest
import androidx.compose.ui.test.ExperimentalTestApi
import androidx.compose.ui.test.captureToImage
import androidx.compose.ui.test.isRoot
import java.awt.image.BufferedImage
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import java.io.File
import java.util.concurrent.Executors
import javax.imageio.ImageIO

object TestEnv {
    val resultDir = File(System.getProperty("vai.resultDir") ?: "build/test-results-vai").absoluteFile.apply { mkdirs() }
    val screenshots = File(resultDir, "screenshots").apply { mkdirs() }

    /** examples/vai-app/shared -> the vAi repo root. */
    val repoRoot: File = generateSequence(File("").absoluteFile) { it.parentFile }
        .first { File(it, "vai/engine").isDirectory && File(it, "models").isDirectory }
    val dogJpg = File(repoRoot, "data/images/dog.jpg")
    val camHigh = File(repoRoot, "data/images/cam_high.jpg")

    /** A single thread standing in for the UI thread of the view-models. */
    fun uiScope(name: String) = CoroutineScope(SupervisorJob() +
        Executors.newSingleThreadExecutor { Thread(it, name).apply { isDaemon = true } }.asCoroutineDispatcher())

    fun workerDispatcher(name: String) =
        Executors.newSingleThreadExecutor { Thread(it, name).apply { isDaemon = true } }.asCoroutineDispatcher()
}

@OptIn(ExperimentalTestApi::class)
fun ComposeUiTest.shot(name: String): File {
    waitForIdle()
    val f = File(TestEnv.screenshots, "$name.png")
    // A dialog or popup is a root of its own: draw every root over the first.
    val roots = onAllNodes(isRoot()).fetchSemanticsNodes()
    val base = onAllNodes(isRoot())[0].captureToImage().toAwtImage()
    val canvas = BufferedImage(base.width, base.height, BufferedImage.TYPE_INT_ARGB)
    val g = canvas.createGraphics()
    g.drawImage(base, 0, 0, null)
    for (i in 1 until roots.size) {
        val b = roots[i].boundsInWindow
        g.drawImage(onAllNodes(isRoot())[i].captureToImage().toAwtImage(), b.left.toInt(), b.top.toInt(), null)
    }
    g.dispose()
    ImageIO.write(canvas, "png", f)
    return f
}

class FakePlatform(
    var images: List<String> = emptyList(),
    var folder: String? = null,
    val export: String = File(TestEnv.resultDir, "exports").path,
    var file: String? = null,
    /** False: like Android (no file picker; the 3D tab lists saved PLYs, the viewer gives touch hints). */
    val filePicker: Boolean = true,
) : PlatformUi {
    override val hasFilePicker: Boolean get() = filePicker
    override fun pickImages(multiple: Boolean) = images
    override fun pickFile(title: String, extensions: Set<String>) = file
    override fun pickFolder() = folder
    override fun thumbnail(path: String, maxSide: Int): ImageBitmap? = runCatching {
        val s = VisionViewModel.downscale(DesktopVisionIo().loadImage(path), maxSide)
        argbToImageBitmap(s.argb, s.width, s.height)
    }.getOrNull()
    override fun exportDir() = export
}

fun waitFor(timeoutMs: Long = 20_000, what: String = "condition", cond: () -> Boolean) {
    val end = System.currentTimeMillis() + timeoutMs
    while (!cond()) {
        if (System.currentTimeMillis() > end) throw AssertionError("timed out waiting for $what")
        Thread.sleep(10)
    }
}
