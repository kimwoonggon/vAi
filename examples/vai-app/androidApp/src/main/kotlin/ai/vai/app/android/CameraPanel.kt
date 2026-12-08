/*=============================================================================
  Written by   (contributor)
  Android      The camera (CameraX), over the app (Vision and VLM tabs): a
               preview with a back / front flip, a shutter, then a full-screen
               review of the saved photo with Retake / Use / Exit; kept photos
               add up until "Use n photos" (one: the image view or one VLM
               attachment; several: a batch or several attachments). The state
               machine and its buttons are CameraSession (shared, tested on the
               desktop). A photo is the next frame of the camera's stream
               (ImageAnalysis), not an ImageCapture still: see CameraView.
               Front shots are saved unmirrored (CameraSession says why). The CAMERA permission is asked for when the panel opens.
               About 2 MP: SAM 3.1 sees 1008 x 1008. On the emulator the back
               camera is the virtual scene (hw.camera.back=virtualscene).
               Adapted from examples/android-vla's CameraPanel.
=============================================================================*/

package ai.vai.app.android

import ai.vai.app.i18n.tr
import ai.vai.app.ui.CameraLiveBar
import ai.vai.app.ui.CameraReviewBar
import ai.vai.app.ui.CameraSession
import ai.vai.app.ui.CameraStage
import ai.vai.app.ui.toImageBitmap
import ai.vai.app.vision.AndroidVisionIo
import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Log
import android.util.Size
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

@Composable
fun CameraPanel(platform: AndroidPlatform, onDone: (List<String>, String) -> Unit, onClose: () -> Unit) {
    val context = LocalContext.current
    var granted by remember {
        mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
    }
    var asked by remember { mutableStateOf(false) }
    val request = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {
        granted = it
        asked = true
    }
    val folder = remember { platform.newCameraFolder() }
    val session = remember { CameraSession(discard = { File(it).delete() }) }
    // Exit, Close and Back: an unkept shot goes, the kept ones are handed over.
    val exit = {
        val kept = session.exit()
        if (kept.isEmpty()) onClose() else onDone(kept, folder.path)
    }
    LaunchedEffect(Unit) { if (!granted) request.launch(Manifest.permission.CAMERA) }
    BackHandler { exit() }
    Box(Modifier.fillMaxSize().background(Color.Black).safeDrawingPadding().testTag("camera_panel")) {
        if (granted) CameraView(session, folder, platform.debugStillCapture, platform.debugCaptureTimeoutMs, onFinish = { onDone(session.kept.toList(), folder.path) }, onExit = exit)
        else Column(Modifier.align(Alignment.Center).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(tr("camera.rationale"), color = Color.White)
            if (asked) Button({ request.launch(Manifest.permission.CAMERA) }, Modifier.padding(top = 12.dp).heightIn(min = 56.dp)) {
                Text(tr("camera.grant"))
            }
        }
        if (session.stage !is CameraStage.Review)
            OutlinedButton({ exit() }, Modifier.align(Alignment.TopEnd).padding(12.dp).heightIn(min = 48.dp).testTag("camera_close")) {
                Text(tr("camera.close"), color = Color.White)
            }
    }
}

/** A shutter press waiting for the next camera frame. */
private class Grab(val id: Int, val file: File, val t0: Long = System.nanoTime())

private fun logShot(how: String, file: File, t0: Long, ok: Boolean) =
    Log.i("vai-app", "camera: $how ${file.name} ${if (ok) "saved" else "failed"} in ${(System.nanoTime() - t0) / 1_000_000} ms")

@Composable
private fun CameraView(session: CameraSession, folder: File, stillCapture: Boolean, timeoutMs: Long, onFinish: () -> Unit, onExit: () -> Unit) {
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current
    val previewView = remember { PreviewView(context) }
    val main = remember { ContextCompat.getMainExecutor(context) }
    // Frames are looked at (and a grabbed one saved) on a thread of their own; state hops to main.
    val frames = remember { Executors.newSingleThreadExecutor { r -> Thread(r, "vai-camera") } }
    DisposableEffect(Unit) { onDispose { frames.shutdown() } }
    val grab = remember { AtomicReference<Grab?>(null) }
    var still by remember { mutableStateOf<ImageCapture?>(null) }
    var bound by remember { mutableStateOf(false) }
    var bindError by remember { mutableStateOf("") }
    var canFlip by remember { mutableStateOf(false) }
    var counter by remember { mutableStateOf(0) }
    var pending by remember { mutableStateOf(0) }

    // A photo is the next frame of the camera's stream (ImageAnalysis, RGBA), not an ImageCapture
    // still: on some phones the vendor still-capture path (ZSL reprocessing for JPEG) never
    // returns, which left the shutter waiting forever. The frame is the sensor's view at the
    // stream size (about 1440 x 1080; the models see at most 1008 px), rotated upright, unmirrored.
    // Bound once per lens; again only after a capture failed or timed out (never for a retake).
    DisposableEffect(lifecycle, session.front, session.bindGeneration) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val provider = future.get()
                val hasBack = provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)
                val hasFront = provider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
                canFlip = hasBack && hasFront
                val selector = when {
                    session.front && hasFront -> CameraSelector.DEFAULT_FRONT_CAMERA
                    hasBack -> CameraSelector.DEFAULT_BACK_CAMERA
                    else -> CameraSelector.DEFAULT_FRONT_CAMERA
                }
                val analysis = ImageAnalysis.Builder()
                    .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                        ResolutionStrategy(Size(1920, 1080), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER),
                    ).build())
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()
                analysis.setAnalyzer(frames) { frame ->
                    frame.use {
                        val g = grab.getAndSet(null) ?: return@use
                        try {
                            saveUpright(it, g.file)
                            logShot("frame", g.file, g.t0, true)
                            main.execute { session.captured(g.file.path, g.id) }
                        } catch (e: Exception) {
                            g.file.delete()
                            logShot("frame", g.file, g.t0, false)
                            main.execute { session.captureFailed(e.message ?: e.toString(), g.id) }
                        }
                    }
                }
                val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
                provider.unbindAll()
                if (stillCapture) {
                    val ic = ImageCapture.Builder().setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                        ResolutionStrategy(Size(1920, 1080), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER),
                    ).build()).build()
                    provider.bindToLifecycle(lifecycle, selector, preview, ic)
                    still = ic
                } else provider.bindToLifecycle(lifecycle, selector, preview, analysis)
                bound = true
                bindError = ""
            } catch (e: Exception) {
                bound = false
                bindError = e.message ?: e.toString()
            }
        }, main)
        onDispose {
            bound = false
            grab.set(null)
            if (future.isDone) runCatching { future.get().unbindAll() }
        }
    }

    // One watchdog per capture: no frame within the timeout -> back to live, rebind.
    LaunchedEffect(pending) {
        if (pending > 0) session.watchdog(pending, if (timeoutMs > 0) timeoutMs else CameraSession.CAPTURE_TIMEOUT_MS)
    }

    val review = session.stage as? CameraStage.Review
    Column(Modifier.fillMaxSize()) {
        Box(Modifier.weight(1f).fillMaxWidth()) {
            AndroidView({ previewView }, Modifier.fillMaxSize().testTag("camera_preview"))
            if (review != null) ReviewImage(review.shot)
            if (session.stage == CameraStage.Capturing) CircularProgressIndicator(Modifier.align(Alignment.Center))
            if (bindError.isNotEmpty()) Text(bindError, color = Color(0xFFFF8A80), modifier = Modifier.align(Alignment.BottomCenter))
        }
        if (review != null) {
            Text(tr("camera.review"), color = Color.White, modifier = Modifier.padding(horizontal = 12.dp, vertical = 4.dp))
            CameraReviewBar(session, onExit)
        } else CameraLiveBar(session, canFlip, onShutter = shutter@{
            if (!bound) return@shutter
            val id = session.shutter()
            if (id < 0) return@shutter
            pending = id
            val file = File(folder, "shot-%02d.jpg".format(++counter))
            val ic = still
            if (stillCapture && ic != null) {
                // Debug comparison path: CameraX's still capture (EXIF-rotated JPEG).
                val t0 = System.nanoTime()
                ic.takePicture(ImageCapture.OutputFileOptions.Builder(file).build(), main,
                    object : ImageCapture.OnImageSavedCallback {
                        override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                            logShot("still", file, t0, true); session.captured(file.path, id)
                        }
                        override fun onError(exception: ImageCaptureException) {
                            logShot("still", file, t0, false); file.delete(); session.captureFailed(exception.message ?: exception.toString(), id)
                        }
                    })
            } else grab.set(Grab(id, file))
        }, onFinish = onFinish)
    }
}

/** The frame turned upright (its rotation applied, no mirroring) as a JPEG. */
private fun saveUpright(frame: ImageProxy, file: File) {
    var bitmap = frame.toBitmap()
    val degrees = frame.imageInfo.rotationDegrees
    if (degrees != 0) {
        val m = Matrix().apply { postRotate(degrees.toFloat()) }
        bitmap = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, m, true)
    }
    FileOutputStream(file).use { out -> check(bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)) { "JPEG encode failed" } }
}

/** The saved file, EXIF orientation applied (what the models are given), over the whole preview area. */
@Composable
private fun ReviewImage(path: String) {
    val bitmap by produceState<ImageBitmap?>(null, path) {
        value = withContext(Dispatchers.IO) { runCatching { AndroidVisionIo().loadImage(path).toImageBitmap() }.getOrNull() }
    }
    Box(Modifier.fillMaxSize().background(Color.Black).testTag("camera_review"), contentAlignment = Alignment.Center) {
        bitmap?.let { Image(it, null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit) }
            ?: CircularProgressIndicator()
    }
}
