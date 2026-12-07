/*=============================================================================
  Written by   (contributor)
  Android      The camera (CameraX), over the app: a preview, a shutter that
               keeps adding shots to this session's folder, and "Use n photos"
               (one: the image view; several: a batch). The CAMERA permission
               is asked for when the panel opens, with the reason on screen.
               About 2 MP: SAM 3.1 sees 1008 x 1008. On the emulator the back
               camera is the virtual scene (hw.camera.back=virtualscene).
               Adapted from examples/android-vla's CameraPanel.
=============================================================================*/

package ai.vai.app.android

import ai.vai.app.i18n.tr
import android.Manifest
import android.content.pm.PackageManager
import android.util.Size
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import java.io.File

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
    LaunchedEffect(Unit) { if (!granted) request.launch(Manifest.permission.CAMERA) }
    BackHandler { onClose() }
    Box(Modifier.fillMaxSize().background(Color.Black).safeDrawingPadding().testTag("camera_panel")) {
        if (granted) CameraView(platform, onDone)
        else Column(Modifier.align(Alignment.Center).padding(24.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Text(tr("camera.rationale"), color = Color.White)
            if (asked) Button({ request.launch(Manifest.permission.CAMERA) }, Modifier.padding(top = 12.dp)) {
                Text(tr("camera.grant"))
            }
        }
        OutlinedButton({ onClose() }, Modifier.align(Alignment.TopEnd).padding(12.dp).testTag("camera_close")) {
            Text(tr("camera.close"), color = Color.White)
        }
    }
}

@Composable
private fun CameraView(platform: AndroidPlatform, onDone: (List<String>, String) -> Unit) {
    val context = LocalContext.current
    val lifecycle = LocalLifecycleOwner.current
    val previewView = remember { PreviewView(context) }
    val folder = remember { platform.newCameraFolder() }
    val shots = remember { mutableStateListOf<String>() }
    val capture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY)
            .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                ResolutionStrategy(Size(1920, 1080), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER),
            ).build())
            .build()
    }
    var status by remember { mutableStateOf("") }
    var taking by remember { mutableStateOf(false) }

    DisposableEffect(lifecycle) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            try {
                val provider = future.get()
                val selector = if (provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)) CameraSelector.DEFAULT_BACK_CAMERA
                else CameraSelector.DEFAULT_FRONT_CAMERA
                val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
                provider.unbindAll()
                provider.bindToLifecycle(lifecycle, selector, preview, capture)
            } catch (e: Exception) {
                status = e.message ?: e.toString()
            }
        }, ContextCompat.getMainExecutor(context))
        onDispose { runCatching { future.get().unbindAll() } }
    }

    Column(Modifier.fillMaxSize()) {
        AndroidView({ previewView }, Modifier.weight(1f).fillMaxWidth().testTag("camera_preview"))
        Column(Modifier.fillMaxWidth().padding(12.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            if (status.isNotEmpty()) Text(status, color = Color(0xFFFF8A80))
            Row(horizontalArrangement = Arrangement.spacedBy(12.dp), modifier = Modifier.padding(top = 8.dp)) {
                Button(
                    onClick = {
                        taking = true
                        val file = File(folder, "shot-%02d.jpg".format(shots.size + 1))
                        capture.takePicture(
                            ImageCapture.OutputFileOptions.Builder(file).build(),
                            ContextCompat.getMainExecutor(context),
                            object : ImageCapture.OnImageSavedCallback {
                                override fun onImageSaved(output: ImageCapture.OutputFileResults) {
                                    taking = false
                                    shots += file.path
                                    status = file.name
                                }

                                override fun onError(exception: ImageCaptureException) {
                                    taking = false
                                    status = exception.message ?: exception.toString()
                                }
                            },
                        )
                    },
                    enabled = !taking,
                    modifier = Modifier.testTag("camera_capture"),
                ) { Text(tr("camera.shoot")) }
                Button(
                    onClick = { onDone(shots.toList(), folder.path) },
                    enabled = shots.isNotEmpty() && !taking,
                    modifier = Modifier.testTag("camera_done"),
                ) { Text(tr("camera.done", shots.size)) }
            }
        }
    }
}
