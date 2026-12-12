/*=============================================================================
  Written by   (contributor)
  Face swap    SCRFD-10G and SimSwap 224 through libvai_app, for every JVM
               target (desktop and Android). Loads on first use (FP16); the
               calls block, so the view-model makes them on the engine thread.
=============================================================================*/

package ai.vai.app.faceswap

import ai.vai.app.engine.NativeListener
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.FaceSwapPreparer
import ai.vai.app.vision.RgbImage
import java.io.File

class NativeFaceSwapBackend(private val modelDir: String) : FaceSwapBackend {
    override val name = "SimSwap 224 · SCRFD-10G"
    override val unavailableReason: String?
        get() = VaiNative.loadError
            ?: if (FaceSwapPreparer.FILES.all { File(modelDir, it.name).isFile }) null
            else "The face swap models are not installed in $modelDir (Models tab: Prepare)"

    private var handle = 0L
    override val loaded get() = handle != 0L
    private var timings = DoubleArray(8)
    override val lastLoadMs get() = timings[0]
    override val lastDetectMs get() = timings[1]
    override val lastIdentityMs get() = timings[2]
    override val lastSwap get() = SwapStats(timings[3], timings[4], timings[5], timings[6], timings[7].toInt())

    override fun load(fp16: Boolean, onProgress: (String) -> Unit) {
        if (handle != 0L) return
        unavailableReason?.let { throw IllegalStateException(it) }
        VaiNative.stop(false)
        handle = VaiNative.faceswapLoad(modelDir, fp16, object : NativeListener {
            override fun onProgress(stage: String) = onProgress(stage)
        })
        timings = VaiNative.faceswapTimings(handle)
    }

    private fun need(): Long = handle.takeIf { it != 0L } ?: throw IllegalStateException("face swap: not loaded")

    override fun detect(image: RgbImage): List<Face> {
        val p = VaiNative.faceswapDetect(need(), image.argb, image.width, image.height)
        timings = VaiNative.faceswapTimings(handle)
        val n = p[1].toInt()
        return List(n) { Face.unpack(p, 2 + it * Face.PACKED) }
    }

    override fun identity(image: RgbImage): FaceIdentity? {
        val p = VaiNative.faceswapIdentity(need(), image.argb, image.width, image.height)
        timings = VaiNative.faceswapTimings(handle)
        if (p[1] == 0f) return null
        val face = Face.unpack(p, 2)
        return FaceIdentity(p.copyOfRange(2 + Face.PACKED, 2 + Face.PACKED + FaceIdentity.LATENT), face)
    }

    override fun swap(image: RgbImage, latent: FloatArray, faces: List<Face>): RgbImage {
        val packed = FloatArray(faces.size * Face.PACKED)
        faces.forEachIndexed { i, f -> f.pack(packed, i * Face.PACKED) }
        val out = VaiNative.faceswapSwap(need(), image.argb, image.width, image.height, latent, packed)
        timings = VaiNative.faceswapTimings(handle)
        return RgbImage(image.width, image.height, out)
    }

    override fun close() {
        if (handle != 0L) VaiNative.faceswapUnload(handle)
        handle = 0L
    }
}

/** FaceSwapIo on java.io, images through the platform's VisionIo (ImageIO / Bitmap). */
class JvmFaceSwapIo(private val images: ai.vai.app.vision.VisionIo) : FaceSwapIo {
    override fun loadImage(path: String) = images.loadImage(path)
    override fun writePng(path: String, image: RgbImage) =
        images.writeOverlayPng(path, image.argb, image.width, image.height, emptyList())
    override fun readText(path: String): String? = File(path).takeIf { it.isFile }?.readText()
    override fun writeText(path: String, text: String) {
        val f = File(path)
        val tmp = File(f.parentFile, f.name + ".tmp")
        tmp.writeText(text)
        if (!tmp.renameTo(f)) { f.delete(); tmp.renameTo(f) }
    }
    override fun listDirs(dir: String) = File(dir).listFiles().orEmpty()
        .filter { it.isDirectory && !it.name.startsWith(".") }.sortedBy { it.name }.map { it.path }
    override fun move(from: String, to: String) {
        val src = File(from)
        if (!src.exists()) return
        File(to).parentFile?.mkdirs()
        File(to).deleteRecursively()
        if (!src.renameTo(File(to))) { src.copyRecursively(File(to), overwrite = true); src.deleteRecursively() }
    }
    override fun deleteTree(path: String) { File(path).deleteRecursively() }
    override fun join(dir: String, name: String) = File(dir, name).path
    override fun ensureDir(dir: String) { File(dir).mkdirs() }
    override fun fileName(path: String): String = File(path).name
}
