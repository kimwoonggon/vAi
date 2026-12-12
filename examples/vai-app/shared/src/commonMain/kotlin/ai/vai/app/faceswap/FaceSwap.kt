/*=============================================================================
  Written by   (contributor)
  Face swap    What the Face swap tab works with, and the interface it talks
               to (native: models/experimental/faceswap on vAi, through
               libvai_app's faceswap_engine.h):
                 detect    every face in a photo (SCRFD-10G, four turns), with
                           its box and five landmarks
                 identity  a reference photo's largest face as a 512-d
                           identity (netArc, L2-normalised), kept with the
                           reference so a swap never runs netArc again
                 swap      the photo with the chosen faces swapped to one
                           identity (SimSwap 224, pasted back through the
                           inverse warp, smallest face first)
=============================================================================*/

package ai.vai.app.faceswap

import ai.vai.app.vision.Box
import ai.vai.app.vision.RgbImage
import kotlin.math.hypot

/** A face as SCRFD found it: photo pixels; landmarks left eye, right eye, nose, left / right mouth (x, y). */
class Face(val score: Float, val box: Box, val kps: FloatArray, val turn: Int) {
    init {
        require(kps.size == 10) { "a face has 5 landmarks, got ${kps.size / 2}" }
    }

    /** Pixels between the eyes; faces below [MIN_EYE] are too small to swap (SwapOptions::minEye). */
    val eyeDistance: Float get() = hypot(kps[2] - kps[0], kps[3] - kps[1])
    val swappable: Boolean get() = eyeDistance >= MIN_EYE

    /** The 16 floats the native side packs a face in: score, box[4], kps[10], turn. */
    fun pack(out: FloatArray, at: Int) {
        out[at] = score
        out[at + 1] = box.x0; out[at + 2] = box.y0; out[at + 3] = box.x1; out[at + 4] = box.y1
        kps.copyInto(out, at + 5)
        out[at + 15] = turn.toFloat()
    }

    companion object {
        const val MIN_EYE = 20f
        const val PACKED = 16

        fun unpack(p: FloatArray, at: Int) = Face(
            p[at], Box(p[at + 1], p[at + 2], p[at + 3], p[at + 4]), p.copyOfRange(at + 5, at + 15), p[at + 15].toInt(),
        )
    }
}

/** A reference photo's identity and the face it came from. */
class FaceIdentity(val latent: FloatArray, val face: Face) {
    init {
        require(latent.size == LATENT) { "an identity has $LATENT values, got ${latent.size}" }
    }

    companion object {
        const val LATENT = 512
    }
}

/** The last swap's stages, ms, as the engine measured them. */
data class SwapStats(
    val alignMs: Double = 0.0,
    val generatorMs: Double = 0.0,
    val pasteMs: Double = 0.0,
    val totalMs: Double = 0.0,
    val swapped: Int = 0,
)

interface FaceSwapBackend {
    val name: String

    /** Null when it can run; otherwise why not (not installed, no native library). */
    val unavailableReason: String?

    val loaded: Boolean

    /** Blocking; off the UI thread. */
    fun load(fp16: Boolean, onProgress: (String) -> Unit)

    fun detect(image: RgbImage): List<Face>

    /** The largest face's identity, or null when the photo shows none. */
    fun identity(image: RgbImage): FaceIdentity?

    /** The photo with [faces] swapped to [latent]; the same size. */
    fun swap(image: RgbImage, latent: FloatArray, faces: List<Face>): RgbImage

    val lastLoadMs: Double get() = 0.0
    val lastDetectMs: Double get() = 0.0
    val lastIdentityMs: Double get() = 0.0
    val lastSwap: SwapStats get() = SwapStats()

    fun close()
}

/** Files and pixels: the platform's part. */
interface FaceSwapIo {
    fun loadImage(path: String): RgbImage
    fun writePng(path: String, image: RgbImage)
    fun readText(path: String): String?
    fun writeText(path: String, text: String)
    /** Subfolders of [dir] (their full paths); empty when there is none. */
    fun listDirs(dir: String): List<String>
    fun move(from: String, to: String)
    fun deleteTree(path: String)
    fun join(dir: String, name: String): String
    fun ensureDir(dir: String)
    fun fileName(path: String): String
}
