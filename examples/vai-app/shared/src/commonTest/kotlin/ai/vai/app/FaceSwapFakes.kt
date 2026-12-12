/*=============================================================================
  Written by   (contributor)
  Test         Fakes for the Face swap tab: a backend whose answers are fixed
               per photo (faces by image width, an identity unless the photo
               is "faceless"), counting its calls; files in memory.
=============================================================================*/

package ai.vai.app

import ai.vai.app.faceswap.Face
import ai.vai.app.faceswap.FaceIdentity
import ai.vai.app.faceswap.FaceSwapBackend
import ai.vai.app.faceswap.FaceSwapIo
import ai.vai.app.faceswap.SwapStats
import ai.vai.app.vision.Box
import ai.vai.app.vision.RgbImage

/** A face at (x, y) of size s, eyes 0.4 s apart (s >= 50: swappable). */
fun fakeFace(x: Float, y: Float, s: Float, score: Float = 0.9f) = Face(
    score, Box(x, y, x + s, y + s),
    floatArrayOf(x + 0.3f * s, y + 0.4f * s, x + 0.7f * s, y + 0.4f * s, x + 0.5f * s, y + 0.6f * s,
        x + 0.35f * s, y + 0.8f * s, x + 0.65f * s, y + 0.8f * s), 0,
)

class FakeFaceSwapBackend(
    /** Faces of a photo, by its width. */
    private val facesByWidth: Map<Int, List<Face>> = emptyMap(),
    /** Widths of photos that show no face. */
    private val faceless: Set<Int> = emptySet(),
    override var unavailableReason: String? = null,
) : FaceSwapBackend {
    override val name = "fake face swap"
    override var loaded = false
    var loads = 0
    var detects = 0
    var identities = 0
    val swaps = mutableListOf<Pair<FloatArray, List<Face>>>()
    /** The picture each swap was given. */
    val swapInputs = mutableListOf<RgbImage>()
    var failSwap: String? = null

    override fun load(fp16: Boolean, onProgress: (String) -> Unit) { loads++; loaded = true }

    override fun detect(image: RgbImage): List<Face> { check(loaded); detects++; return facesByWidth[image.width].orEmpty() }

    override fun identity(image: RgbImage): FaceIdentity? {
        check(loaded); identities++
        if (image.width in faceless) return null
        return FaceIdentity(FloatArray(FaceIdentity.LATENT) { if (it == 0) image.width.toFloat() else 0f },
            fakeFace(image.width * 0.3f, image.height * 0.25f, image.width * 0.4f))
    }

    override fun swap(image: RgbImage, latent: FloatArray, faces: List<Face>): RgbImage {
        check(loaded)
        failSwap?.let { throw IllegalStateException(it) }
        swaps += latent to faces
        swapInputs += image
        return RgbImage(image.width, image.height, IntArray(image.argb.size) { image.argb[it] xor 0x00FFFFFF })
    }

    override val lastSwap get() = SwapStats(1.0, 20.0, 2.0, 25.0, swaps.lastOrNull()?.second?.size ?: 0)
    override fun close() { loaded = false }
}

class MemoryFaceSwapIo(private val inputs: Map<String, RgbImage>) : FaceSwapIo {
    val written = mutableMapOf<String, RgbImage>()
    val texts = mutableMapOf<String, String>()
    private val dirs = mutableSetOf<String>()

    override fun loadImage(path: String) = inputs[path] ?: written[path] ?: throw IllegalArgumentException("no image $path")
    override fun writePng(path: String, image: RgbImage) { written[path] = image }
    override fun readText(path: String) = texts[path]
    override fun writeText(path: String, text: String) { texts[path] = text }
    override fun listDirs(dir: String) = dirs.filter { it.substringBeforeLast('/') == dir && !fileName(it).startsWith(".") }.sorted()
    override fun move(from: String, to: String) {
        fun moveKeys(m: MutableMap<String, *>) {
            @Suppress("UNCHECKED_CAST") val mm = m as MutableMap<String, Any?>
            for (k in mm.keys.filter { it == from || it.startsWith("$from/") }) mm[to + k.removePrefix(from)] = mm.remove(k)
        }
        moveKeys(written); moveKeys(texts)
        if (dirs.remove(from)) dirs += to
    }
    override fun deleteTree(path: String) {
        written.keys.removeAll { it == path || it.startsWith("$path/") }
        texts.keys.removeAll { it == path || it.startsWith("$path/") }
        dirs.removeAll { it == path || it.startsWith("$path/") }
    }
    override fun join(dir: String, name: String) = "$dir/$name"
    override fun ensureDir(dir: String) { dirs += dir }
    override fun fileName(path: String) = path.substringAfterLast('/')
}
