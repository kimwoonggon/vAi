/*=============================================================================
  Written by   (contributor)
  3D           Photo + mask to a 3D object (SAM 3D Objects), and what draws it:

                 ObjectTo3d     the reconstruction; now ReferenceHarnessBackend
                                (the official PyTorch code on the Mac CPU, a
                                subprocess: slow, interim), later the vAi port
                 SplatRenderer  vAi's Gaussian splat renderer (a scene from a
                                3DGS PLY; a view is a 20-float camera)
                 Sam3dLog       the job's progress lines, parsed

               Desktop only for now (AppState.object3d is null elsewhere).
=============================================================================*/

package ai.vai.app.object3d

/** The reconstruction's stages, in order (the UI names them). */
enum class Obj3dStage { Load, Condition, Shape, Texture, Gaussians, Done }

/** Where a job is: a stage, and for the two flows the step of [total]. */
data class Obj3dProgress(val stage: Obj3dStage, val step: Int = 0, val total: Int = 0)

/** A finished object: the 3DGS PLY and what the job said about itself. */
data class Obj3dResult(val plyPath: String, val gaussians: Int, val seconds: Double, val infoJson: String)

/** Photo + mask to a 3D object. One job at a time; [run] blocks; [cancel] from any thread. */
interface ObjectTo3d {
    val name: String
    /** The i18n key of the line under the button saying what runs (the interim one says it is slow). */
    val labelKey: String
    /** Null when it can run; otherwise why not (shown instead of the button's action). */
    val unavailableReason: String?
    /**
     * [rgbaPng]: the photo with the object's mask in alpha. Files go under [workDir].
     * Throws on failure; a cancelled job throws [Obj3dCancelled].
     */
    fun run(rgbaPng: String, workDir: String, onProgress: (Obj3dProgress) -> Unit, onLog: (String) -> Unit = {}): Obj3dResult
    fun cancel()
    /** Whether it has a fast mode ([fast]: some texture steps reuse the network's output). */
    val supportsFast: Boolean get() = false
    var fast: Boolean
        get() = false
        set(_) {}
}

class Obj3dCancelled : RuntimeException("cancelled")

/** The job's lines (tools/sam3d_reference_job.py); the official code's own log lines are understood too. */
object Sam3dLog {
    sealed interface Event
    data class Progress(val progress: Obj3dProgress) : Event
    data class Ply(val path: String) : Event
    data class Done(val json: String) : Event
    data class Error(val message: String) : Event

    private val step = Regex("""^\[vai3d] (shape|texture) (\d+)/(\d+)\s*$""")

    fun parse(line: String): Event? {
        val l = line.trimEnd()
        step.find(l)?.let { m ->
            val stage = if (m.groupValues[1] == "shape") Obj3dStage.Shape else Obj3dStage.Texture
            return Progress(Obj3dProgress(stage, m.groupValues[2].toInt(), m.groupValues[3].toInt()))
        }
        if (l.startsWith("[vai3d] stage ")) return when (l.removePrefix("[vai3d] stage ").trim()) {
            "load" -> Progress(Obj3dProgress(Obj3dStage.Load))
            "condition" -> Progress(Obj3dProgress(Obj3dStage.Condition))
            "gaussians" -> Progress(Obj3dProgress(Obj3dStage.Gaussians))
            else -> null
        }
        if (l.startsWith("[vai3d] ply ")) return Ply(l.removePrefix("[vai3d] ply ").trim())
        if (l.startsWith("[vai3d] done ")) return Done(l.removePrefix("[vai3d] done ").trim())
        if (l.startsWith("[vai3d] error ")) return Error(l.removePrefix("[vai3d] error ").trim())
        // The official pipeline's loguru lines (when only they are there).
        if ("Running condition embedder" in l) return Progress(Obj3dProgress(Obj3dStage.Condition))
        return null
    }
}

/** A scene's extent: the viewer frames it. */
data class SplatBounds(val count: Int, val lo: FloatArray, val hi: FloatArray, val center: FloatArray, val radius: Float)

enum class SplatBackground { White, Black, Checker }

/** One loaded scene in the renderer; [render] and [close] on the engine thread. */
interface SplatScene {
    val bounds: SplatBounds
    /** ARGB, [height * width]. */
    fun render(camera: FloatArray, width: Int, height: Int, background: SplatBackground): IntArray
    /** The last render's time, ms. */
    val lastMs: Double
    fun close()
}

interface SplatRenderer {
    val unavailableReason: String? get() = null
    fun load(plyPath: String): SplatScene
}

/** What the 3D feature needs from the platform's files. */
interface Object3dIo {
    /** The jobs' folder (a new subfolder per job). */
    fun workRoot(): String
    fun join(dir: String, name: String): String
    fun ensureDir(dir: String)
    /** The photo with [mask] (true: object) in alpha, as an RGBA PNG. */
    fun writeRgbaPng(path: String, argb: IntArray, mask: BooleanArray, width: Int, height: Int)
    fun copyFile(from: String, to: String)
    /** A small text file (a job's result.json), or null when it is not there. */
    fun readText(path: String): String? = null
    /** Frames (ARGB, each width x height) as a looping GIF; false where there is no encoder. */
    fun writeGif(path: String, frames: List<IntArray>, width: Int, height: Int, delayMs: Int): Boolean = false
    /** A photo for the 3D tab; a cutout (transparent background) gives its alpha as the object. Throws on a non-photo. */
    fun loadPhoto(path: String): Photo3d = throw UnsupportedOperationException("photos are not opened here")
    /** The PLYs this app made or saved: the jobs' and those in [extraDirs], newest first (none where not listed). */
    fun savedPlys(extraDirs: List<String> = emptyList()): List<SavedPly> = emptyList()
}

/** A PLY found by [Object3dIo.savedPlys]: [photo] the job's input when there is one (for a thumbnail). */
data class SavedPly(val path: String, val name: String, val modifiedMs: Long, val bytes: Long, val photo: String?)

/** A photo opened in the 3D tab: [image] opaque; [cutout] the object when the file has a transparent background. */
class Photo3d(val path: String, val image: ai.vai.app.vision.RgbImage, val cutout: BooleanArray?)
