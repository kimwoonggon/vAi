/*=============================================================================
  Written by   (contributor)
  Vision       What a promptable-concept segmenter (SAM 3) hands the app, and
               the interface the Vision tab talks to. The model gives every
               candidate instance a score, a box and a soft mask (probabilities
               at its own mask resolution); the app thresholds them on the host,
               so the sliders never re-run the model.

               SegmentationBackend mirrors the C++ API the SAM 3 port plans
               (load / setImage / setPrompt / run / results): setImage keeps the
               image's vision features, so a new prompt only re-runs the heads.
=============================================================================*/

package ai.vai.app.vision

/** An RGB image as ARGB pixels (alpha ignored), row-major. */
class RgbImage(val width: Int, val height: Int, val argb: IntArray) {
    init {
        require(width > 0 && height > 0 && argb.size == width * height) { "bad image ${width}x$height/${argb.size}" }
    }
}

/** A box in image pixels, corners (x0, y0) - (x1, y1). */
data class Box(val x0: Float, val y0: Float, val x1: Float, val y1: Float) {
    val width get() = x1 - x0
    val height get() = y1 - y0
}

/** A soft mask: probabilities in [0, 1], [height, width] row-major at the model's mask resolution. */
class SoftMask(val width: Int, val height: Int, val prob: FloatArray) {
    init {
        require(prob.size == width * height) { "mask ${width}x$height holds ${prob.size}" }
    }
}

/** One candidate instance, as the model scored it. */
data class SegInstance(
    val id: Int,
    val label: String,
    val score: Float,
    val box: Box,          // image pixels
    val mask: SoftMask,
)

/** One run: every candidate, unfiltered. */
data class SegResult(
    val imageWidth: Int,
    val imageHeight: Int,
    val prompt: String,
    val instances: List<SegInstance>,
    val presenceScore: Float,   // image-level "is the concept here at all"
    val backend: String,
    val millis: Double,
)

/**
 * An exemplar box for the concept search (SAM 3's PCS): positive "more like this", negative
 * "not this". Alone or with the text prompt; image pixels. (Points are not a concept prompt:
 * they go to [SegmentationBackend.click].)
 */
data class Exemplar(val box: Box, val positive: Boolean)

/** A click on the image: a tap is positive (the object), a long-press negative (not it). Image pixels. */
data class ClickPoint(val x: Float, val y: Float, val positive: Boolean)

/**
 * The click head's answer: K masks (3 for an ambiguous single point, else 1) as logits at
 * maskSize x maskSize (> 0: inside), each with the head's predicted IoU.
 */
class ClickResult(
    val imageWidth: Int,
    val imageHeight: Int,
    val maskSize: Int,
    val logits: List<FloatArray>,
    val iou: FloatArray,
    val objectScore: Float,   // logit, > 0: an object
    val millis: Double,
) {
    init {
        require(logits.size == iou.size && logits.all { it.size == maskSize * maskSize }) { "click: ${logits.size} masks, ${iou.size} IoU" }
    }

    /** The candidate SAM picks: the highest predicted IoU. */
    val best: Int get() = iou.indices.maxByOrNull { iou[it] } ?: 0

    /** Candidate [k] as probabilities (sigmoid of the logits): the host's mask threshold 0.5 is logit 0. */
    fun mask(k: Int): SoftMask = SoftMask(maskSize, maskSize, FloatArray(maskSize * maskSize) { 1f / (1f + kotlin.math.exp(-logits[k][it])) })
}

interface SegmentationBackend {
    /** Shown in the UI: "stub" or the model's name. */
    val name: String

    /** False for the synthetic stub; the UI says so. */
    val isReal: Boolean

    /** Null when ready; otherwise why the backend cannot run (the UI shows it). */
    val unavailableReason: String?

    /** False until [load] ran (the stub: always loaded). */
    val loaded: Boolean get() = true

    /** Loads the model (no-op for the stub). Blocking; call off the UI thread. */
    fun load(fp16: Boolean, onProgress: (String) -> Unit) {}

    /** Encodes the image once; later prompts on it reuse the features. Blocking. */
    fun setImage(image: RgbImage)

    /**
     * [setImage] with its stages announced as they start ("resize", then "vit_fpn"); the same
     * computation. Backends without stages just encode.
     */
    fun setImage(image: RgbImage, onStage: (String) -> Unit) = setImage(image)

    /** ms of the last staged encode's resize (CPU) and ViT + FPN (GPU); 0: unknown. */
    val lastPrepMs: Double get() = 0.0
    val lastVisionMs: Double get() = 0.0

    /** Runs the text concept on the current image. Blocking. */
    fun segment(prompt: String): SegResult

    /** True when [segment] takes [Exemplar] boxes (SAM 3's geometry encoder). */
    val supportsExemplars: Boolean get() = false

    /**
     * The concept with exemplar boxes, with the text or alone ([prompt] may be blank when
     * [exemplars] is not empty). No exemplars: [segment] (prompt). Blocking.
     */
    fun segment(prompt: String, exemplars: List<Exemplar>): SegResult =
        if (exemplars.isEmpty()) segment(prompt) else throw UnsupportedOperationException("$name takes no exemplar boxes")

    /** True when [click] works (SAM 3.1's interactive head). */
    val supportsClicks: Boolean get() = false

    /**
     * Points and / or a box on the current image (no re-encode). [maskInput]: a previous
     * candidate's logits to refine, or null. Blocking.
     */
    fun click(points: List<ClickPoint>, box: Box?, multimask: Boolean, maskInput: FloatArray?): ClickResult =
        throw UnsupportedOperationException("$name has no click head")

    /** ms of the last model load and image encode, as the backend measured them (0: unknown). */
    val lastLoadMs: Double get() = 0.0
    val lastImageMs: Double get() = 0.0

    /** Asks a running call to stop at its next checkpoint (any thread). */
    fun requestStop() {}

    fun close() {}
}


/**
 * The stages behind the result on screen, ms; null for a stage that did not run for it
 * (an image encoded once serves many prompts: its encode shows with the first one only).
 * [totalMs]: the wall time of those stages together, as the app saw it.
 */
data class VisionTimings(
    val loadMs: Double? = null,
    val imageMs: Double? = null,
    val promptMs: Double? = null,
    val clickMs: Double? = null,
    val totalMs: Double = 0.0,
)
