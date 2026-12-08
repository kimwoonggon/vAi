/*=============================================================================
  Written by   (contributor)
  Vision       SAM 3.1 through libvai_app, for every JVM target (desktop and
               Android): loads on first use (FP16), the image's ViT + FPN once
               per image, then each prompt on the cached features.
=============================================================================*/

package ai.vai.app.vision

import ai.vai.app.engine.NativeListener
import ai.vai.app.engine.VaiNative
import ai.vai.app.model.Sam3Preparer
import java.io.File

/**
 * SAM 3.1 through libvai_app (native/src/sam3_engine.h on sam3::Detector):
 *   load        sam3Load(dir, fp16)              Detector(ModelConfig::sam3(), Fp16|Fp32),
 *                                                load(Checkpoint(dir)), Tokenizer(dir/tokenizer.json)
 *   setImage    sam3SetImage(argb, w, h)         ViT + FPN on the RGB pixels, cached
 *   click       sam3Click(points, labels, box, multimask, maskInput)   Detector::click: the
 *                                                interactive head on the cached image
 *   segment     sam3Segment(prompt, FLOOR)       Detector::segment: score = sigmoid(logit) x
 *                                                sigmoid(presence), box = xyxy pixels,
 *                                                mask = sigmoid(logits) at 288 x 288
 *   segment     sam3SegmentExemplars(prompt, boxes, labels, FLOOR)   the same with
 *               (exemplars)                      exemplar boxes (the geometry encoder); the
 *                                                prompt may be blank
 * Every query above FLOOR comes back, so the confidence and mask-threshold sliders keep
 * re-filtering on the host (Detector::results would binarize at full size per call). Calls
 * block: the view-model makes them on the engine thread.
 */
class NativeSam3Backend(private val modelDir: String, private val fp16Default: Boolean = true) : SegmentationBackend {
    override val name = "SAM 3.1"
    override val isReal = true
    override val unavailableReason: String?
        get() = VaiNative.loadError
            ?: if (Sam3Preparer.REQUIRED.all { File(modelDir, it).isFile }) null
            else "SAM 3.1 is not installed in $modelDir (Models tab: Prepare)"

    private var handle = 0L
    private var width = 0
    private var height = 0

    /** ms of the last load / image encode (diagnostics, tests). */
    var loadMs = 0.0
        private set
    var imageMs = 0.0
        private set
    override var lastPrepMs = 0.0
        private set
    override var lastVisionMs = 0.0
        private set

    override val loaded get() = handle != 0L
    override val lastLoadMs get() = loadMs
    override val lastImageMs get() = imageMs

    override fun load(fp16: Boolean, onProgress: (String) -> Unit) {
        if (handle != 0L) return
        unavailableReason?.let { throw IllegalStateException(it) }
        VaiNative.stop(false)
        handle = VaiNative.sam3Load(modelDir, fp16, object : NativeListener {
            override fun onProgress(stage: String) = onProgress(stage)
        })
        loadMs = VaiNative.sam3LoadMs(handle)
    }

    override fun setImage(image: RgbImage) = setImage(image) {}

    override fun setImage(image: RgbImage, onStage: (String) -> Unit) {
        load(fp16Default) {}
        val ms = VaiNative.sam3SetImageStaged(handle, image.argb, image.width, image.height, object : NativeListener {
            override fun onProgress(stage: String) = onStage(stage)
        })
        lastPrepMs = ms[0]; lastVisionMs = ms[1]; imageMs = ms[2]
        width = image.width
        height = image.height
    }

    override fun segment(prompt: String): SegResult {
        check(handle != 0L && width > 0) { "SAM 3.1: no image set" }
        return Sam3Packed.parse(VaiNative.sam3Segment(handle, prompt, FLOOR), width, height, prompt, name)
    }

    override val supportsExemplars get() = true

    override fun segment(prompt: String, exemplars: List<Exemplar>): SegResult {
        if (exemplars.isEmpty()) return segment(prompt)
        check(handle != 0L && width > 0) { "SAM 3.1: no image set" }
        val boxes = FloatArray(exemplars.size * 4) {
            val b = exemplars[it / 4].box
            when (it % 4) { 0 -> b.x0; 1 -> b.y0; 2 -> b.x1; else -> b.y1 }
        }
        val labels = IntArray(exemplars.size) { if (exemplars[it].positive) 1 else 0 }
        val text = prompt.trim()
        return Sam3Packed.parse(VaiNative.sam3SegmentExemplars(handle, text, boxes, labels, FLOOR), width, height, text, name)
    }

    override val supportsClicks get() = true

    override fun click(points: List<ClickPoint>, box: Box?, multimask: Boolean, maskInput: FloatArray?): ClickResult {
        check(handle != 0L && width > 0) { "SAM 3.1: no image set" }
        val xy = FloatArray(points.size * 2) { if (it % 2 == 0) points[it / 2].x else points[it / 2].y }
        val labels = IntArray(points.size) { if (points[it].positive) 1 else 0 }
        val b = box?.let { floatArrayOf(it.x0, it.y0, it.x1, it.y1) }
        return Sam3Packed.parseClick(VaiNative.sam3Click(handle, xy, labels, b, multimask, maskInput), width, height)
    }

    override fun requestStop() = VaiNative.stop(true)

    override fun close() {
        if (handle != 0L) VaiNative.sam3Unload(handle)
        handle = 0L
        width = 0
        height = 0
    }

    companion object {
        /**
         * The lowest score handed to the host: the confidence slider filters above it. Lower would
         * copy up to 200 masks of 288 x 288 per prompt (66 MB) for instances nobody keeps.
         */
        const val FLOOR = 0.05f
    }
}
