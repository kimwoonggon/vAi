/*=============================================================================
  Written by   (contributor)
  JNI          libvai_app (native/src/vai_app_jni.cpp). Every call blocks and
               is meant for the app's one engine thread; failures come back as
               RuntimeException with the C++ message. The same declarations
               serve Android later (they use nothing desktop-only).
=============================================================================*/

package ai.vai.app.engine

/** Callbacks from native code; the JNI side looks these two methods up by name. */
interface NativeListener {
    fun onProgress(stage: String) {}
    fun onToken(bytes: ByteArray) {}
}

object VaiNative {
    /** Null when the library loaded; otherwise why not (the UI shows it). */
    val loadError: String? = try {
        System.loadLibrary("vai_app")
        null
    } catch (e: Throwable) {
        "libvai_app not loaded (${e.message ?: e}); build it with tools/build_native.sh"
    }

    val available get() = loadError == null

    external fun buildInfo(): String
    external fun vulkanInfo(): String
    external fun vaiDeviceInfo(): String
    external fun processMemory(): String

    /** Asks a running load / generation to stop at its next token or phase (any thread). */
    external fun stop(on: Boolean)

    /** Loads a text model (kind = ModelSpec.id); returns a handle > 0. */
    external fun textLoad(kind: String, modelDir: String, fp16: Boolean, maxContext: Int, listener: NativeListener?): Long
    external fun textLoadMs(handle: Long): Double
    external fun textUnload(handle: Long)
    external fun textReset(handle: Long)

    /** One user turn; tokens stream to listener.onToken; returns the statistics as JSON. */
    external fun textGenerate(
        handle: Long,
        text: String,
        imagePaths: Array<String>,
        temperature: Float,
        topK: Int,
        maxTokens: Int,
        listener: NativeListener?,
    ): String

    /** Loads SAM 3.1 from a prepare-assets.py folder (model.safetensors, tokenizer.json); handle > 0. */
    external fun sam3Load(modelDir: String, fp16: Boolean, listener: NativeListener?): Long
    external fun sam3LoadMs(handle: Long): Double
    external fun sam3Unload(handle: Long)

    /** ViT + FPN on the image (cached for the next prompts); milliseconds. */
    external fun sam3SetImage(handle: Long, argb: IntArray, width: Int, height: Int): Double

    /**
     * One prompt on the current image: presence, maskSize, n, promptMs, then n x (query, score,
     * x0, y0, x1, y1) in image pixels, then n x maskSize^2 mask probabilities; score >= floor.
     */
    external fun sam3Segment(handle: Long, prompt: String, floor: Float): FloatArray

    /** K, maskSize, objectScore, ms, iou[K], logits[K * maskSize^2]; box / maskInput may be null. */
    external fun sam3Click(handle: Long, points: FloatArray, labels: IntArray, box: FloatArray?,
                           multimask: Boolean, maskInput: FloatArray?): FloatArray
}
