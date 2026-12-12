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

    /** The resource monitor's native numbers into [out] (5): resident MiB, footprint MiB, vAi pool MiB, VK budget usage MiB, budget MiB (NaN: no extension). */
    external fun resourceSample(out: DoubleArray)
    /**
     * Gives idle GPU memory back to the system: the buffers vAi's shared pool keeps for reuse
     * and, when no model is loaded or loading, the descriptor-set blocks; the device idle first.
     * Every unload already does this; for the system's memory pressure. Returns the bytes freed.
     */
    external fun vaiTrimMemory(): Long
    /**
     * Seeds the GPU pipeline cache from [path] (compiled shaders from earlier launches; another
     * driver's or version's data is ignored) and saves it there after each run that compiled
     * new ones (merged at the first load). Call once at start. Returns the file's size.
     */
    external fun pipelineCacheInit(path: String): Long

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

    /** The same encode in stages: listener.onProgress("resize" / "vit_fpn") as each starts; [prepMs, visionMs, totalMs]. */
    external fun sam3SetImageStaged(handle: Long, argb: IntArray, width: Int, height: Int, listener: NativeListener?): DoubleArray

    /**
     * One prompt on the current image: presence, maskSize, n, promptMs, then n x (query, score,
     * x0, y0, x1, y1) in image pixels, then n x maskSize^2 mask probabilities; score >= floor.
     */
    external fun sam3Segment(handle: Long, prompt: String, floor: Float): FloatArray

    /**
     * The same with exemplar boxes: boxes x0, y0, x1, y1 per box (image pixels), labels 1
     * positive / 0 negative; prompt may be empty when boxes are given. Packed as sam3Segment.
     */
    external fun sam3SegmentExemplars(handle: Long, prompt: String, boxes: FloatArray, labels: IntArray, floor: Float): FloatArray

    /** K, maskSize, objectScore, ms, iou[K], logits[K * maskSize^2]; box / maskInput may be null. */
    external fun sam3Click(handle: Long, points: FloatArray, labels: IntArray, box: FloatArray?,
                           multimask: Boolean, maskInput: FloatArray?): FloatArray

    /** Silero VAD from a folder with model.safetensors; gpu: vAi (this engine thread), else the CPU fallback. */
    external fun vadLoad(modelDir: String, gpu: Boolean): Long
    external fun vadLoadMs(handle: Long): Double
    /** One 512-sample 16 kHz frame's speech probability (context and state kept inside). */
    external fun vadProbability(handle: Long, frame: FloatArray): Float
    external fun vadReset(handle: Long)
    external fun vadUnload(handle: Long)

    /** Qwen3-ASR from a folder with model.safetensors and tokenizer.json; handle > 0. */
    external fun asrLoad(modelDir: String, fp16: Boolean): Long
    external fun asrLoadMs(handle: Long): Double
    /**
     * One pass over 16 kHz mono samples; language "Korean", "English" or "" (detect). The
     * transcript so far goes to listener.onToken (UTF-8). Returns "language\nstats\ntext", stats
     * audioMs,encoderMs,firstTokenMs,firstTextMs,decodeMs,totalMs,generated,stopped.
     */
    external fun asrTranscribe(handle: Long, audio: FloatArray, language: String, listener: NativeListener?): String
    /**
     * Incremental streaming of one segment (qwen3asr::StreamingSession). Poll and finish return
     * "updated,revisions,segmentSec\nlanguage\nstats\nstable\u0001tentative" (stats as
     * [asrTranscribe]'s); listener.onToken gets the text so far with \u0001 where stable ends.
     */
    external fun asrStreamBegin(handle: Long, language: String)
    external fun asrStreamPush(handle: Long, audio: FloatArray)
    external fun asrStreamPoll(handle: Long, listener: NativeListener?): String
    external fun asrStreamFinish(handle: Long, listener: NativeListener?): String
    external fun asrCancel(handle: Long)
    external fun asrUnload(handle: Long)

    // ---- 3D Gaussian splats (native/src/splat_engine.h): the 3D viewer -----------------------

    /** A standard binary 3DGS PLY; a scene handle > 0. */
    external fun splatLoadPly(path: String): Long
    /** means [N,3], log scales [N,3], quats (w, x, y, z) [N,4], logit opacities [N], SH-0 colours [N,3]. */
    external fun splatLoadArrays(means: FloatArray, scales: FloatArray, quats: FloatArray, opacities: FloatArray, colors: FloatArray): Long
    /** [count, lo xyz, hi xyz, center xyz, radius]. */
    external fun splatBounds(handle: Long): FloatArray
    /** ARGB [height * width] for camera[20] (world-to-camera 4x4 row-major, OpenCV axes; fx, fy, cx, cy); background 0 white, 1 black, 2 checker. */
    external fun splatRender(handle: Long, camera: FloatArray, width: Int, height: Int, background: Int): IntArray
    external fun splatLastMs(handle: Long): Double
    /** [last ms, sessions built, tile-pair capacity, pairs the last view needed, gpu ms, host ms, build ms]. */
    external fun splatStats(handle: Long): DoubleArray
    external fun splatUnload(handle: Long)

    // Face swap (native/src/faceswap_engine.h): SCRFD-10G + SimSwap 224.
    /** dir: the folder convert-checkpoint.py made (insightface/scrfd, simswap/netarc, simswap/generator). */
    external fun faceswapLoad(modelDir: String, fp16: Boolean, listener: NativeListener?): Long
    external fun faceswapUnload(handle: Long)
    /** ms, n, then n x 16: score, box[4], kps[10], turn. */
    external fun faceswapDetect(handle: Long, argb: IntArray, width: Int, height: Int): FloatArray
    /** ms, found (0 / 1), then (found) face[16], latent[512]. */
    external fun faceswapIdentity(handle: Long, argb: IntArray, width: Int, height: Int): FloatArray
    /** The photo with the faces (n x 16, as faceswapDetect packs them) swapped to latent; ARGB, the same size. */
    external fun faceswapSwap(handle: Long, argb: IntArray, width: Int, height: Int, latent: FloatArray, faces: FloatArray): IntArray
    /** load, detect, identity, align, generator, paste, swap total (ms), faces swapped. */
    external fun faceswapTimings(handle: Long): DoubleArray
}
