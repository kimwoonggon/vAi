/*=============================================================================
  Written by   (contributor)
  Vision       The Vision tab's backend when SAM 3.1 may be installed while the
               app runs (Android: the Models tab's Prepare imports it):
                 installed      SAM 3.1, picked up at the next call (no restart)
                 not installed  unavailable, with the reason (the tab says so and
                                points to the Models tab); never silently a stub
                 stub           only when asked for (a debug flag), and then the
                                tab shows a STUB badge
               The last image is kept, so an image opened before SAM 3.1 was
               installed is encoded by it at the first prompt.
=============================================================================*/

package ai.vai.app.vision

class InstalledSam3Backend(
    modelDir: String,
    /** Non-null only under an explicit debug flag: used while SAM 3.1 is not installed. */
    private val debugStub: SegmentationBackend? = null,
) : SegmentationBackend {
    val native = NativeSam3Backend(modelDir)

    private val current: SegmentationBackend?
        get() = if (native.loaded || native.unavailableReason == null) native else debugStub

    private var lastImage: RgbImage? = null
    private var encodedBy: SegmentationBackend? = null
    private var encoded: RgbImage? = null

    override val name get() = current?.name ?: native.name
    override val isReal get() = current?.isReal ?: false
    override val unavailableReason get() = if (current == null) native.unavailableReason else null
    override val loaded get() = current?.loaded ?: false
    override val lastLoadMs get() = current?.lastLoadMs ?: 0.0
    override val lastImageMs get() = current?.lastImageMs ?: 0.0

    private fun active(): SegmentationBackend =
        current ?: throw IllegalStateException(native.unavailableReason ?: "SAM 3.1 is not installed")

    override fun load(fp16: Boolean, onProgress: (String) -> Unit) = active().load(fp16, onProgress)

    override val lastPrepMs get() = current?.lastPrepMs ?: 0.0
    override val lastVisionMs get() = current?.lastVisionMs ?: 0.0

    override fun setImage(image: RgbImage) = setImage(image) {}

    override fun setImage(image: RgbImage, onStage: (String) -> Unit) {
        lastImage = image
        val b = active()
        b.load(true) {}
        b.setImage(image, onStage)
        encodedBy = b
        encoded = image
    }

    override fun segment(prompt: String): SegResult = encodedBackend().segment(prompt)

    override val supportsExemplars get() = current?.supportsExemplars ?: false

    override fun segment(prompt: String, exemplars: List<Exemplar>): SegResult =
        encodedBackend().segment(prompt, exemplars)

    override val supportsClicks get() = current?.supportsClicks ?: false

    override fun click(points: List<ClickPoint>, box: Box?, multimask: Boolean, maskInput: FloatArray?): ClickResult =
        encodedBackend().click(points, box, multimask, maskInput)

    /** The active backend with the last image encoded (an image opened before SAM 3.1 was installed). */
    private fun encodedBackend(): SegmentationBackend {
        val b = active()
        val img = lastImage ?: throw IllegalStateException("no image set")
        if (encodedBy !== b || encoded !== img) {
            b.load(true) {}
            b.setImage(img)
            encodedBy = b
            encoded = img
        }
        return b
    }

    override fun requestStop() { current?.requestStop() }
    override fun close() {
        native.close()
        encodedBy = null   // a later call loads again and re-encodes the image
        encoded = null
    }
}
