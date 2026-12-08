/*=============================================================================
  Written by   (contributor)
  3D           SplatRenderer on libvai_app (native/src/splat_engine.h): vAi's
               compute splat renderer. Calls block; run them on the engine
               thread like every other vAi call.
=============================================================================*/

package ai.vai.app.object3d

import ai.vai.app.engine.VaiNative

object NativeSplatRenderer : SplatRenderer {
    override val unavailableReason: String? get() = VaiNative.loadError

    override fun load(plyPath: String): SplatScene = Scene(VaiNative.splatLoadPly(plyPath))

    /** A scene from the renderer's raw arrays (tests, synthetic clouds). */
    fun load(means: FloatArray, scales: FloatArray, quats: FloatArray, opacities: FloatArray, colors: FloatArray): SplatScene =
        Scene(VaiNative.splatLoadArrays(means, scales, quats, opacities, colors))

    /** The native session's numbers: [last ms, sessions built, tile-pair capacity, pairs needed]. */
    interface Stats { fun stats(): DoubleArray }

    private class Scene(private var handle: Long) : SplatScene, Stats {
        override fun stats(): DoubleArray = if (handle == 0L) DoubleArray(4) else VaiNative.splatStats(handle)

        override val bounds: SplatBounds = VaiNative.splatBounds(handle).let { b ->
            SplatBounds(b[0].toInt(), b.copyOfRange(1, 4), b.copyOfRange(4, 7), b.copyOfRange(7, 10), b[10])
        }

        override fun render(camera: FloatArray, width: Int, height: Int, background: SplatBackground): IntArray {
            check(handle != 0L) { "splat scene closed" }
            return VaiNative.splatRender(handle, camera, width, height, background.ordinal)
        }

        override val lastMs: Double get() = if (handle == 0L) 0.0 else VaiNative.splatLastMs(handle)

        override fun close() {
            if (handle != 0L) VaiNative.splatUnload(handle)
            handle = 0L
        }
    }
}
