/*=============================================================================
  Written by   (contributor)
  ASR          VadEngine on libvai_app's Silero VAD (native/src/vad_engine.h):
               the port in models/experimental/silerovad, on vAi or on its
               CPU fallback. The GPU one is called on the app's vAi thread.
=============================================================================*/

package ai.vai.app.asr

import ai.vai.app.engine.VaiNative

class NativeVad(dir: String, val backend: VadBackend) : VadEngine {
    private var handle = VaiNative.vadLoad(dir, backend == VadBackend.GPU)
    val loadMs: Double = VaiNative.vadLoadMs(handle)

    override val usesEngineThread: Boolean get() = backend == VadBackend.GPU

    override fun probability(frame: FloatArray): Float = VaiNative.vadProbability(handle, frame)

    override fun reset() = VaiNative.vadReset(handle)

    override fun close() {
        if (handle != 0L) VaiNative.vadUnload(handle)
        handle = 0
    }

    companion object {
        /** The opener for [CatalogAsrProvider]; null when libvai_app is not loaded. */
        val opener: ((String, VadBackend) -> VadEngine)?
            get() = if (VaiNative.available) { dir, b -> NativeVad(dir, b) } else null
    }
}
