/*=============================================================================
  Written by   (contributor)
  ASR          SpeakerEngine on libvai_app's CAM++ (native/src/speaker_engine.h):
               the port in models/experimental/campplus on vAi (called on the
               app's vAi thread), or its CPU fallback.
=============================================================================*/

package ai.vai.app.asr

import ai.vai.app.engine.VaiNative

class NativeSpeaker(dir: String, val gpu: Boolean, fp16: Boolean) : SpeakerEngine {
    private var handle = VaiNative.speakerLoad(dir, gpu, fp16)
    val loadMs: Double = VaiNative.speakerLoadMs(handle)

    override fun embed(samples: FloatArray): FloatArray = VaiNative.speakerEmbed(handle, samples)

    override val lastMs: Double get() = VaiNative.speakerLastMs(handle)

    override val usesEngineThread: Boolean get() = gpu

    override fun close() {
        if (handle != 0L) VaiNative.speakerUnload(handle)
        handle = 0
    }

    companion object {
        /** The opener for [CatalogAsrProvider]; null when libvai_app is not loaded. */
        val opener: ((String, Boolean, Boolean) -> SpeakerEngine)?
            get() = if (VaiNative.available) { dir, gpu, fp16 -> NativeSpeaker(dir, gpu, fp16) } else null
    }
}
