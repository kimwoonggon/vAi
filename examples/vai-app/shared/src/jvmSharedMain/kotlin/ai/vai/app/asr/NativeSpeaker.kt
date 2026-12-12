/*=============================================================================
  Written by   (contributor)
  ASR          SpeakerEngine on libvai_app's CAM++ (native/src/speaker_engine.h):
               the port in models/experimental/campplus on vAi, called on the
               app's vAi thread.
=============================================================================*/

package ai.vai.app.asr

import ai.vai.app.engine.VaiNative

class NativeSpeaker(dir: String, fp16: Boolean) : SpeakerEngine {
    private var handle = VaiNative.speakerLoad(dir, fp16)
    val loadMs: Double = VaiNative.speakerLoadMs(handle)

    override fun embed(samples: FloatArray): FloatArray = VaiNative.speakerEmbed(handle, samples)

    override val lastMs: Double get() = VaiNative.speakerLastMs(handle)

    override fun close() {
        if (handle != 0L) VaiNative.speakerUnload(handle)
        handle = 0
    }

    companion object {
        /** The opener for [CatalogAsrProvider]; null when libvai_app is not loaded. */
        val opener: ((String, Boolean) -> SpeakerEngine)?
            get() = if (VaiNative.available) { dir, fp16 -> NativeSpeaker(dir, fp16) } else null
    }
}
