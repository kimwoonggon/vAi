/*=============================================================================
  Written by   (contributor)
  ASR          The microphone, per platform: 16 kHz mono PCM16 in chunks on
               the platform's own thread (Android AudioRecord with the
               VOICE_RECOGNITION source, desktop Java Sound). Nothing is
               written to disk. Audio files the user picks are read by
               [decodeAudioFile] into the same 16 kHz floats.
=============================================================================*/

package ai.vai.app.asr

interface AudioInput {
    /** Whether the microphone may be used now (Android: RECORD_AUDIO granted). */
    fun hasPermission(): Boolean = true

    /** Asks for the permission (Android shows its dialog); the answer comes back later. */
    fun requestPermission(onResult: (Boolean) -> Unit) = onResult(true)

    /**
     * Starts recording; [onPcm] gets 16 kHz mono samples (count valid entries) on the audio
     * thread until [stop]. Returns an error text instead of starting when it cannot.
     */
    fun start(onPcm: (samples: ShortArray, count: Int) -> Unit, onError: (String) -> Unit): String?

    fun stop()
}

/** No microphone (tests, or a platform without one). */
object NoAudioInput : AudioInput {
    override fun start(onPcm: (ShortArray, Int) -> Unit, onError: (String) -> Unit) = "no microphone on this platform"
    override fun stop() {}
}
