/*=============================================================================
  Written by   (contributor)
  ASR          The voice tab's engines from the installed catalog models:
               Silero VAD and Qwen3-ASR open from their model folders through
               the platform's openers (the native ones in libvai_app). Each
               says why it cannot run when it cannot: its model is not
               installed, or this build has no engine for it ([vad] / [asr]
               null); without the ASR, segments are shown without text.
=============================================================================*/

package ai.vai.app.asr

import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.ModelStore

class CatalogAsrProvider(
    private val store: ModelStore,
    /** Opens Silero VAD from its model folder, or null when this build has none. */
    private val vad: ((dir: String, backend: VadBackend) -> VadEngine)? = null,
    /** Opens Qwen3-ASR from its model folder, or null when this build has none. */
    private val asr: ((dir: String, fp16: Boolean) -> AsrEngine)? = null,
    /** Opens CAM++ (diarization) from its model folder, or null when this build has none. */
    private val speaker: ((dir: String, gpu: Boolean, fp16: Boolean) -> SpeakerEngine)? = null,
) : AsrEngineProvider {
    private fun missing(spec: ModelSpec) = spec.files.isEmpty() || !store.state(spec).complete

    override fun vadUnavailable(): AsrUnavailable? = when {
        missing(ModelCatalog.sileroVad) -> AsrUnavailable.ModelsMissing(listOf(ModelCatalog.sileroVad.id))
        vad == null -> AsrUnavailable.EngineMissing
        else -> null
    }

    override fun asrUnavailable(): AsrUnavailable? = when {
        missing(ModelCatalog.qwen3asr_06b) -> AsrUnavailable.ModelsMissing(listOf(ModelCatalog.qwen3asr_06b.id))
        asr == null -> AsrUnavailable.EngineMissing
        else -> null
    }

    override fun openVad(backend: VadBackend): VadEngine =
        (vad ?: throw IllegalStateException("Silero VAD is not in this build"))(store.dir(ModelCatalog.sileroVad), backend)

    override fun speakerUnavailable(): AsrUnavailable? = when {
        missing(ModelCatalog.campplus) -> AsrUnavailable.ModelsMissing(listOf(ModelCatalog.campplus.id))
        speaker == null -> AsrUnavailable.EngineMissing
        else -> null
    }

    override fun openSpeaker(gpu: Boolean, fp16: Boolean): SpeakerEngine =
        (speaker ?: throw IllegalStateException("CAM++ is not in this build"))(store.dir(ModelCatalog.campplus), gpu, fp16)

    override fun openAsr(fp16: Boolean): AsrEngine =
        (asr ?: throw IllegalStateException("Qwen3-ASR is not in this build"))(store.dir(ModelCatalog.qwen3asr_06b), fp16)
}
