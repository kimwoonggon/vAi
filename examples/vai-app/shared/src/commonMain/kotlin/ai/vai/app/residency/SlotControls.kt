/*=============================================================================
  Written by   (contributor)
  Residency    The tabs as the registry reaches them: what each holds, whether
               it is running, how to stop the run and how to free the model;
               and each tab's load asks the registry first.
=============================================================================*/

package ai.vai.app.residency

import ai.vai.app.asr.AsrViewModel
import ai.vai.app.chat.ChatViewModel
import ai.vai.app.chat.EngineState
import ai.vai.app.faceswap.FaceSwapViewModel
import ai.vai.app.model.ModelCatalog
import ai.vai.app.vision.VisionViewModel

class VisionSlot(private val vm: VisionViewModel) : SlotControl {
    override val slot = Slot.Vision
    override fun held() = if (vm.modelLoaded) Held(ModelCatalog.sam3, true) else null
    override fun busy() = (vm.busy && !vm.modelLoading) || vm.clicking
    override fun cancelRun() { vm.cancel(); vm.cancelBatch() }
    override suspend fun unload() = vm.releaseModel()
}

class FaceSwapSlot(private val vm: FaceSwapViewModel) : SlotControl {
    override val slot = Slot.FaceSwap
    override fun held() = if (vm.modelLoaded) Held(ModelCatalog.faceswap, FaceSwapViewModel.FP16) else null
    override fun busy() = vm.busy && !vm.modelLoading
    override fun cancelRun() = vm.cancel()
    override suspend fun unload() = vm.releaseModel()
}

class ChatSlot(override val slot: Slot, private val vm: ChatViewModel) : SlotControl {
    override fun held() = (vm.engineState as? EngineState.Ready)?.let { Held(vm.selected, it.fp16) }
    override fun busy() = vm.generating
    override fun cancelRun() = vm.stop()
    // Waits until the engine is closed (and the GPU memory given back), unlike the button's unload.
    override suspend fun unload(): Boolean = held()?.let { vm.releaseModel(it.spec.id, clearChat = false) } ?: true
}

class AsrSlot(private val vm: AsrViewModel) : SlotControl {
    override val slot = Slot.Asr
    override fun held() = if (vm.enginesLoaded) Held(ModelCatalog.qwen3asr_06b, true) else null
    override fun busy() = vm.recording || vm.transcribing
    override fun cancelRun() { vm.stop(); vm.cancelTranscription() }
    override suspend fun unload() = vm.releaseModel()
}

/** Connects the tabs to [r]: followed from here on, and every load asks first. */
fun ModelResidency.connect(vision: VisionViewModel, vlm: ChatViewModel, llm: ChatViewModel, asr: AsrViewModel?,
                           faceswap: FaceSwapViewModel? = null) {
    attach(VisionSlot(vision)); vision.beforeLoad = { spec, fp16 -> beforeLoad(Slot.Vision, spec, fp16) }
    attach(ChatSlot(Slot.Vlm, vlm)); vlm.beforeLoad = { spec, fp16 -> beforeLoad(Slot.Vlm, spec, fp16) }
    attach(ChatSlot(Slot.Llm, llm)); llm.beforeLoad = { spec, fp16 -> beforeLoad(Slot.Llm, spec, fp16) }
    asr?.let { a -> attach(AsrSlot(a)); a.beforeLoad = { spec, fp16 -> beforeLoad(Slot.Asr, spec, fp16) } }
    faceswap?.let { f -> attach(FaceSwapSlot(f)); f.beforeLoad = { spec, fp16 -> beforeLoad(Slot.FaceSwap, spec, fp16) } }
}
