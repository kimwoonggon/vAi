/*=============================================================================
  Written by   (contributor)
  Engines      Chat on the models vAi already ports, behind one interface the
               JNI bridge and the CLI share. Each engine is the model's own
               code (net.h, <org>-weights.h, processing.h) driven the way its
               demo.cpp / examples/chat-* drive it: the same loader, prompt
               template, image preprocessing and end-of-turn ids. Nothing here
               re-implements a model.

                 gemma3-1b    Gemma 3 1B-it          (models/production/gemma3)
                 llama3-1b    Llama 3.2 1B-Instruct  (models/production/llama3)
                 qwen3vl-2b   Qwen3-VL 2B-Instruct   (models/experimental/qwen3vl)
                 lfm2vl-450m  LFM2.5-VL 450M         (models/experimental/lfm2vl)
                 smolvlm2-500m / smolvlm2-256m
                              SmolVLM2 Video-Instruct (models/experimental/smolvlm2)

               The conversation lives in the KV cache: each turn prefills only
               what was said since the last one (examples/chat-gemma3's scheme).
               Sampling is vAi's TopKSampling (top-k + temperature, on the GPU);
               a change of either re-records the command buffer.
=============================================================================*/

#ifndef VAI_APP_TEXT_ENGINES_H
#define VAI_APP_TEXT_ENGINES_H

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vai_app {

struct GenParams
{
    float temperature = 0.7f;    // <= 0: greedy (top-k 1)
    uint32_t topK = 40;          // 1..128 (TopKSampling::maxK)
    uint32_t maxNewTokens = 256;
};

struct GenStats
{
    uint32_t promptTokens = 0;
    uint32_t newTokens = 0;
    uint32_t contextUsed = 0;
    uint32_t contextMax = 0;
    double prefillMs = 0;
    double decodeMs = 0;
    std::string stopReason;           // eos | max_tokens | stopped | context_full
    std::vector<int> tokenIds;        // the generated ids (determinism checks)
};

// Called with every generated token's bytes (a piece may end mid UTF-8 character).
using TokenFn = std::function<void(const std::string& piece)>;
// Called at the load phases, so the UI can show where it is.
using ProgressFn = std::function<void(const std::string& stage)>;

struct Cancelled : std::runtime_error
{
    Cancelled()
    : std::runtime_error("cancelled")
    {
    }
};

class TextEngine
{
public:
    virtual ~TextEngine() = default;

    virtual const char* kind() const = 0;
    virtual bool acceptsImages() const = 0;
    virtual uint32_t maxImagesPerTurn() const = 0;

    // Forget the conversation: KV cache emptied, the sampler's draws back at their seed.
    virtual void reset() = 0;

    // One user turn (text, image files) and the streamed reply. `stop` is polled
    // between tokens; a stopped reply stays in the cache like a finished one.
    virtual GenStats generate(const std::string& userText, const std::vector<std::string>& imagePaths,
                              const GenParams& params, const TokenFn& onToken, const std::atomic<bool>& stop) = 0;

    double loadMs = 0;
};

// kind: one of the ids above. modelDir holds the checkpoint's *.safetensors and
// tokenizer.json, as downloaded from Hugging Face. fp16 false: FP32 weights and
// activations. Throws std::runtime_error (Cancelled when `cancel` is set during the load).
std::unique_ptr<TextEngine> createTextEngine(const std::string& kind, const std::string& modelDir, bool fp16,
                                             uint32_t maxContext, const ProgressFn& progress,
                                             const std::atomic<bool>& cancel);

// The kinds createTextEngine knows, comma separated.
std::string knownKinds();

// {"device":..., "vendorId":..., "driverId":..., "fp16":..., ...} for vAi's own device.
std::string vaiDeviceJson();

std::string jsonString(const std::string& text);

// After a model's engine is destroyed: frees the idle buffers the engine-wide
// readback pool (vai::Tensor, downloadToHost) still keeps for reuse. The model's own buffers went
// back with its net. Call on the engine thread (it waits the GPU idle). Bytes freed.
size_t releaseIdleGpuMemory();

// After an unload: what the shared pool kept for reuse (vkDestroyBuffer + vkFreeMemory each),
// and, when [noEngineAlive] (no net holds a descriptor set any more), the descriptor-set blocks;
// then the device idle. Every model's own buffers are already freed when its net is destroyed
// (its BufferPool frees all it holds; one VkDeviceMemory per buffer, no sub-allocator).
// Returns the pooled bytes freed.
size_t trimGpuMemory(bool noEngineAlive);

// The driver's compiled pipelines kept across launches (VkPipelineCache): seeds the device's
// cache from [path] (data from another driver, device or driver version is ignored) and keeps
// the path for savePipelineCache. Returns the bytes taken in, 0 when none.
size_t initPipelineCache(const std::string& path);
// Merges the file into the device's cache once, before the first model is built (each load
// calls it; the device is made by then). Returns the bytes taken in.
size_t takePipelineCache();
// Writes the cache to the path (temp file, then rename) when it holds more than the file did:
// after a run that compiled new pipelines. Returns the bytes written, 0 when unchanged or unset.
size_t savePipelineCache();

// {"sharedPoolPooledMiB":..,"sharedPoolAllocatedMiB":..,"descriptorSets":..,"descriptorBlocks":..}
std::string gpuPoolJson();

// What vAi's shared readback pool has allocated on the device and not freed, MiB.
double sharedPoolAllocatedMiB();

}   // namespace vai_app

#endif   // VAI_APP_TEXT_ENGINES_H
