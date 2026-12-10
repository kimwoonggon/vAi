/*=============================================================================
  Written by   (contributor)
  Engines      text_engines.h. One ChatEngine per model; the per-model parts
               (net, loader, template, images) follow that model's demo.cpp
               and examples/chat-* line for line.
=============================================================================*/

#include "text_engines.h"
#include "eva_optional.h"

#include <fstream>
#include <mutex>
#include <iterator>
#include "vai/engine/tensor.h"
#include "vai/nodes/common.h"

#include "models/experimental/lfm2vl/liquid-weights.h"
#include "models/experimental/lfm2vl/net.h"
#include "models/experimental/lfm2vl/processing.h"
#include "models/experimental/qwen3vl/net.h"
#include "models/experimental/qwen3vl/processing.h"
#include "models/experimental/qwen3vl/qwen-weights.h"
#include "models/experimental/smolvlm2/huggingface-weights.h"
#include "models/experimental/smolvlm2/net.h"
#include "models/experimental/smolvlm2/processing.h"
#include "models/production/gemma3/google-weights.h"
#include "models/production/gemma3/net.h"
#include "models/production/gemma3/processing.h"
#include "models/production/llama3/meta-weights.h"
#include "models/production/llama3/net.h"
#include "vai/utils/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <filesystem>

using namespace vai;
namespace gemma3 = model::production::gemma3;
namespace llama3 = model::production::llama3;
namespace qwen3vl = model::experimental::qwen3vl;
namespace lfm2vl = model::experimental::lfm2vl;
namespace smolvlm2 = model::experimental::smolvlm2;

namespace vai_app {

std::string jsonString(const std::string& text)
{
    std::string out = "\"";
    for (char c : text)
    {
        switch (c)
        {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) >= 0x20)
                out += c;
        }
    }
    return out + "\"";
}

namespace {

double msSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void checkpoint(const std::atomic<bool>& cancel, const ProgressFn& progress, const std::string& stage)
{
    if (cancel.load())
        throw Cancelled();
    if (progress)
        progress(stage);
}

std::string requireFile(const std::string& dir, const char* name)
{
    const std::filesystem::path path = std::filesystem::path(dir) / name;
    if (!std::filesystem::exists(path))
        throw std::runtime_error(std::string("missing ") + name + " in " + dir);
    return path.string();
}

std::vector<int> pieceIds(const utils::Tokenizer& tokenizer, std::initializer_list<const char*> names)
{
    std::vector<int> ids;
    for (const char* name : names)
    {
        const int id = tokenizer.pieceToId(name);
        if (id >= 0)
            ids.push_back(id);
    }
    if (ids.empty())
        throw std::runtime_error("tokenizer has none of the end-of-turn tokens");
    return ids;
}

NeuralNetConfig netConfig(bool fp16)
{
    NeuralNetConfig cfg;
    cfg.wDefaultDtype = fp16 ? Dtype::Fp16 : Dtype::Fp32;
    cfg.oDefaultDtype = fp16 ? Dtype::Fp16 : Dtype::Fp32;
    return cfg;
}


/////////////////////////////////////////////////////////////////////////////////////////
// ChatEngine - the turn loop every model shares (examples/chat-gemma3's ChatSession):
// prefill the turn's delta on top of the cache, decode until an end-of-turn id.
/////////////////////////////////////////////////////////////////////////////////////////
template <typename NetT>
class ChatEngine : public TextEngine
{
protected:
    std::unique_ptr<NetT> net_;
    std::unique_ptr<utils::Tokenizer> tokenizer_;
    std::vector<int> eogIds_;
    uint32_t maxContext_ = 0;
    uint32_t tokensSoFar_ = 0;
    bool firstTurn_ = true;
    float temperature_ = -1.0f;
    uint32_t topK_ = 0;

    // The text of one user turn, the reply opened. Not first: the previous reply's
    // end-of-turn was sampled but never fed, so the delta closes it first.
    virtual std::string turnText(const std::string& userText, uint32_t imageCount, bool firstTurn) = 0;
    // Prefill the encoded turn and its images; the first reply token in *out.
    virtual void prefillTurn(const std::string& text, const std::vector<std::string>& imagePaths,
                             std::vector<int>& tokens, Tensor* out) = 0;

    void setSampling(const GenParams& params)
    {
        const bool greedy = params.temperature <= 0.0f;
        const float temperature = greedy ? 1.0f : params.temperature;
        const uint32_t k = greedy ? 1u : std::clamp(params.topK, 1u, node::TopKSampling::maxK);
        if (temperature == temperature_ && k == topK_)
            return;
        net_->sync();
        net_->topkSampling.config_.temperature = temperature;
        net_->topkSampling.config_.k = k;
        net_->invalidateCommandBuffer();   // push constants and the pipeline are recorded
        temperature_ = temperature;
        topK_ = k;
    }

public:
    void reset() override
    {
        net_->resetCache();
        net_->sync();
        net_->topkSampling.rewind();
        tokensSoFar_ = 0;
        firstTurn_ = true;
    }

    GenStats generate(const std::string& userText, const std::vector<std::string>& imagePaths,
                      const GenParams& params, const TokenFn& onToken, const std::atomic<bool>& stop) override
    {
        if (!imagePaths.empty() && !acceptsImages())
            throw std::runtime_error(std::string(kind()) + " takes no images");
        if (imagePaths.size() > maxImagesPerTurn())
            throw std::runtime_error("at most " + std::to_string(maxImagesPerTurn()) + " images per turn");

        setSampling(params);

        GenStats stats;
        stats.contextMax = maxContext_;

        const std::string text = turnText(userText, uint32_t(imagePaths.size()), firstTurn_);
        std::vector<int> tokens;
        Tensor outToken;

        auto t0 = std::chrono::steady_clock::now();
        // The encoded length is only known once encoded; prefillTurn checks it first.
        prefillTurn(text, imagePaths, tokens, &outToken);
        stats.prefillMs = msSince(t0);
        stats.promptTokens = uint32_t(tokens.size());
        tokensSoFar_ += uint32_t(tokens.size());
        firstTurn_ = false;

        int next = int(outToken.getData<uint32_t>()[0]);
        auto t1 = std::chrono::steady_clock::now();
        stats.stopReason = "eos";
        while (std::find(eogIds_.begin(), eogIds_.end(), next) == eogIds_.end())
        {
            stats.tokenIds.push_back(next);
            ++stats.newTokens;
            if (onToken)
                onToken(tokenizer_->decode({ next }));
            if (stop.load())
            {
                stats.stopReason = "stopped";
                break;
            }
            if (stats.newTokens >= params.maxNewTokens)
            {
                stats.stopReason = "max_tokens";
                break;
            }
            if (tokensSoFar_ + 1 > maxContext_)
            {
                stats.stopReason = "context_full";
                break;
            }
            net_->decode(&outToken);
            ++tokensSoFar_;
            next = int(outToken.getData<uint32_t>()[0]);
        }
        stats.decodeMs = msSince(t1);
        stats.contextUsed = tokensSoFar_;
        return stats;
    }

protected:
    std::vector<int> encodeChecked(const std::string& text)
    {
        std::vector<int> ids = tokenizer_->encode(text);
        if (tokensSoFar_ + ids.size() + 1 > maxContext_)
            throw std::runtime_error("context full: " + std::to_string(tokensSoFar_) + " + " +
                                     std::to_string(ids.size()) + " tokens > " + std::to_string(maxContext_) +
                                     " (start a new chat)");
        return ids;
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Gemma 3 1B-it (examples/chat-gemma3)
/////////////////////////////////////////////////////////////////////////////////////////
class Gemma3Engine : public ChatEngine<gemma3::Net>
{
public:
    Gemma3Engine(const std::string& dir, bool fp16, uint32_t maxContext, const ProgressFn& progress,
                 const std::atomic<bool>& cancel)
    {
        checkpoint(cancel, progress, "tokenizer");
        tokenizer_ = std::make_unique<utils::Tokenizer>(requireFile(dir, "tokenizer.json"));
        eogIds_ = pieceIds(*tokenizer_, { "<eos>", "<end_of_turn>" });
        checkpoint(cancel, progress, "net");
        net_ = std::make_unique<gemma3::Net>(netConfig(fp16), gemma3::ModelConfig::_1B(),
                                             gemma3::RuntimeConfig{ .maxRuntimeContext = maxContext });
        maxContext_ = net_->maxRuntimeContext;
        checkpoint(cancel, progress, "weights");
        gemma3::google::loadWeights(*net_, Checkpoint(dir));
    }
    const char* kind() const override { return "gemma3-1b"; }
    bool acceptsImages() const override { return false; }
    uint32_t maxImagesPerTurn() const override { return 0; }

protected:
    std::string turnText(const std::string& userText, uint32_t, bool firstTurn) override
    {
        return std::string(firstTurn ? "<bos>" : "<end_of_turn>\n") + "<start_of_turn>user\n" + userText +
               "<end_of_turn>\n<start_of_turn>model\n";
    }
    void prefillTurn(const std::string& text, const std::vector<std::string>&, std::vector<int>& tokens,
                     Tensor* out) override
    {
        tokens = encodeChecked(text);
        Tensor in = Tensor({ uint32_t(tokens.size()) }).setData(tokens.data());
        net_->prefill(Tensor{}, in, out);
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Llama 3.2 1B-Instruct (examples/chat-llama3)
/////////////////////////////////////////////////////////////////////////////////////////
class Llama3Engine : public ChatEngine<llama3::Net>
{
public:
    Llama3Engine(const std::string& dir, bool fp16, uint32_t maxContext, const ProgressFn& progress,
                 const std::atomic<bool>& cancel)
    {
        checkpoint(cancel, progress, "tokenizer");
        tokenizer_ = std::make_unique<utils::Tokenizer>(requireFile(dir, "tokenizer.json"));
        eogIds_ = pieceIds(*tokenizer_, { "<|end_of_text|>", "<|eom_id|>", "<|eot_id|>" });
        checkpoint(cancel, progress, "net");
        net_ = std::make_unique<llama3::Net>(netConfig(fp16), llama3::ModelConfig::_3_2_1B(),
                                             llama3::RuntimeConfig{ .maxRuntimeContext = maxContext });
        maxContext_ = net_->maxRuntimeContext;
        checkpoint(cancel, progress, "weights");
        llama3::meta::loadWeights(*net_, Checkpoint(dir));
    }
    const char* kind() const override { return "llama3-1b"; }
    bool acceptsImages() const override { return false; }
    uint32_t maxImagesPerTurn() const override { return 0; }

protected:
    std::string turnText(const std::string& userText, uint32_t, bool firstTurn) override
    {
        return std::string(firstTurn ? "<|begin_of_text|>" : "<|eot_id|>") +
               "<|start_header_id|>user<|end_header_id|>\n\n" + userText +
               "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
    }
    void prefillTurn(const std::string& text, const std::vector<std::string>&, std::vector<int>& tokens,
                     Tensor* out) override
    {
        tokens = encodeChecked(text);
        Tensor in = Tensor({ uint32_t(tokens.size()) }).setData(tokens.data());
        net_->prefill(in, out);
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Qwen3-VL 2B-Instruct (models/experimental/qwen3vl/demo.cpp)
/////////////////////////////////////////////////////////////////////////////////////////
class Qwen3VlEngine : public ChatEngine<qwen3vl::Net>
{
public:
    Qwen3VlEngine(const std::string& dir, bool fp16, uint32_t maxContext, const ProgressFn& progress,
                  const std::atomic<bool>& cancel)
    {
        checkpoint(cancel, progress, "tokenizer");
        tokenizer_ = std::make_unique<utils::Tokenizer>(requireFile(dir, "tokenizer.json"));
        eogIds_ = pieceIds(*tokenizer_, { "<|im_end|>", "<|endoftext|>" });
        checkpoint(cancel, progress, "net");
        net_ = std::make_unique<qwen3vl::Net>(netConfig(fp16), qwen3vl::ModelConfig::_2B(),
                                              qwen3vl::RuntimeConfig{ .maxRuntimeContext = maxContext });
        maxContext_ = net_->maxRuntimeContext;
        checkpoint(cancel, progress, "weights");
        qwen3vl::qwen::loadWeights(*net_, Checkpoint(dir));
    }
    const char* kind() const override { return "qwen3vl-2b"; }
    bool acceptsImages() const override { return true; }
    // Each image is 576 tokens (768 x 768, 32 px a token): four take 2304 of a 4096 context.
    uint32_t maxImagesPerTurn() const override { return 4; }

protected:
    std::string turnText(const std::string& userText, uint32_t imageCount, bool firstTurn) override
    {
        return std::string(firstTurn ? "" : "<|im_end|>\n") + qwen3vl::chatPrompt(userText, imageCount);
    }
    void prefillTurn(const std::string& text, const std::vector<std::string>& imagePaths, std::vector<int>& tokens,
                     Tensor* out) override
    {
        tokens = encodeChecked(qwen3vl::expandImagePlaceholders(text, net_->visionEncoder.tokensPerImage));
        Tensor images;
        if (!imagePaths.empty())
        {
            const uint32_t S = net_->runtimeCfg.imageSize;
            images = Tensor({ uint32_t(imagePaths.size()), 3, S, S }).setFloats(qwen3vl::loadImages(imagePaths, S));
        }
        Tensor in = Tensor({ uint32_t(tokens.size()) }).setData(tokens.data());
        net_->prefill(images, in, out);
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// LFM2.5-VL 450M (models/experimental/lfm2vl/demo.cpp)
/////////////////////////////////////////////////////////////////////////////////////////
class Lfm2VlEngine : public ChatEngine<lfm2vl::Net>
{
    std::vector<lfm2vl::ImageView> views_;

public:
    Lfm2VlEngine(const std::string& dir, bool fp16, uint32_t maxContext, const ProgressFn& progress,
                 const std::atomic<bool>& cancel)
    {
        checkpoint(cancel, progress, "tokenizer");
        tokenizer_ = std::make_unique<utils::Tokenizer>(requireFile(dir, "tokenizer.json"));
        eogIds_ = pieceIds(*tokenizer_, { "<|im_end|>" });
        checkpoint(cancel, progress, "net");
        net_ = std::make_unique<lfm2vl::Net>(netConfig(fp16), lfm2vl::ModelConfig::_450M(),
                                             lfm2vl::RuntimeConfig{ .maxRuntimeContext = maxContext });
        maxContext_ = net_->maxRuntimeContext;
        checkpoint(cancel, progress, "weights");
        lfm2vl::liquid::loadWeights(*net_, Checkpoint(dir));
    }
    const char* kind() const override { return "lfm2vl-450m"; }
    bool acceptsImages() const override { return true; }
    // HF's chat template takes any number of images, each its own <|image_start|> block.
    // One image is tiled as the processor does (up to 10 tiles and a thumbnail); with
    // several, each goes in whole (do_image_splitting off, at most 256 tokens), so four
    // fit the 4096 context with room for the answer.
    uint32_t maxImagesPerTurn() const override { return 4; }

protected:
    std::string turnText(const std::string& userText, uint32_t, bool firstTurn) override
    {
        // The images' text depends on their views, so it is spliced in by prefillTurn at "\x01".
        return std::string(firstTurn ? "<|startoftext|>" : "<|im_end|>\n") + "<|im_start|>user\n\x01" + userText +
               "<|im_end|>\n<|im_start|>assistant\n";
    }
    void prefillTurn(const std::string& text, const std::vector<std::string>& imagePaths, std::vector<int>& tokens,
                     Tensor* out) override
    {
        lfm2vl::ProcessorConfig cfg = net_->modelCfg.processorCfg;
        if (imagePaths.size() > 1)
            cfg.doImageSplitting = false;
        std::vector<Tensor> inViews;
        std::string images;
        for (const std::string& path : imagePaths)
        {
            uint32_t w = 0, h = 0;
            std::vector<uint8_t> rgb = lfm2vl::decodeImage(path, w, h);
            std::vector<lfm2vl::ImageView> views = lfm2vl::processImage(rgb, w, h, cfg);
            for (const auto& view : views)
            {
                const uint32_t rowSize = uint32_t(view.patches.size()) / (view.gridH * view.gridW);
                inViews.push_back(Tensor({ view.gridH, view.gridW, rowSize }).setFloats(view.patches));
            }
            images += lfm2vl::imagePrompt(views, net_->modelCfg.mergeSize);
        }
        std::string full = text;
        full.replace(full.find('\x01'), 1, images);
        tokens = encodeChecked(full);
        Tensor in = Tensor({ uint32_t(tokens.size()) }).setData(tokens.data());
        net_->prefill(inViews, in, out);
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// SmolVLM2 256M / 500M Video-Instruct (models/experimental/smolvlm2/demo.cpp)
/////////////////////////////////////////////////////////////////////////////////////////
class SmolVlm2Engine : public ChatEngine<smolvlm2::Net>
{
    const char* kind_;

public:
    SmolVlm2Engine(const char* kind, const smolvlm2::ModelConfig& cfg, const std::string& dir, bool fp16,
                   uint32_t maxContext, const ProgressFn& progress, const std::atomic<bool>& cancel)
    : kind_(kind)
    {
        checkpoint(cancel, progress, "tokenizer");
        tokenizer_ = std::make_unique<utils::Tokenizer>(requireFile(dir, "tokenizer.json"));
        eogIds_ = pieceIds(*tokenizer_, { "<end_of_utterance>", "<|im_end|>", "<|endoftext|>" });
        checkpoint(cancel, progress, "net");
        net_ = std::make_unique<smolvlm2::Net>(
            netConfig(fp16), cfg,
            smolvlm2::RuntimeConfig{ .kvCacheDtype = fp16 ? Dtype::Fp16 : Dtype::Fp32, .maxRuntimeContext = maxContext });
        maxContext_ = net_->maxRuntimeContext;
        checkpoint(cancel, progress, "weights");
        smolvlm2::huggingface::loadWeights(*net_, Checkpoint(dir));
    }
    const char* kind() const override { return kind_; }
    bool acceptsImages() const override { return true; }
    // HF's chat template takes any number of images. Each goes in as one 512 x 512 view,
    // 64 tokens (do_image_splitting off, the port's demo default): the split's up to 17
    // views per image prefill one by one and cost seconds even on a desktop GPU.
    uint32_t maxImagesPerTurn() const override { return 6; }

protected:
    // chat_template.json: "<|im_start|>" once, then "User:" ("User: " when the content
    // starts with text), the images and the text, "<end_of_utterance>\n", "Assistant:".
    std::string turnText(const std::string& userText, uint32_t imageCount, bool firstTurn) override
    {
        return std::string(firstTurn ? "<|im_start|>" : "<end_of_utterance>\n") + "User:" +
               (imageCount ? "\x01" : " ") + userText + "<end_of_utterance>\nAssistant:";
    }
    void prefillTurn(const std::string& text, const std::vector<std::string>& imagePaths, std::vector<int>& tokens,
                     Tensor* out) override
    {
        const uint32_t S = net_->modelCfg.imageSize;
        std::vector<Tensor> views;
        std::string images;
        for (const std::string& path : imagePaths)
        {
            const smolvlm2::ImageViews image =
                smolvlm2::processImage(path, { .viewSize = S, .splitImage = false });
            for (const auto& pixels : image.pixels)
                views.push_back(Tensor({ 3, S, S }).setFloats(pixels));
            images += smolvlm2::imagePrompt(image, net_->modelCfg.tokensPerView());
        }
        std::string full = text;
        if (const size_t at = full.find('\x01'); at != std::string::npos)
            full.replace(at, 1, images);
        tokens = encodeChecked(full);
        Tensor in = Tensor({ uint32_t(tokens.size()) }).setData(tokens.data());
        net_->prefill(views, in, out);
    }
};

}   // namespace


size_t releaseIdleGpuMemory()
{
    return vai::Tensor::trimReadbackPool();
}

namespace {
std::mutex gCacheMutex;
std::string gCachePath;
size_t gCacheSaved = 0;
}

namespace {
bool gCacheTaken = false;
}

size_t initPipelineCache(const std::string& path)
{
    std::lock_guard lock(gCacheMutex);
    gCachePath = path;
    gCacheTaken = false;
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    return ec ? 0 : size_t(size);
}

size_t takePipelineCache()
{
    std::lock_guard lock(gCacheMutex);
    if (gCacheTaken || gCachePath.empty())
        return 0;
    gCacheTaken = true;
    std::ifstream in(gCachePath, std::ios::binary);
    if (!in)
        return 0;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    eva::Device device = vai::getVaiDevice();
    if (!device || !vaiapp::mergePipelineCache(device, data.data(), data.size()))
        return 0;   // another driver or version: compiled again, and saved over
    gCacheSaved = data.size();
    return data.size();
}

size_t savePipelineCache()
{
    std::lock_guard lock(gCacheMutex);
    if (gCachePath.empty() || !gCacheTaken)
        return 0;
    const std::vector<uint8_t> data = vaiapp::pipelineCacheData(vai::getVaiDevice());
    if (data.size() <= gCacheSaved)
        return 0;
    const std::string tmp = gCachePath + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
        if (!out)
            return 0;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, gCachePath, ec);
    if (ec)
        return 0;
    gCacheSaved = data.size();
    return data.size();
}

size_t trimGpuMemory(bool noEngineAlive)
{
    const size_t freed = vai::Tensor::trimReadbackPool();
    if (noEngineAlive)
    {
        // vkDeviceWaitIdle, queue by queue (eva has no device-level wait): no set in use, then gone.
        eva::Device device = vai::getVaiDevice();
        for (auto type : { eva::queue_compute, eva::queue_transfer, eva::queue_graphics })
            for (uint32_t i = 0, n = device.queueCount(type); i < n; ++i)
                device.queue(type, i).waitIdle();
        vai::gVaiDestSetPool.reset();
    }
    return freed;
}

double sharedPoolAllocatedMiB()
{
    return vai::Tensor::readbackPoolStats().allocatedBytes / 1048576.0;
}

std::string gpuPoolJson()
{
    const auto s = vai::Tensor::readbackPoolStats();
    char buf[256];
    std::snprintf(buf, sizeof buf,
                  "{\"sharedPoolPooledMiB\":%.1f,\"sharedPoolAllocatedMiB\":%.1f,\"descriptorSets\":%zu,"
                  "\"descriptorBlocks\":%zu}",
                  s.pooledBytes / 1048576.0, s.allocatedBytes / 1048576.0, vai::gVaiDestSetPool.setCount(),
                  vai::gVaiDestSetPool.blockCount());
    return buf;
}

std::string knownKinds()
{
    return "gemma3-1b,llama3-1b,qwen3vl-2b,lfm2vl-450m,smolvlm2-500m,smolvlm2-256m";
}

std::unique_ptr<TextEngine> createTextEngine(const std::string& kind, const std::string& modelDir, bool fp16,
                                             uint32_t maxContext, const ProgressFn& progress,
                                             const std::atomic<bool>& cancel)
{
    if (!std::filesystem::is_directory(modelDir))
        throw std::runtime_error("model folder not found: " + modelDir);
    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<TextEngine> engine;
    if (kind == "gemma3-1b")
        engine = std::make_unique<Gemma3Engine>(modelDir, fp16, maxContext, progress, cancel);
    else if (kind == "llama3-1b")
        engine = std::make_unique<Llama3Engine>(modelDir, fp16, maxContext, progress, cancel);
    else if (kind == "qwen3vl-2b")
        engine = std::make_unique<Qwen3VlEngine>(modelDir, fp16, maxContext, progress, cancel);
    else if (kind == "lfm2vl-450m")
        engine = std::make_unique<Lfm2VlEngine>(modelDir, fp16, maxContext, progress, cancel);
    else if (kind == "smolvlm2-500m")
        engine = std::make_unique<SmolVlm2Engine>("smolvlm2-500m", smolvlm2::ModelConfig::_500M(), modelDir, fp16,
                                                  maxContext, progress, cancel);
    else if (kind == "smolvlm2-256m")
        engine = std::make_unique<SmolVlm2Engine>("smolvlm2-256m", smolvlm2::ModelConfig::_256M(), modelDir, fp16,
                                                  maxContext, progress, cancel);
    else
        throw std::runtime_error("unknown model kind " + kind + " (known: " + knownKinds() + ")");
    engine->loadMs = msSince(t0);
    if (progress)
        progress("ready");
    return engine;
}

std::string vaiDeviceJson()
{
    const eva::Device device = vai::getVaiDevice();
    std::string json = "{";
    json += "\"vendorId\":" + std::to_string(device.vendorID());
    json += ",\"deviceId\":" + std::to_string(device.deviceID());
    json += ",\"driverId\":" + std::to_string(int(device.driverID()));
    json += ",\"subgroupSize\":" + std::to_string(device.subgroupSize());
    json += ",\"minSubgroupSize\":" + std::to_string(device.minSubgroupSize());
    json += ",\"maxSubgroupSize\":" + std::to_string(device.maxSubgroupSize());
    json += ",\"subgroupArithmetic\":" + std::string(device.supportsSubgroupArithmetic() ? "true" : "false");
    json += ",\"cooperativeMatrix\":" + std::string(device.supportsCooperativeMatrix() ? "true" : "false");
    json += ",\"computeBlocks\":" + std::to_string(device.computeBlockCount());
    json += ",\"shaderDir\":" + jsonString(SHADER_OUTPUT_DIR);
    json += "}";
    return json;
}

}   // namespace vai_app
