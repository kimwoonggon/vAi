/*=============================================================================
  Written by   (contributor)
  Task         SmolVLM2 — answers one prompt about one image and reports the
               prefill and decode times, or compares itself with HuggingFace.
                 demo-smolvlm2 [--size 256M|500M] [--fp16] [--split] [--verify dir]
                               [--perturb rope-base|gelu-erf|swap-hw] [image] [question]
               --size   the checkpoint, 500M if left out
               --fp16   FP16 weights, activations and KV cache in place of FP32
               --split  cut the image into 512 x 512 tiles as HF does by default:
                        finer detail, up to 17 views in place of one
               --verify compare every stage with the reference outputs in dir, which
                        huggingface-reference.py writes. The image, the question and
                        the tiling come from there. Exits with 1 on a mismatch.
               --perturb a known fault on purpose, for conformance.py's must-fail
                        cases: rope-base the decoder's RoPE base 1e4 (Llama's) in
                        place of 1e5, gelu-erf the vision MLP's exact GELU in place
                        of the tanh one, swap-hw each view transposed (rows read as
                        columns) on its way into the vision tower
  Assets       data/ckpts/smolvlm2/huggingface/<size>/model.safetensors
               data/tokenizers/smolvlm2/tokenizer.json, the same for both sizes
                 from  huggingface.co/HuggingFaceTB/SmolVLM2-<size>-Video-Instruct
               data/images/dog.jpg
=============================================================================*/

#include "net.h"
#include "huggingface-weights.h"
#include "processing.h"
#include "verify.h"
#include "vai/utils/time-checker.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vai;
namespace smolvlm2 = model::experimental::smolvlm2;


struct Options
{
    std::string size = "500M";
    Dtype dtype = Dtype::Fp32;
    bool splitImage = false;
    std::string verifyDir;
    std::string imagePath = VAI_DATA_DIR "/images/dog.jpg";
    std::string question = "Describe this image.";
    std::string perturb;
};

Options parseOptions(int argc, char** argv)
{
    Options options;
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc)
                throw std::invalid_argument(arg + " needs a value");
            return argv[i];
        };
        if (arg == "--size")
            options.size = value();
        else if (arg == "--verify")
            options.verifyDir = value();
        else if (arg == "--fp16")
            options.dtype = Dtype::Fp16;
        else if (arg == "--split")
            options.splitImage = true;
        else if (arg == "--perturb")
            options.perturb = value();
        else if (arg.starts_with("--"))
            throw std::invalid_argument("unknown option " + arg);
        else
            positional.push_back(arg);
    }
    if (positional.size() > 2)
        throw std::invalid_argument("more than an image and a question; quote the question");
    if (!positional.empty())
        options.imagePath = positional[0];
    if (positional.size() > 1)
        options.question = positional[1];
    return options;
}

std::string readText(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open " + path);
    return { std::istreambuf_iterator<char>(file), {} };
}


int run(Options options)
{
    const bool fp16 = options.dtype == Dtype::Fp16;
    size_t maxNewTokens = 256;

    // Load model
    auto modelCfg = smolvlm2::ModelConfig::get(options.size);
    if (options.perturb == "rope-base")
        modelCfg.languageTrf.ropeCfg->base = 10000.0f;
    else if (options.perturb == "gelu-erf")
        modelCfg.visionTrf.ffnActType = ActType::Gelu;
    else if (options.perturb == "swap-hw")
        ;   // below, where the views are made
    else if (!options.perturb.empty())
        throw std::invalid_argument("unknown --perturb " + options.perturb);
    if (!options.perturb.empty())
        printf("Perturbed on purpose: %s\n", options.perturb.c_str());
    printf("Loading SmolVLM2-%s model (%s)...\n", modelCfg.variant, fp16 ? "FP16" : "FP32");
    // clang-format off
    smolvlm2::Net net({
        .wDefaultDtype = options.dtype,
        .oDefaultDtype = options.dtype,
    }, modelCfg, {
        .kvCacheDtype = options.dtype,
        .maxRuntimeContext = 2048,
    });
    // clang-format on
    net.topkSampling.config_.k = 1;   // greedy, so a run repeats

    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"huggingface">(net);
    }
    utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/smolvlm2/tokenizer.json");

    std::optional<smolvlm2::Verifier> verifier;
    if (!options.verifyDir.empty())
    {
        verifier.emplace(options.verifyDir, fp16);
        options.imagePath = options.verifyDir + "/image.png";
        options.question = readText(options.verifyDir + "/question.txt");
        options.splitImage = verifier->viewShape[0] > 1;
        maxNewTokens = verifier->tokens.size();
    }

    // Cut the image into the views the vision tower takes.
    const smolvlm2::ImageViews image = smolvlm2::processImage(options.imagePath, { .splitImage = options.splitImage });
    const uint32_t S = modelCfg.visionTrf.imageSize;
    std::vector<Tensor> views;
    views.reserve(image.pixels.size());
    for (const auto& pixels : image.pixels)
    {
        std::vector<float> values = pixels;
        if (options.perturb == "swap-hw")
            for (size_t c = 0; c < 3; ++c)
                for (size_t y = 0; y < S; ++y)
                    for (size_t x = 0; x < S; ++x)
                        values[(c * S + y) * S + x] = pixels[(c * S + x) * S + y];
        views.push_back(Tensor({ 3, S, S }).setFloats(values));
    }
    printf("Image: %s, %ux%u tiles, %zu views\n", options.imagePath.c_str(), image.rows, image.cols, views.size());

    // The chat template puts the image right after "User:".
    printf("Prompt: \"%s\"\n", options.question.c_str());
    const std::vector<int> ids = tokenizer.encode(
        "<|im_start|>User:" + smolvlm2::imagePrompt(image, modelCfg.tokensPerView()) + options.question +
        "<end_of_utterance>\nAssistant:");
    const uint32_t promptLength = (uint32_t)ids.size();
    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor nextTokenId;

    // The last token is not fed back, so the answer may be one longer than the room left.
    if (promptLength < net.maxRuntimeContext)
        maxNewTokens = std::min<size_t>(maxNewTokens, net.maxRuntimeContext - promptLength + 1);

    // Warm-up
    net.prefill(views, promptTokenIds, &nextTokenId);
    net.decode(&nextTokenId);
    nextTokenId.getData<uint32_t>();
    net.resetCache();

    if (verifier)
    {
        verifier->checkPixels(image.pixels);
        verifier->checkPrompt(ids);

        std::vector<float> features;
        for (const Tensor& view : views)
        {
            Tensor out;
            net.encodeImage(view, &out);
            const std::vector<float> values = smolvlm2::toFloats(out);
            features.insert(features.end(), values.begin(), values.end());
        }
        verifier->checkImageFeatures(features);
    }

    // Reading the logits back costs time, so only a verification asks for them.
    Tensor logits;
    Tensor* wantedLogits = verifier ? &logits : nullptr;
    std::vector<int> answer;
    auto takeToken = [&] {
        if (verifier)
            verifier->addLogits(smolvlm2::toFloats(logits), answer);
        answer.push_back((int)nextTokenId.getData<uint32_t>()[0]);
    };

    {
        utils::TimeChecker timer("Prefill {} tokens in {}ms", promptLength);
        net.prefill(views, promptTokenIds, &nextTokenId, wantedLogits);
        takeToken();
    }

    const int eosId = tokenizer.pieceToId("<end_of_utterance>");
    {
        utils::TimeChecker timer("Decode in {}ms");
        while (answer.back() != eosId && answer.size() < maxNewTokens)
        {
            net.decode(&nextTokenId, wantedLogits);
            takeToken();
        }
    }

    printf("\n=== Answer (%zu tokens) ===\n%s\n", answer.size(), tokenizer.decode(answer).c_str());
    if (!verifier)
        return 0;

    printf("\n=== Comparison with %s ===\n", options.verifyDir.c_str());
    return verifier->finish(answer) ? 0 : 1;
}


int main(int argc, char** argv)
{
    try
    {
        return run(parseOptions(argc, argv));
    }
    catch (const std::exception& error)
    {
        fprintf(stderr, "demo-smolvlm2: %s\n", error.what());
        return 2;
    }
}
