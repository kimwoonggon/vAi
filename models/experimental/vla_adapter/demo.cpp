/*=============================================================================
  Written by   (contributor)
  Task         VLA-Adapter (LIBERO-Spatial-Pro) — turns two camera views, a task
               and the robot's 8-dim state into one 8 x 7 action chunk, reports
               the times, or compares itself stage by stage with the official code.
                 demo-vla_adapter [--fp32] [--verify dir] [--repeats n] [--data dir]
                                  [--perturb rope|gate|layer|layerscale|encoder]
                                  [--task text] [image wrist_image]
               --fp32    weights and activations in FP32; FP16 if left out
               --verify  compare every stage with the reference outputs in dir, which
                         openhelix-reference.py writes (the views, the task and the
                         state come from there; dir/block/ holds the random-weight head
                         block test). Exits 1 on a mismatch.
               --data    the data root holding ckpts/ and tokenizers/ (default: the
                         repo's data/, VAI_DATA_DIR at build time)
               --perturb a deliberate fault, to see --verify catch it: the head's RoPE
                         with the standard half-split rotate_half, tanh(g) left off the
                         task scores, head block i reading hidden_states[i] instead of
                         [i + 1], DINOv2's LayerScale left out, both towers read at their
                         last block instead of the second to last
  Assets       data/ckpts/vla_adapter/openhelix/LIBERO-Spatial-Pro/ (model.safetensors,
               action_head.safetensors, proprio_projector.safetensors,
               dataset_statistics.json)
                 from  huggingface.co/VLA-Adapter/LIBERO-Spatial-Pro (MIT;
                       openhelix-weights-convertor.py)
               data/tokenizers/vla_adapter/tokenizer.json (Qwen2.5's, from the same repo)
               data/images/cam_high.jpg, cam_left_wrist.jpg (when not --verify)
               prepare-assets.py downloads and lays out all of it.
=============================================================================*/

#include "net.h"
#include "openhelix-weights.h"
#include "processing.h"
#include "verify.h"
#include "vai/utils/time-checker.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
    // windows.h first: psapi.h needs its types
    #include <psapi.h>
#else
    #include <sys/resource.h>
#endif

using namespace vai;
namespace va = model::experimental::vla_adapter;


struct Options
{
    Dtype dtype = Dtype::Fp16;
    std::string verifyDir;
    std::string dataDir = VAI_DATA_DIR;
    std::string task = "pick up the black bowl between the plate and the ramekin and place it on the plate";
    std::vector<std::string> imagePaths;
    std::string perturb;
    int repeats = 5;
};

Options parseOptions(int argc, char** argv)
{
    Options options;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i == argc)
                throw std::invalid_argument(arg + " needs a value");
            return argv[i];
        };
        if (arg == "--verify")
            options.verifyDir = value();
        else if (arg == "--data")
            options.dataDir = value();
        else if (arg == "--task")
            options.task = value();
        else if (arg == "--fp32")
            options.dtype = Dtype::Fp32;
        else if (arg == "--repeats")
            options.repeats = std::max(1, std::stoi(value()));
        else if (arg == "--perturb")
            options.perturb = value();
        else if (arg.starts_with("--"))
            throw std::invalid_argument("unknown option " + arg);
        else
            options.imagePaths.push_back(arg);
    }
    if (options.imagePaths.empty())
        options.imagePaths = {
            options.dataDir + "/images/cam_high.jpg", options.dataDir + "/images/cam_left_wrist.jpg"
        };
    const std::vector<std::string> faults = { "", "rope", "gate", "layer", "layerscale", "encoder" };
    if (std::find(faults.begin(), faults.end(), options.perturb) == faults.end())
        throw std::invalid_argument("unknown --perturb " + options.perturb);
    return options;
}

std::string readText(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open " + path);
    return { std::istreambuf_iterator<char>(file), {} };
}

// The process's peak resident memory (working set on Windows), in MiB.
double peakResidentMiB()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return 0.0;
    return double(counters.PeakWorkingSetSize) / (1024.0 * 1024.0);
#else
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    #if defined(__APPLE__)
    return double(usage.ru_maxrss) / (1024.0 * 1024.0);   // bytes
    #else
    return double(usage.ru_maxrss) / 1024.0;   // KiB
    #endif
#endif
}

double msSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}


// The random-weight MLPResNetBlock_Pro of dir/block/ through one HeadBlock.
void blockTest(va::Verifier& verifier, const std::string& dir, Dtype dtype, const va::openhelix::Faults& faults)
{
    const vai::Checkpoint ckpt(dir);
    va::HeadBlockNet net({ .wDefaultDtype = dtype, .oDefaultDtype = dtype });
    va::openhelix::loadHeadBlock(net.block, ckpt, "block.", dtype, 8, 65, 512, faults);
    // At the net's dtype: x is also o_proj's residual, which is read at the output dtype.
    auto tensor = [&](const char* key, uint32_t rows) {
        return Tensor({ rows, 896u }, dtype).setFloats(va::Verifier::loadFrom(ckpt, key));
    };
    Tensor out;
    net({ { "inX", tensor("x", 8) },
          { "inHa", tensor("h_a", 64) },
          { "inP", tensor("p", 1) },
          { "inHt", tensor("h_t", 512) } },
        { { "outX", &out } },
        false);
    verifier.checkBlockTest(va::toFloats(out), ckpt);
}


int run(Options options)
{
    const bool fp16 = options.dtype == Dtype::Fp16;
    constexpr auto modelCfg = va::ModelConfig::liberoSpatial();
    const uint32_t A = modelCfg.actionDim;

    // The inputs: the reference's, or the caller's with the sample observation's state
    std::vector<float> proprioRaw = {
        -0.21124163f, -0.0110906f, 1.1742495f, 3.1408954f, -0.00284782f, -0.08773931f, 0.03872337f, -0.0387222f
    };
    std::optional<va::Verifier> verifier;
    if (!options.verifyDir.empty())
    {
        verifier.emplace(options.verifyDir, fp16);
        options.task = readText(options.verifyDir + "/task.txt");
        options.imagePaths = { options.verifyDir + "/image0.png", options.verifyDir + "/image1.png" };
        proprioRaw = verifier->proprioRaw;
    }
    if (options.imagePaths.size() != modelCfg.views)
        throw std::invalid_argument("VLA-Adapter LIBERO takes 2 views (third-person, wrist)");

    const va::openhelix::Faults faults = {
        .standardRope = options.perturb == "rope",
        .noGate = options.perturb == "gate",
        .skipLayerScale = options.perturb == "layerscale",
    };
    const va::NetFaults netFaults = {
        .layerOffset = options.perturb == "layer",
        .lastEncoderLayer = options.perturb == "encoder",
    };
    if (!options.perturb.empty())
        printf("Deliberate fault: %s\n", options.perturb.c_str());

    if (verifier && std::ifstream(options.verifyDir + "/block/block_test.safetensors"))
    {
        printf("\n=== Head block alone, random weights (%s) ===\n", fp16 ? "FP16" : "FP32");
        blockTest(*verifier, options.verifyDir + "/block", options.dtype, faults);
    }

    // Create the model
    printf("\nLoading VLA-Adapter %s (%s)...\n", modelCfg.variant, fp16 ? "FP16" : "FP32");
    va::Net net({ .wDefaultDtype = options.dtype, .oDefaultDtype = options.dtype }, modelCfg, netFaults);

    // Load weights, the normalizer statistics and the tokenizer
    const std::string ckptDir = options.dataDir + "/ckpts/vla_adapter/openhelix/" + modelCfg.variant;
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        va::openhelix::loadWeights(net, vai::Checkpoint(ckptDir), faults);
    }
    const va::Normalizer normalizer = va::Normalizer::load(ckptDir + "/dataset_statistics.json", modelCfg.suiteKey);
    utils::Tokenizer tokenizer(options.dataDir + "/tokenizers/vla_adapter/tokenizer.json");

    // Preprocess: views, prompt, proprio
    std::vector<float> views;
    for (const std::string& path : options.imagePaths)
    {
        printf("Image: %s\n", path.c_str());
        const std::vector<float> view = va::viewPixels(va::loadView(path, modelCfg), modelCfg);
        views.insert(views.end(), view.begin(), view.end());
    }
    printf("Task: \"%s\"\n", options.task.c_str());
    const std::vector<int> prompt = va::promptTokens(tokenizer, options.task);
    const std::vector<float> proprio = normalizer.normalizeProprio(proprioRaw);
    net.setPromptLength(uint32_t(prompt.size()));

    if (verifier)
    {
        printf("\n=== Comparison with %s (%s), host ===\n", options.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
        verifier->checkPixels(views);
        verifier->checkIds("prompt ids", "input_ids", std::vector<uint32_t>(prompt.begin(), prompt.end()));
        // The LLM's ids as predict_action writes them: the prompt, 64 placeholders, stop.
        std::vector<uint32_t> llmIds(prompt.begin(), prompt.end());
        llmIds.insert(llmIds.end(), modelCfg.actionQueries, modelCfg.placeholderId);
        llmIds.push_back(modelCfg.stopId);
        verifier->checkIds("LLM ids", "llm_ids", llmIds);
        verifier->checkLayout(
            uint32_t(prompt.size()),
            modelCfg.numPatches(),
            net.firstActionRow(),
            uint32_t(net.sequenceIds(prompt).size()));
        verifier->checkProprio(proprio);
        const std::vector<float> refNorm = verifier->load("actions_norm");
        const std::vector<float> robotFromRef = normalizer.unnormalizeActions(refNorm);
        verifier->checkPost("unnormalize (q01/q99)", robotFromRef, verifier->load("actions"));
        verifier->checkPost("env actions (gripper)", va::envActions(robotFromRef, A), verifier->load("actions_env"));
    }

    // Warm-up
    Tensor actions;
    net(views, prompt, proprio, &actions);
    net.sync();

    // Timed runs: the whole step, views to chunk
    double totalMs = 0;
    std::vector<float> result, firstResult;
    for (int r = 0; r < options.repeats; ++r)
    {
        const auto t0 = std::chrono::steady_clock::now();
        net(views, prompt, proprio, &actions);
        result = va::toFloats(actions);   // downloads, so the GPU is done
        totalMs += msSince(t0);
        if (r == 0)
            firstResult = result;
    }
    const uint32_t N = uint32_t(net.sequenceIds(prompt).size());
    printf(
        "\nPolicy step (2 views x 2 towers, LLM over %u rows, 24-block head): %.1f ms (mean of %d)\n",
        N,
        totalMs / options.repeats,
        options.repeats);
    printf("Peak resident memory: %.0f MiB\n", peakResidentMiB());

    // Postprocess
    const std::vector<float> robot = normalizer.unnormalizeActions(result);
    const std::vector<float> env = va::envActions(robot, A);
    printf("\n=== Action chunk (%u steps x %u dims: xyz, rpy, gripper), robot units ===\n", modelCfg.chunk, A);
    for (uint32_t t = 0; t < modelCfg.chunk; ++t)
    {
        printf("  t%u", t);
        for (uint32_t d = 0; d < A; ++d)
            printf(" % .5f", robot[size_t(t) * A + d]);
        printf("   -> env gripper % .0f\n", env[size_t(t) * A + A - 1]);
    }
    printf("  all finite: %s\n", va::allFinite(result) ? "yes" : "NO");
    if (!verifier)
        return 0;

    // The same step again, every stage read back
    printf("\n=== Comparison with %s (%s), network ===\n", options.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
    Tensor dino, siglip, projector, embeds, hidden1, hidden12, hidden23, hidden24, proprioToken, x0, block0, block1,
        block11, block22, stepped;
    net(views,
        prompt,
        proprio,
        &stepped,
        {
            { "outDino", &dino },
            { "outSiglip", &siglip },
            { "outProjector", &projector },
            { "outEmbeds", &embeds },
            { "outHidden1", &hidden1 },
            { "outHidden12", &hidden12 },
            { "outHidden23", &hidden23 },
            { "outHidden24", &hidden24 },
            { "outProprio", &proprioToken },
            { "outX0", &x0 },
            { "outBlock0", &block0 },
            { "outBlock1", &block1 },
            { "outBlock11", &block11 },
            { "outBlock22", &block22 },
        });
    const auto& L = va::kLimits;
    verifier->check("DINOv2 block 22", "dino", va::toFloats(dino), L.vision);
    verifier->check("SigLIP block 25", "siglip", va::toFloats(siglip), L.vision);
    verifier->check("projector", "projector", va::toFloats(projector), L.projector);
    verifier->check("LLM inputs_embeds", "embeds", va::toFloats(embeds), L.hidden);
    verifier->check("LLM hidden_states[1]", "hidden_1", va::toFloats(hidden1), L.hidden);
    verifier->check("LLM hidden_states[12]", "hidden_12", va::toFloats(hidden12), L.hidden);
    verifier->check("LLM hidden_states[23]", "hidden_23", va::toFloats(hidden23), L.hidden);
    verifier->check("LLM hidden_states[24]", "hidden_24", va::toFloats(hidden24), L.hidden);
    verifier->check("proprio token", "proprio_token", va::toFloats(proprioToken), L.proprio);
    verifier->checkRows("head x0", "head_x0", va::toFloats(x0), 0, 896, L.head);
    verifier->checkHeadBlock(0, va::toFloats(block0));
    verifier->checkHeadBlock(1, va::toFloats(block1));
    verifier->checkHeadBlock(11, va::toFloats(block11));
    verifier->checkHeadBlock(22, va::toFloats(block22));
    verifier->checkActions(result);   // of the timed runs above
    verifier->checkFinite("finite (chunk, hidden 24)", [&] {
        std::vector<float> all = result;
        const std::vector<float> h = va::toFloats(hidden24);
        all.insert(all.end(), h.begin(), h.end());
        return all;
    }());
    verifier->checkDeterminism("determinism (runs 1, N)", firstResult, result);
    verifier->checkDeterminism("determinism (debug run)", va::toFloats(stepped), result);
    return verifier->finish() ? 0 : 1;
}


int main(int argc, char** argv)
{
    try
    {
        return run(parseOptions(argc, argv));
    }
    catch (const std::exception& error)
    {
        fprintf(stderr, "demo-vla_adapter: %s\n", error.what());
        return 2;
    }
}
