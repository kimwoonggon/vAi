/*=============================================================================
  Written by   (contributor)
  Task         Evo-1 (LIBERO) - turns two camera views, a task and the robot's 8-dim
               state into one 50 x 7 action chunk, reports the prefill and denoise
               times, or compares itself stage by stage with the official code.
                 demo-evo1 [--fp32] [--steps n] [--verify dir] [--repeats n]
                           [--perturb layerscale|timerow|noise|rope] [--task text]
                           [--ckpt dir] [--tokenizer file] [image image2]
               --fp32    weights and activations in FP32; FP16 if left out
               --steps   Euler steps (the official server's 50; LeRobot's 32)
               --verify  compare every stage with the reference outputs in dir, which
                         mint-reference.py writes; the images, the task, the state, the
                         noise and the step count come from there. Exits 1 on a mismatch.
               --perturb a deliberate fault, to see --verify catch it: InternViT's
                         LayerScale left out, the time row one off, Gaussian in place of
                         the uniform noise, RoPE by decoder row instead of prompt position
               --ckpt    the folder of model.safetensors and norm_stats.json
               --tokenizer  InternVL3's tokenizer.json
  Assets       data/ckpts/evo1/mint/LIBERO/model.safetensors, config.json, norm_stats.json
                 from  huggingface.co/MINT-SJTU/Evo1_LIBERO (mint-weights-convertor.py)
               data/tokenizers/internvl3/tokenizer.json
                 from  huggingface.co/OpenGVLab/InternVL3-1B (Apache-2.0)
               data/images/cam_high.jpg, cam_left_wrist.jpg
               prepare-assets.py fetches and converts the first two. data/ is the
               repository's (VAI_DATA_DIR, fixed when CMake configures).
=============================================================================*/

#include "net.h"
#include "mint-weights.h"
#include "processing.h"
#include "verify.h"
#include "vai/utils/time-checker.h"
#include "vai/utils/tokenizer.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// Last, so the Windows macros cannot reach the headers above.
#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #define NOMINMAX
    #include <windows.h>
    #include <psapi.h>
#else
    #include <sys/resource.h>
#endif

using namespace vai;
namespace evo = model::experimental::evo1;


struct Options
{
    Dtype dtype = Dtype::Fp16;
    std::string verifyDir;
    std::string ckptDir;   // default: data/ckpts/evo1/mint/<variant>
    std::string tokenizer = VAI_DATA_DIR "/tokenizers/internvl3/tokenizer.json";
    std::string task = "pick up the black bowl and place it on the plate";
    std::vector<std::string> imagePaths;
    std::string perturb;
    int repeats = 5;
    uint32_t steps = 50;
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
        else if (arg == "--task")
            options.task = value();
        else if (arg == "--fp32")
            options.dtype = Dtype::Fp32;
        else if (arg == "--repeats")
            options.repeats = std::stoi(value());
        else if (arg == "--steps")
            options.steps = uint32_t(std::stoul(value()));
        else if (arg == "--perturb")
            options.perturb = value();
        else if (arg == "--ckpt")
            options.ckptDir = value();
        else if (arg == "--tokenizer")
            options.tokenizer = value();
        else if (arg.starts_with("--"))
            throw std::invalid_argument("unknown option " + arg);
        else
            options.imagePaths.push_back(arg);
    }
    if (options.imagePaths.empty())
        options.imagePaths = { VAI_DATA_DIR "/images/cam_high.jpg", VAI_DATA_DIR "/images/cam_left_wrist.jpg" };
    if (!options.perturb.empty() && options.perturb != "layerscale" && options.perturb != "timerow" &&
        options.perturb != "noise" && options.perturb != "rope")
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

double msSince(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// The process's peak resident memory in MiB: the peak working set on Windows, ru_maxrss
// elsewhere (bytes on macOS, KiB on Linux).
double peakResidentMiB()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS counters = {};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
        return 0.0;
    return double(counters.PeakWorkingSetSize) / (1024.0 * 1024.0);
#else
    struct rusage usage = {};
    getrusage(RUSAGE_SELF, &usage);
    #if defined(__APPLE__)
    return double(usage.ru_maxrss) / (1024.0 * 1024.0);
    #else
    return double(usage.ru_maxrss) / 1024.0;
    #endif
#endif
}


int run(Options options)
{
    const bool fp16 = options.dtype == Dtype::Fp16;
    auto modelCfg = evo::ModelConfig::libero();
    const uint32_t H = modelCfg.horizon, A = modelCfg.actionDim;

    // The inputs: the reference's, or the caller's with a made-up state and seeded noise
    std::vector<float> stateRaw = { -0.05f, 0.02f, 1.10f, 3.10f, -0.10f, 0.05f, 0.03f, -0.03f };
    std::vector<float> noise = evo::sampleNoise(size_t(H) * A, 0);
    std::optional<evo::Verifier> verifier;
    if (!options.verifyDir.empty())
    {
        verifier.emplace(options.verifyDir, fp16);
        options.task = readText(options.verifyDir + "/task.txt");
        // The reference's cameras: image0.png .. image<N-1>.png (1 to 3 of them; the rest black and masked)
        options.imagePaths.clear();
        for (uint32_t v = 0; v < modelCfg.views; ++v)
        {
            const std::string path = options.verifyDir + "/image" + std::to_string(v) + ".png";
            if (!std::ifstream(path))
                break;
            options.imagePaths.push_back(path);
        }
        stateRaw = verifier->stateRaw;
        noise = verifier->noise;
        options.steps = verifier->steps();
    }
    // LIBERO gives 2 cameras; 1 or 3 run the same graph with another image_mask (tests).
    if (options.imagePaths.empty() || options.imagePaths.size() > modelCfg.views)
        throw std::invalid_argument("Evo-1 takes 1 to 3 camera views");
    modelCfg.cameras = uint32_t(options.imagePaths.size());
    if (options.perturb == "noise")   // the same uniforms through Box-Muller: Gaussian noise
        for (size_t i = 0; i + 1 < noise.size(); i += 2)
        {
            const double u1 = std::max((noise[i] + 1.0) / 2.0, 1e-7), u2 = (noise[i + 1] + 1.0) / 2.0;
            const double r = std::sqrt(-2.0 * std::log(u1));
            noise[i] = float(r * std::cos(2 * std::numbers::pi * u2));
            noise[i + 1] = float(r * std::sin(2 * std::numbers::pi * u2));
        }
    noise = evo::maskActions(noise, modelCfg);

    // Create the model
    printf("Loading Evo1-%s (%s, %u steps)...\n", modelCfg.variant, fp16 ? "FP16" : "FP32", options.steps);
    evo::Net net(
        { .wDefaultDtype = options.dtype, .oDefaultDtype = options.dtype },
        modelCfg,
        { .denoiseSteps = options.steps });
    net.faultRopeByRow = options.perturb == "rope";

    // Load weights, the normalizer statistics and the tokenizer
    const std::string ckptDir =
        options.ckptDir.empty() ? std::string(VAI_DATA_DIR "/ckpts/evo1/mint/") + modelCfg.variant : options.ckptDir;
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        evo::mint::loadWeights(
            net,
            vai::Checkpoint(ckptDir),
            { .skipLayerScale = options.perturb == "layerscale",
              .timeRowShift = options.perturb == "timerow" ? 1 : 0 });
    }
    const evo::Normalizer normalizer = evo::Normalizer::load(ckptDir + "/norm_stats.json", modelCfg.armKey);
    utils::Tokenizer tokenizer(options.tokenizer);
    if (!options.perturb.empty())
        printf("Deliberate fault: %s\n", options.perturb.c_str());

    // Preprocess: views (the third black), prompt, state
    const uint32_t S = modelCfg.imageSize;
    std::vector<float> pixels;
    for (const std::string& path : options.imagePaths)
    {
        printf("Image: %s\n", path.c_str());
        const std::vector<float> view = evo::loadView(path, modelCfg);
        pixels.insert(pixels.end(), view.begin(), view.end());
    }
    for (uint32_t v = modelCfg.cameras; v < modelCfg.views; ++v)
    {
        const std::vector<float> view = evo::blackView(modelCfg);
        pixels.insert(pixels.end(), view.begin(), view.end());
    }
    printf("Task: \"%s\"\n", options.task.c_str());
    const std::vector<int> ids = evo::promptTokens(tokenizer, options.task, modelCfg);
    const std::vector<float> state = normalizer.normalizeState(stateRaw, modelCfg.stateDim);

    if (verifier)
    {
        printf("\n=== Comparison with %s (%s) ===\n", options.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
        verifier->checkPixels(pixels);
        verifier->checkPrompt(ids);
        verifier->checkState(state);
        verifier->checkTimeRows(net.timeRows);
    }

    Tensor inImages = Tensor({ modelCfg.views, 3, S, S }).setFloats(pixels);
    Tensor promptTokenIds = Tensor({ modelCfg.promptTokens }).setData(ids.data());
    Tensor inState = Tensor({ 1, modelCfg.stateDim }).setFloats(state);
    Tensor actions = Tensor({ H, A }).setFloats(noise);

    // Warm-up
    net.prefill(inImages, promptTokenIds, inState);
    net.decode(&actions);
    net.sync();

    // Timed runs: prefill, then the Euler steps, then the whole chunk
    double prefillMs = 0, denoiseMs = 0, totalMs = 0;
    std::vector<float> result, firstResult;
    for (int r = 0; r < options.repeats; ++r)
    {
        const auto t0 = std::chrono::steady_clock::now();
        net.prefill(inImages, promptTokenIds, inState);
        net.sync();
        const double p = msSince(t0);

        actions = Tensor({ H, A }).setFloats(noise);
        const auto t1 = std::chrono::steady_clock::now();
        net.decode(&actions);
        result = evo::toFloats(actions);   // downloads, so the GPU is done
        const double d = msSince(t1);
        if (r == 0)
            firstResult = result;

        prefillMs += p;
        denoiseMs += d;
        totalMs += msSince(t0);
    }
    const uint32_t validTokens = net.validRows;
    printf(
        "\nPrefill %u views + %u prompt tokens (%u attended): %.1f ms (mean of %d)\n",
        modelCfg.views,
        modelCfg.promptTokens,
        validTokens,
        prefillMs / options.repeats,
        options.repeats);
    printf(
        "Denoise %u steps: %.1f ms (%.2f ms / step)\n",
        options.steps,
        denoiseMs / options.repeats,
        denoiseMs / options.repeats / options.steps);
    printf("Action chunk total: %.1f ms\n", totalMs / options.repeats);
    printf("Peak resident memory: %.0f MiB\n", peakResidentMiB());

    // Postprocess
    const std::vector<float> robot = normalizer.unnormalizeActions(result, A);
    const uint32_t dims = uint32_t(robot.size() / H);
    printf("\n=== Action chunk (%u steps x %u dims: xyz, rpy, gripper), every 5th ===\n", H, dims);
    for (uint32_t t = 0; t < H; t += 5)
    {
        printf("  t%-2u", t);
        for (uint32_t d = 0; d < dims; ++d)
            printf(" % .4f", robot[size_t(t) * dims + d]);
        printf("\n");
    }
    printf("  all finite: %s\n", evo::allFinite(result) ? "yes" : "NO");
    if (!verifier)
        return 0;

    // The same chunk again, every stage read back
    printf("\n=== Comparison with %s (%s), network ===\n", options.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
    Tensor vit, visionTokens, hidden0, hiddenMid, fused, stateToken;
    net.prefill(
        inImages,
        promptTokenIds,
        inState,
        {
            { "outVit", &vit },
            { "outVisionTokens", &visionTokens },
            { "outHidden0", &hidden0 },
            { "outHiddenMid", &hiddenMid },
            { "outFused", &fused },
            { "outStateToken", &stateToken },
        });
    verifier->checkLayout(net.order, net.validRows);
    verifier->checkVit(evo::toFloats(vit), modelCfg.views, S / modelCfg.patchSize, modelCfg.vision.embedDim);
    verifier->check("vision tokens", "vision_tokens", evo::toFloats(visionTokens), 1e-2);
    verifier->checkRows("decoder block 0", "hidden_layer0", evo::toFloats(hidden0), net.order, 1e-2, net.validRows);
    verifier->checkRows("decoder block 6", "hidden_layer6", evo::toFloats(hiddenMid), net.order, 1e-2, net.validRows);
    verifier->checkRows("context (final norm)", "fused", evo::toFloats(fused), net.order, 1e-2, net.validRows);
    verifier->check("state token", "state_token", evo::toFloats(stateToken), 1e-2);
    verifier->checkStateKey(
        evo::toFloats(net.crossK[0]),
        modelCfg.action.numQHeads,
        modelCfg.action.headDim,
        modelCfg.promptTokens,
        vai::Checkpoint(ckptDir));

    actions = Tensor({ H, A }).setFloats(noise);
    std::vector<std::vector<float>> afterStep;
    net.rewind();
    for (uint32_t k = 0; k < options.steps; ++k)
    {
        net.denoise(&actions);
        afterStep.push_back(evo::toFloats(actions));
    }
    verifier->checkSteps(afterStep);
    verifier->checkActions(result, robot);   // of the timed runs above
    verifier->checkDeterminism("determinism (runs 1, N)", firstResult, result);
    verifier->checkDeterminism("determinism (stepwise)", afterStep.back(), result);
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
        fprintf(stderr, "demo-evo1: %s\n", error.what());
        return 2;
    }
}
