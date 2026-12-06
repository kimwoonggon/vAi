/*=============================================================================
  Written by   (contributor)
  Task         VLA-JEPA (LIBERO) — turns two camera views, a task and the robot's
               8-dim state into one 7 x 7 action chunk, reports the prefill and
               denoise times, or compares itself with LeRobot.
                 demo-vla_jepa [--fp32] [--verify dir] [--profile] [--repeats n] [--task text]
                               [--data dir] [--dump file] [image image2]
               --fp32   weights and activations in FP32; FP16 if left out
               --profile per-kernel GPU times of one prefill and one decode
               --data   the data root the assets below are read from; the repo's data/
                        (VAI_DATA_DIR, fixed at configure time) if left out
               --dump   write the normalized chunk's FP32 bytes to file (rerun checks)
               --verify compare every stage with the reference outputs in dir, which
                        lerobot-reference.py writes. The images, the task, the state
                        and the noise come from there. Exits with 1 on a mismatch.
  Assets       models/experimental/vla_jepa/prepare-assets.py fetches them.
               data/ckpts/vla_jepa/lerobot/LIBERO/model.safetensors and
               policy_preprocessor_step_3_normalizer_processor.safetensors
                 from  huggingface.co/lerobot/VLA-JEPA-LIBERO (Apache-2.0)
               data/tokenizers/qwen3vl/tokenizer.json
                 from  huggingface.co/Qwen/Qwen3-VL-2B-Instruct
               data/images/cam_high.jpg, cam_left_wrist.jpg
                 from  huggingface.co/datasets/suz22/RoboTwin_clean
=============================================================================*/

#include "net.h"
#include "lerobot-weights.h"
#include "processing.h"
#include "verify.h"
#include "vai/utils/time-checker.h"
#include "vai/utils/tokenizer.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vai;
namespace jepa = model::experimental::vla_jepa;


/////////////////////////////////////////////////////////////////////////////////////////
// Tag nodes for profiling — by tower and kernel shape, so identical-shape ops across a
// tower collapse to one row per distinct kernel.
/////////////////////////////////////////////////////////////////////////////////////////
void setProfileTags(jepa::Net& net)
{
    auto lin = [](const char* tower, uint32_t in, uint32_t out) {
        return std::string(tower) + ".Linear.[" + std::to_string(in) + "x" + std::to_string(out) + "]";
    };
    const auto& cfg = net.modelCfg;
    const uint32_t Dv = cfg.vision.embedDim, Dvff = cfg.vision.ffnHiddenDim, D = cfg.language.embedDim;

    auto& vision = net.visionEncoder;
    for (auto& b : vision.encoder.blocks)
    {
        b.norm1.setProfileTag("Vision.LayerNorm");
        b.mhAttn.projQKV.setProfileTag(lin("Vision", Dv, 3 * Dv));
        if (b.mhAttn.cacheMgr)
            b.mhAttn.cacheMgr->setProfileTag("Vision.Rope");
        b.mhAttn.attn.setProfileTag("Vision.Attn");
        b.mhAttn.projOut.setProfileTag(lin("Vision", Dv, Dv));
        b.norm2.setProfileTag("Vision.LayerNorm");
        b.ffn.fc1.setProfileTag(lin("Vision", Dv, Dvff));
        b.ffn.fc2.setProfileTag(lin("Vision", Dvff, Dv));
    }
    vision.patchEmbed.perPatches.setProfileTag("Vision.Permute");
    vision.patchEmbed.project.setProfileTag(lin("Vision", vision.patchEmbed.K, Dv));
    vision.posEmbed.setProfileTag("Vision.PosEmbed");
    vision.encoder.finalNorm.setProfileTag("Vision.LayerNorm");
    vision.connector.projector.fc1.setProfileTag(lin("Vision", 4 * Dv, 4 * Dv));
    vision.connector.projector.fc2.setProfileTag(lin("Vision", 4 * Dv, D));
    for (auto& c : vision.deepConnectors)
    {
        if (c.tokenNorm)
            c.tokenNorm->setProfileTag("Vision.LayerNorm");
        c.projector.fc1.setProfileTag(lin("Vision", 4 * Dv, 4 * Dv));
        c.projector.fc2.setProfileTag(lin("Vision", 4 * Dv, D));
    }
    net.imageCopy.setProfileTag("Language.IndexCopy");
    net.embedding.setProfileTag("Language.Embedding");

    const auto& lc = cfg.language;
    const uint32_t Dq = lc.numQHeads * lc.headDim, Dkv = lc.numKVHeads * lc.headDim, Dff = lc.ffnHiddenDim;
    for (auto& b : net.decoder.blocks)
    {
        b.norm1.setProfileTag("Language.RmsNorm");
        b.mhAttn.projQ.setProfileTag(lin("Language", D, Dq));
        b.mhAttn.projK.setProfileTag(lin("Language", D, Dkv));
        b.mhAttn.projV.setProfileTag(lin("Language", D, Dkv));
        if (b.mhAttn.normQ)
            b.mhAttn.normQ->setProfileTag("Language.RmsNorm.QK");
        if (b.mhAttn.normK)
            b.mhAttn.normK->setProfileTag("Language.RmsNorm.QK");
        if (b.mhAttn.cacheMgr)
            b.mhAttn.cacheMgr->setProfileTag("Language.Rope");
        b.mhAttn.attn.setProfileTag("Language.Attn");
        b.mhAttn.projOut.setProfileTag(lin("Language", Dq, D));
        b.norm2.setProfileTag("Language.RmsNorm");
        b.ffn.gateValue.setProfileTag(lin("Language", D, 2 * Dff));
        b.ffn.gatedMul.setProfileTag("Language.GatedMul");
        b.ffn.out.setProfileTag(lin("Language", Dff, D));
    }
    for (auto& add : net.decoder.deepAdds)
        add.setProfileTag("Language.IndexAdd");

    const uint32_t Da = cfg.action.embedDim, Daff = cfg.action.ffnHiddenDim;
    for (auto& kv : net.crossKv)
    {
        kv.projK.setProfileTag(lin("Context", D, Da));
        kv.projV.setProfileTag(lin("Context", D, Da));
        kv.perK.setProfileTag("Context.Permute");
        kv.perV.setProfileTag("Context.Permute");
    }
    net.stateEncoder.fc1.setProfileTag(lin("State", cfg.stateDim, cfg.hiddenDim));
    net.stateEncoder.fc2.setProfileTag(lin("State", cfg.hiddenDim, Da));
    net.futureTokens.setProfileTag("State.Embedding");
    net.catPrefix.setProfileTag("State.Concat");

    for (auto& b : net.actionDiT.blocks)
    {
        b.norm1.setProfileTag("Action.LayerNorm");
        if (b.selfAttn)
        {
            b.selfAttn->projQ.setProfileTag(lin("Action", Da, Da));
            b.selfAttn->projK.setProfileTag(lin("Action", Da, Da));
            b.selfAttn->projV.setProfileTag(lin("Action", Da, Da));
            b.selfAttn->attn.setProfileTag("Action.Attn");
            b.selfAttn->projOut.setProfileTag(lin("Action", Da, Da));
        }
        else if (b.crossAttn)
        {
            b.crossAttn->projQ.setProfileTag(lin("Action", Da, Da));
            b.crossAttn->attn.setProfileTag("Action.CrossAttn");
            b.crossAttn->projOut.setProfileTag(lin("Action", Da, Da));
        }
        b.norm3.setProfileTag("Action.LayerNorm");
        b.ffn.fc1.setProfileTag(lin("Action", Da, Daff));
        b.ffn.fc2.setProfileTag(lin("Action", Daff, Da));
    }
    net.actionDiT.finalNorm.setProfileTag("Action.LayerNorm");
    net.actionDiT.projOut.setProfileTag(lin("Action", Da, cfg.hiddenDim));
    net.stepTable.setProfileTag("Action.CyclicTableReader");
    net.actionEncoder.w1.setProfileTag(lin("Action", cfg.actionDim, Da));
    net.actionEncoder.w2.setProfileTag(lin("Action", Da, Da));
    net.actionEncoder.w3.setProfileTag(lin("Action", Da, Da));
    net.catSequence.setProfileTag("Action.Concat");
    net.actionDecoder.setProfileTag(lin("Action", cfg.hiddenDim, cfg.hiddenDim));
    net.velocityHead.setProfileTag("Action.VelocityHead");
}


struct Options
{
    Dtype dtype = Dtype::Fp16;
    std::string dataDir = VAI_DATA_DIR;
    std::string verifyDir;
    std::string dumpPath;   // --dump: the normalized chunk's raw FP32 bytes, for rerun comparisons
    std::string task = "put the bowl on the plate";
    std::vector<std::string> imagePaths;
    int repeats = 5;
    bool profile = false;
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
        else if (arg == "--dump")
            options.dumpPath = value();
        else if (arg == "--task")
            options.task = value();
        else if (arg == "--fp32")
            options.dtype = Dtype::Fp32;
        else if (arg == "--profile")
            options.profile = true;
        else if (arg == "--repeats")
            options.repeats = std::stoi(value());
        else if (arg.starts_with("--"))
            throw std::invalid_argument("unknown option " + arg);
        else
            options.imagePaths.push_back(arg);
    }
    if (options.imagePaths.empty())
        options.imagePaths = {
            options.dataDir + "/images/cam_high.jpg",
            options.dataDir + "/images/cam_left_wrist.jpg",
        };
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


int run(Options options)
{
    const bool fp16 = options.dtype == Dtype::Fp16;

    // Create the model
    constexpr auto modelCfg = jepa::ModelConfig::libero();
    printf("Loading VLA-JEPA-%s (%s)...\n", modelCfg.variant, fp16 ? "FP16" : "FP32");
    // clang-format off
    jepa::Net net({
        .wDefaultDtype = options.dtype,
        .oDefaultDtype = options.dtype,
    }, modelCfg);
    // clang-format on

    if (options.profile)
        setProfileTags(net);

    // Load weights and the normalizer statistics
    const std::string ckptDir = options.dataDir + "/ckpts/vla_jepa/lerobot/" + modelCfg.variant;
    const vai::Checkpoint ckpt(ckptDir);
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        jepa::lerobot::loadWeights(net, ckpt);
    }
    const jepa::Normalizer normalizer = jepa::Normalizer::load(ckpt);
    utils::Tokenizer tokenizer(options.dataDir + "/tokenizers/qwen3vl/tokenizer.json");

    // The inputs: the reference's, or the caller's with a made-up state and seeded noise
    const uint32_t chunk = modelCfg.actionChunk;
    const uint32_t actionDim = modelCfg.actionDim;
    std::vector<float> stateRaw = { -0.05f, 0.02f, 1.10f, 3.10f, -0.10f, 0.05f, 0.03f, -0.03f };
    std::vector<float> noise = jepa::sampleNoise(size_t(chunk) * actionDim, 0);

    std::optional<jepa::Verifier> verifier;
    if (!options.verifyDir.empty())
    {
        verifier.emplace(options.verifyDir, fp16);
        options.task = readText(options.verifyDir + "/task.txt");
        options.imagePaths = { options.verifyDir + "/image0.png", options.verifyDir + "/image1.png" };
        stateRaw = verifier->stateRaw;
        noise = verifier->noise;
    }
    if (options.imagePaths.size() != modelCfg.cameras)
        throw std::invalid_argument("VLA-JEPA-LIBERO takes 2 camera views");

    // Preprocess: views, prompt, state
    const uint32_t S = modelCfg.visionSize;
    std::vector<float> pixels;
    for (const std::string& path : options.imagePaths)
    {
        printf("Image: %s\n", path.c_str());
        const std::vector<float> view = jepa::loadView(path, modelCfg);
        pixels.insert(pixels.end(), view.begin(), view.end());
    }
    printf("Task: \"%s\"\n", options.task.c_str());
    const std::vector<int> ids = jepa::promptTokens(tokenizer, options.task, modelCfg);
    const uint32_t promptLength = uint32_t(ids.size());
    const std::vector<float> state = normalizer.normalizeState(stateRaw);

    Tensor inImages = Tensor({ modelCfg.cameras, 3, S, S }).setFloats(pixels);
    Tensor promptTokenIds = Tensor({ promptLength }).setData(ids.data());
    Tensor inState = Tensor({ 1, modelCfg.stateDim }).setFloats(state);
    Tensor actions = Tensor({ chunk, actionDim }).setFloats(noise);

    // Warm-up
    net.prefill(inImages, promptTokenIds, inState);
    net.decode(&actions);
    net.sync();

    if (options.profile)
    {
        net.resetProfileRecords();
        net.prefill(inImages, promptTokenIds, inState);
        printf("\n--- GPU profile: prefill ---\n");
        net.printProfile();
        actions = Tensor({ chunk, actionDim }).setFloats(noise);
        net.decode(&actions);
        printf("\n--- GPU profile: %u denoise steps ---\n", net.runtimeCfg.denoiseSteps);
        net.printProfile();
    }

    // Timed runs: prefill, then the 4 Euler steps, then the whole chunk
    const uint32_t imageTokens = modelCfg.cameras * modelCfg.tokensPerImage();
    double prefillMs = 0, denoiseMs = 0, totalMs = 0;
    std::vector<float> result, first;
    bool repeatsIdentical = true;
    for (int r = 0; r < options.repeats; ++r)
    {
        const auto t0 = std::chrono::steady_clock::now();
        net.prefill(inImages, promptTokenIds, inState);
        net.sync();
        const double p = msSince(t0);

        actions = Tensor({ chunk, actionDim }).setFloats(noise);
        const auto t1 = std::chrono::steady_clock::now();
        net.decode(&actions);
        result = jepa::toFloats(actions);   // downloads, so the GPU is done
        const double d = msSince(t1);
        if (r == 0)
            first = result;
        repeatsIdentical = repeatsIdentical && std::memcmp(first.data(), result.data(), result.size() * 4) == 0;

        prefillMs += p;
        denoiseMs += d;
        totalMs += msSince(t0);
    }
    printf("\nPrefill %u image + %u text tokens: %.1f ms (mean of %d)\n", imageTokens, promptLength - imageTokens,
           prefillMs / options.repeats, options.repeats);
    printf("Denoise %u steps: %.1f ms\n", net.runtimeCfg.denoiseSteps, denoiseMs / options.repeats);
    printf("Action chunk total: %.1f ms\n", totalMs / options.repeats);
    printf("Repeats bit-identical: %s\n", repeatsIdentical ? "yes" : "NO");
    for (float v : result)
        if (!std::isfinite(v))
            throw std::runtime_error("non-finite action");
    if (!options.dumpPath.empty())
    {
        std::ofstream dump(options.dumpPath, std::ios::binary);
        dump.write(reinterpret_cast<const char*>(result.data()), std::streamsize(result.size() * sizeof(float)));
    }

    // Postprocess
    const std::vector<float> robot = normalizer.postprocess(result);

    printf("\n=== Action chunk (%u steps x %u dims: xyz, rpy, gripper) ===\n", chunk, actionDim);
    printf("  normalized                                                  | robot\n");
    for (uint32_t t = 0; t < chunk; ++t)
    {
        printf("  t%-2u", t);
        for (uint32_t d = 0; d < actionDim; ++d)
            printf(" % .4f", result[size_t(t) * actionDim + d]);
        printf("  |");
        for (uint32_t d = 0; d < actionDim; ++d)
            printf(" % .4f", robot[size_t(t) * actionDim + d]);
        printf("\n");
    }
    if (!verifier)
        return 0;

    // The same chunk again, every stage read back
    printf("\n=== Comparison with %s (%s) ===\n", options.verifyDir.c_str(), fp16 ? "FP16" : "FP32");
    verifier->checkPixels(pixels);
    verifier->checkPrompt(ids);
    verifier->checkState(state);

    Tensor imageTok, deep0, deep1, deep2, hidden0, hiddenMid, cond;
    net.prefill(inImages, promptTokenIds, inState,
                {
                    { "outImageTokens", &imageTok },
                    { "outDeep0", &deep0 },
                    { "outDeep1", &deep1 },
                    { "outDeep2", &deep2 },
                    { "outHidden0", &hidden0 },
                    { "outHiddenMid", &hiddenMid },
                    { "outCond", &cond },
                });
    verifier->check("image tokens", "image_tokens", jepa::toFloats(imageTok), 1e-4, 2e-2);
    verifier->check("deepstack 0", "deepstack0", jepa::toFloats(deep0), 1e-4, 2e-2);
    verifier->check("deepstack 1", "deepstack1", jepa::toFloats(deep1), 1e-4, 2e-2);
    verifier->check("deepstack 2", "deepstack2", jepa::toFloats(deep2), 1e-4, 2e-2);
    verifier->checkBlock0(jepa::toFloats(hidden0), ids, modelCfg.imageTokenId);
    verifier->check("decoder block 13", "hidden_layer13", jepa::toFloats(hiddenMid), 1e-4, 5e-2);
    verifier->check("conditioning [32]", "cond", jepa::toFloats(cond), 1e-4, 5e-2);
    if (verifier->has("dit_prefix"))
        verifier->check("DiT prefix [33]", "dit_prefix", jepa::toFloats(net.prefix), 1e-5, 5e-3);

    actions = Tensor({ chunk, actionDim }).setFloats(noise);
    std::vector<std::vector<float>> afterStep;
    net.rewind();
    for (uint32_t k = 0; k < net.runtimeCfg.denoiseSteps; ++k)
    {
        net.denoise(&actions);
        afterStep.push_back(jepa::toFloats(actions));
    }
    verifier->checkSteps(afterStep);
    verifier->checkActions(result, robot);   // of the timed run above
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
        fprintf(stderr, "demo-vla_jepa: %s\n", error.what());
        return 2;
    }
}
