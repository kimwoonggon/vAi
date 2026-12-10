/*=============================================================================
  Written by   (contributor)
  Test         vai-app-load-cycles: loads and unloads models in ONE process, the
               way the app swaps them, and prints one JSON line per cycle:
                 the model, the greedy token ids of a short fixed turn (the
                 numerics check: they must not change with the memory fix),
                 and the process footprint after load+turn and after unload.

    vai-app-load-cycles IMAGE SPEC [SPEC ...]
      SPEC  KIND=DIR[:fp32]   e.g. gemma3-1b=/models/gemma3-1b; sam3=DIR segments "dog"
                              in IMAGE (prefillMs: ViT + FPN, decodeMs: the prompt)
      IMAGE a picture for the vision-language kinds

  The specs run in order, each one a cycle; repeat a spec to load it again.
  Exits non-zero when a load or a turn throws (a Vulkan failure aborts the
  process instead; that is what the old leak did at the sixth load).
=============================================================================*/

#include "process_memory.h"
#include "sam3_engine.h"
#include "text_engines.h"
#include "vkinfo.h"
#include "eva_optional.h"

#include "vai/engine/neural-net.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace vai_app;

namespace {

double gBaseRss = 0, gBaseVk = 0, gBaseKernel = 0;

// RSS, VK_EXT_memory_budget usage, the kernel's GPU line and the pools, with each one's change
// from the start (what an unload should come back to).
std::string memJson()
{
    const ProcessMemory m = processMemory();
    double vkUsage = -1, vkBudget = -1;
    memoryBudgetMiB(vkUsage, vkBudget);
    std::string why;
    const double kernel = gpuMemInfoMiB(getpid(), why);
    // A driver without VK_EXT_memory_budget, or one that reports 0 (it does not count this
    // process there): unreadable, "—" in the table, not a measured 0.
    if (vkUsage <= 0)
        vkUsage = vkBudget = -1;
    char buf[1400];
    std::snprintf(buf, sizeof buf,
                  "{\"rssMiB\":%.1f,\"footprintMiB\":%.1f,\"vkUsageMiB\":%.1f,\"vkBudgetMiB\":%.1f,"
                  "\"kernelGpuMiB\":%.1f,\"kernelGpuWhy\":\"%s\",\"dRssMiB\":%.1f,\"dVkMiB\":%.1f,\"dKernelGpuMiB\":%.1f,\"pools\":%s,\"vk\":%s}",
                  m.residentMiB, m.footprintMiB, vkUsage, vkBudget, kernel, why.c_str(), m.residentMiB - gBaseRss,
                  vkUsage < 0 || gBaseVk < 0 ? 0.0 : vkUsage - gBaseVk, kernel < 0 || gBaseKernel < 0 ? 0.0 : kernel - gBaseKernel,
                  gpuPoolJson().c_str(), vaiapp::liveObjectCounts(vai::getVaiDevice()).c_str());
    return buf;
}

}   // namespace

int main(int argc, char** argv)
{
#if defined(__APPLE__)
    const char* icd = "/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json";
    if (!getenv("VK_ICD_FILENAMES") && std::filesystem::exists(icd))
        setenv("VK_ICD_FILENAMES", icd, 0);
#endif
    if (argc < 3)
    {
        std::fprintf(stderr, "usage: vai-app-load-cycles IMAGE KIND=DIR[:fp32] [KIND=DIR[:fp32] ...]\n");
        return 2;
    }
    const std::string image = argv[1];
    {
        // The baseline: the device made (vAi's own, as the app has it before any load) and idle.
        releaseIdleGpuMemory();
        double u = -1, b = -1;
        memoryBudgetMiB(u, b);
        gBaseRss = processMemory().residentMiB;
        gBaseVk = u > 0 ? u : -1;
        std::string why;
        gBaseKernel = gpuMemInfoMiB(getpid(), why);
        if (gBaseKernel < 0 && why == "no line")
            gBaseKernel = 0;   // listed only once it holds GPU memory
    }
    std::printf("{\"cycle\":0,\"stage\":\"start\",\"pid\":%d,\"android\":%s,\"memory\":%s,\"device\":%s}\n",
                int(getpid()),
#if defined(__ANDROID__)
                "true",
#else
                "false",
#endif
                memJson().c_str(), vaiDeviceJson().c_str());
    std::fflush(stdout);

    const std::atomic<bool> never{ false };
    for (int i = 2; i < argc; ++i)
    {
        std::string spec = argv[i];
        bool fp16 = true;
        if (spec.size() > 5 && spec.compare(spec.size() - 5, 5, ":fp32") == 0)
        {
            fp16 = false;
            spec.resize(spec.size() - 5);
        }
        const auto eq = spec.find('=');
        if (eq == std::string::npos)
        {
            std::fprintf(stderr, "bad spec %s\n", argv[i]);
            return 2;
        }
        const std::string kind = spec.substr(0, eq), dir = spec.substr(eq + 1);
        try
        {
            if (kind == "sam3")
            {
                {
                    // SAM 3.1: the image's ViT + FPN, then "dog"; what stands in for token ids
                    // is every instance above 0.5 (score, pixel box), rounded for the diff.
                    auto engine = createSam3Engine(dir, fp16, nullptr, never);
                    engine->setImageFile(image);
                    const Sam3Result r = engine->segment("dog", 0.5f);
                    std::string kept = "[";
                    for (size_t k = 0; k < r.instances.size(); ++k)
                    {
                        const auto& in = r.instances[k];
                        char buf[160];
                        std::snprintf(buf, sizeof buf, "%s[%u,%.4f,%.1f,%.1f,%.1f,%.1f]", k ? "," : "", in.query,
                                      in.score, in.box[0], in.box[1], in.box[2], in.box[3]);
                        kept += buf;
                    }
                    kept += "]";
                    std::printf("{\"cycle\":%d,\"stage\":\"loaded\",\"model\":\"sam3\",\"precision\":\"%s\","
                                "\"loadMs\":%.0f,\"prefillMs\":%.1f,\"decodeMs\":%.1f,\"newTokens\":0,"
                                "\"tokenIds\":%s,\"memory\":%s}\n",
                                i - 1, fp16 ? "FP16" : "FP32", engine->loadMs, engine->imageMs, r.promptMs, kept.c_str(),
                                memJson().c_str());
                    std::fflush(stdout);
                }
                const size_t trimmed = trimGpuMemory(true);
                std::printf("{\"cycle\":%d,\"stage\":\"unloaded\",\"model\":\"sam3\",\"trimmedBytes\":%zu,"
                            "\"memory\":%s}\n",
                            i - 1, trimmed, memJson().c_str());
                std::fflush(stdout);
                continue;
            }
            std::string ids = "[";
            {
                auto engine = createTextEngine(kind, dir, fp16, 2048, nullptr, never);
                const bool vlm = engine->acceptsImages();
                GenParams greedy{ .temperature = 0.f, .topK = 1, .maxNewTokens = 16 };
                const GenStats s = engine->generate(
                    vlm ? "Describe this image in one sentence." : "What is the capital of France?",
                    vlm ? std::vector<std::string>{ image } : std::vector<std::string>{}, greedy,
                    [](const std::string&) {}, never);
                for (size_t k = 0; k < s.tokenIds.size(); ++k)
                    ids += (k ? "," : "") + std::to_string(s.tokenIds[k]);
                ids += "]";
                std::printf("{\"cycle\":%d,\"stage\":\"loaded\",\"model\":\"%s\",\"precision\":\"%s\","
                            "\"loadMs\":%.0f,\"prefillMs\":%.1f,\"decodeMs\":%.1f,\"newTokens\":%u,"
                            "\"tokenIds\":%s,\"memory\":%s}\n",
                            i - 1, kind.c_str(), fp16 ? "FP16" : "FP32", engine->loadMs, s.prefillMs,
                            s.decodeMs, s.newTokens, ids.c_str(), memJson().c_str());
                std::fflush(stdout);
            }   // the engine (net, weights, KV cache) is destroyed here, as in textUnload
            const size_t trimmed = trimGpuMemory(true);
            std::printf("{\"cycle\":%d,\"stage\":\"unloaded\",\"model\":\"%s\",\"trimmedBytes\":%zu,"
                        "\"memory\":%s}\n",
                        i - 1, kind.c_str(), trimmed, memJson().c_str());
            std::fflush(stdout);
        }
        catch (const std::exception& e)
        {
            std::printf("{\"cycle\":%d,\"stage\":\"error\",\"model\":\"%s\",\"error\":%s}\n", i - 1,
                        kind.c_str(), jsonString(e.what()).c_str());
            return 1;
        }
    }
    return 0;
}
