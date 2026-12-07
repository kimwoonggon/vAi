/*=============================================================================
  Written by   (contributor)
  CLI          vai-app-cli: the app's engines without the JVM.

    vai-app-cli KIND MODEL_DIR "prompt" [--image FILE] [--fp32] [--tokens N]
                [--temperature T] [--top-k K] [--context N]

  Streams the reply to stdout, then one JSON line of statistics (GenStats).
=============================================================================*/

#include "text_engines.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace vai_app;

int main(int argc, char** argv)
{
#if defined(__APPLE__)
    const char* icd = "/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json";
    if (!getenv("VK_ICD_FILENAMES") && std::filesystem::exists(icd))
        setenv("VK_ICD_FILENAMES", icd, 0);
#endif
    if (argc < 4)
    {
        fprintf(stderr, "usage: %s KIND MODEL_DIR PROMPT [--image F] [--fp32] [--tokens N] [--temperature T] "
                        "[--top-k K] [--context N]\n  kinds: %s\n",
                argv[0], knownKinds().c_str());
        return 2;
    }
    const std::string kind = argv[1], dir = argv[2], prompt = argv[3];
    std::vector<std::string> images;
    bool fp16 = true;
    GenParams params{ .temperature = 0.0f, .topK = 40, .maxNewTokens = 64 };
    uint32_t context = 2048;
    for (int i = 4; i < argc; ++i)
    {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc)
            {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--image")
            images.push_back(next());
        else if (a == "--fp32")
            fp16 = false;
        else if (a == "--tokens")
            params.maxNewTokens = uint32_t(std::stoul(next()));
        else if (a == "--temperature")
            params.temperature = std::stof(next());
        else if (a == "--top-k")
            params.topK = uint32_t(std::stoul(next()));
        else if (a == "--context")
            context = uint32_t(std::stoul(next()));
        else
        {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    try
    {
        std::atomic<bool> stop{ false };
        auto engine = createTextEngine(
            kind, dir, fp16, context, [](const std::string& s) { fprintf(stderr, "[load] %s\n", s.c_str()); }, stop);
        GenStats s = engine->generate(prompt, images, params, [](const std::string& piece) {
            fwrite(piece.data(), 1, piece.size(), stdout);
            fflush(stdout);
        }, stop);
        printf("\n{\"loadMs\":%.1f,\"promptTokens\":%u,\"newTokens\":%u,\"prefillMs\":%.1f,\"decodeMs\":%.1f,"
               "\"stopReason\":%s}\n",
               engine->loadMs, s.promptTokens, s.newTokens, s.prefillMs, s.decodeMs, jsonString(s.stopReason).c_str());
        return 0;
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
