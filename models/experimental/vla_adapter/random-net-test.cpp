/*=============================================================================
  Written by   (contributor)
  Test         test-vla_adapter — the whole VLA-Adapter network with random
               weights against the official classes (random-net-reference.py),
               through the port's own Net and openhelix::loadWeights.
                 test-vla_adapter [--fp32] DIR
               DIR/ckpt holds the random checkpoint (official key names); every
               DIR/P<n>/ is one policy step with a prompt of n tokens.

               What it pins that the trained-weight --verify cannot: LayerScale
               and the DINOv2 registers at values far from their trained ones,
               every head gate at 0.3 .. 0.9, a Qwen2 block on random inputs
               (hidden_states[1] is one decoder block), and the head's action
               rows at three prompt lengths (each moves 512 + P - 1).

               Tolerance (rel L2 per stage), by what the stack does, not by what
               passes (python/tests/node_check.py): FP32 = deep fp32 reductions,
               1e-4; FP16 = fp16 storage through 2..24 blocks, 2e-2; the chunk's
               max |diff| 1e-4 / 3e-2 (inputs O(1)). The two towers run 2 blocks
               (the official depth is 3; Prismatic reads block 1).
=============================================================================*/

#include "net.h"
#include "openhelix-weights.h"
#include "verify.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace vai;
namespace va = model::experimental::vla_adapter;


int main(int argc, char** argv)
{
    Dtype dtype = Dtype::Fp16;
    std::string dir;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--fp32")
            dtype = Dtype::Fp32;
        else
            dir = arg;
    }
    if (dir.empty())
    {
        fprintf(stderr, "usage: test-vla_adapter [--fp32] DIR\n");
        return 2;
    }
    const bool fp16 = dtype == Dtype::Fp16;

    va::ModelConfig cfg = va::ModelConfig::liberoSpatial();
    cfg.dino.nBlocks = 2;
    cfg.siglip.nBlocks = 2;
    cfg.vocabSize = 2048;

    va::Net net({ .wDefaultDtype = dtype, .oDefaultDtype = dtype }, cfg);
    va::openhelix::loadWeights(net, vai::Checkpoint(dir + "/ckpt"));

    const va::Limit stage = { 1e-4, 2e-2 };
    bool passed = true;
    std::vector<std::string> cases;
    for (const auto& entry : std::filesystem::directory_iterator(dir))
        if (entry.is_directory() && entry.path().filename().string().starts_with("P"))
            cases.push_back(entry.path().string());
    std::sort(cases.begin(), cases.end());
    for (const std::string& c : cases)
    {
        va::Verifier v(c, fp16);
        printf("\n=== %s (%s) ===\n", c.c_str(), fp16 ? "FP16" : "FP32");
        const std::vector<float> idsF = v.load("input_ids");
        const std::vector<int> prompt(idsF.begin(), idsF.end());
        const std::vector<float> views = v.load("pixels");
        const std::vector<float> proprio = v.load("proprio");
        net.setPromptLength(uint32_t(prompt.size()));
        v.checkLayout(
            uint32_t(prompt.size()), cfg.numPatches(), net.firstActionRow(), uint32_t(net.sequenceIds(prompt).size()));

        Tensor actions, dino, siglip, projector, embeds, h1, h12, h23, h24, prop, x0, b0, b1, b11, b22;
        net(views,
            prompt,
            proprio,
            &actions,
            { { "outDino", &dino },
              { "outSiglip", &siglip },
              { "outProjector", &projector },
              { "outEmbeds", &embeds },
              { "outHidden1", &h1 },
              { "outHidden12", &h12 },
              { "outHidden23", &h23 },
              { "outHidden24", &h24 },
              { "outProprio", &prop },
              { "outX0", &x0 },
              { "outBlock0", &b0 },
              { "outBlock1", &b1 },
              { "outBlock11", &b11 },
              { "outBlock22", &b22 } });
        v.check("DINOv2 (2 blocks, LS, reg)", "dino", va::toFloats(dino), stage);
        v.check("SigLIP (2 blocks)", "siglip", va::toFloats(siglip), stage);
        v.check("projector", "projector", va::toFloats(projector), stage);
        v.check("LLM inputs_embeds", "embeds", va::toFloats(embeds), stage);
        v.check("Qwen2 block 0 (hidden 1)", "hidden_1", va::toFloats(h1), stage);
        v.check("LLM hidden_states[12]", "hidden_12", va::toFloats(h12), stage);
        v.check("LLM hidden_states[23]", "hidden_23", va::toFloats(h23), stage);
        v.check("LLM hidden_states[24]", "hidden_24", va::toFloats(h24), stage);
        v.check("proprio token", "proprio_token", va::toFloats(prop), stage);
        v.checkRows("head x0", "head_x0", va::toFloats(x0), 0, 896, stage);
        v.checkRows("head block 0", "head_blocks", va::toFloats(b0), 0, 896, stage);
        v.checkRows("head block 1", "head_blocks", va::toFloats(b1), 8, 896, stage);
        v.checkRows("head block 11", "head_blocks", va::toFloats(b11), 88, 896, stage);
        v.checkRows("head block 22", "head_blocks", va::toFloats(b22), 176, 896, stage);
        const std::vector<float> a = va::toFloats(actions);
        v.checkFinite("finite (chunk)", a);
        // the chunk, max |diff|
        {
            const std::vector<float> ref = v.load("actions_norm");
            double m = 0;
            for (size_t i = 0; i < ref.size(); ++i)
                m = std::max(m, double(std::abs(a[i] - ref[i])));
            const double lim = fp16 ? 3e-2 : 1e-4;
            const bool ok = a.size() == ref.size() && m <= lim;
            printf("  [%s] %-28s max |diff| %.3e (limit %.1e)\n", ok ? " ok " : "FAIL", "normalized chunk", m, lim);
            passed = passed && ok;
        }
        passed = v.finish() && passed;
    }
    printf("\nRandom-net test %s\n", passed ? "PASSED" : "FAILED");
    return passed ? 0 : 1;
}
