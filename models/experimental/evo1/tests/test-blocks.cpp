/*=============================================================================
  Written by   (contributor)
  Task         Block-level random-weight tests (independent verifier): one InternViT
               block, one Qwen2 decoder block under flash-attn's varlen semantics (RoPE
               at prompt positions 700.., a masked run inside the attended rows), one
               action-head block, each against the official PyTorch module (float64),
               in FP32 and FP16.
                 test-evo1-blocks DIR     (DIR/blocks.safetensors from tests/blocks.py)
               Exits 1 on a mismatch.

               Tiers (rel L2 over the block output; max |diff| printed), set from
               python/tests/node_check.py's tiers, then checked against measurement:
                 FP32 1e-5   node_check's FP32 tier (fp32 arithmetic and reductions);
                             measured 4-6e-7 (M3 Pro, KosmicKrisp).
                 FP16 2e-3   ~4 FP16 roundings (2^-11 each) through the block; node_check's
                             FP16 tier is (1e-3, 5e-3) per kernel. Measured 3.3-4.1e-4.
               The output includes the residual (x + ...), which hides branch errors, so
               the branch alone (y - x) is also checked against (y_ref - x):
                 FP32 1e-4, FP16 5e-3 (measured 1.2-1.5e-6 / 0.9-1.4e-3).
=============================================================================*/

#include "models/experimental/evo1/groups/action-head.h"
#include "models/experimental/evo1/groups/decoder.h"
#include "models/experimental/evo1/groups/vision-encoder.h"
#include "models/experimental/evo1/net.h"
#include "models/experimental/evo1/verify.h"
#include "vai/engine/weights.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <utility>
#include <vector>

using namespace vai;
namespace evo = model::experimental::evo1;
namespace gr00t = model::experimental::gr00t17::group;

static bool g_ok = true;

static std::vector<float> floatsOf(const Checkpoint& ckpt, const std::string& key)
{
    const Tensor t(ckpt[key], Dtype::Fp32);
    const float* v = static_cast<const float*>(t.hostData());
    return { v, v + t.numElements() };
}

// A checkpoint tensor at dt, through the host (shape kept).
static Tensor wt(const Checkpoint& ckpt, const std::string& key, Dtype dt)
{
    const Tensor t(ckpt[key], Dtype::Fp32);
    const float* v = static_cast<const float*>(t.hostData());
    return Tensor(t.shape(), dt).setFloats(std::vector<float>(v, v + t.numElements()));
}

static void compare(
    const char* name, const std::vector<float>& got, const std::vector<float>& ref, const std::vector<float>& x,
    double limit, double branchLimit)
{
    double err = 0, norm = 0, maxd = 0, berr = 0, bnorm = 0;
    bool finite = got.size() == ref.size();
    for (size_t i = 0; finite && i < ref.size(); ++i)
    {
        const double d = double(got[i]) - ref[i];
        finite = std::isfinite(d);
        err += d * d;
        norm += double(ref[i]) * ref[i];
        maxd = std::max(maxd, std::abs(d));
        const double b = double(ref[i]) - x[i];
        berr += d * d;
        bnorm += b * b;
    }
    const double rel = finite ? std::sqrt(err / norm) : INFINITY;
    const double brel = finite ? std::sqrt(berr / bnorm) : INFINITY;
    if (got.size() != ref.size() || !finite)
        printf("    (size %zu vs %zu, first %f)\n", got.size(), ref.size(), got.empty() ? 0.f : got[0]);
    const bool ok = rel <= limit && brel <= branchLimit;
    g_ok = g_ok && ok;
    printf(
        "  [%s] %-22s rel L2 %.2e (limit %.0e)  branch rel L2 %.2e (limit %.0e)  max |diff| %.3e\n",
        ok ? " ok " : "FAIL",
        name,
        rel,
        limit,
        brel,
        branchLimit,
        maxd);
}

// Inputs enter at the net's activation dtype, as the producing nodes write them in Net
// (an FP32 tensor into an FP16 block's residual is read as FP16 bits).
static NeuralNetConfig netCfg(Dtype dt)
{
    return { .wDefaultDtype = dt, .oDefaultDtype = dt };
}

static eva::Buffer hostBuffer(NeuralNet& net, uint32_t words)
{
    return net.device().createBuffer({
        .size = words * sizeof(uint32_t),
        .usage = eva::BUFFER_USAGE::STORAGE_BUFFER,
        .reqMemProps = eva::MEMORY_PROPERTY::HOST_VISIBLE | eva::MEMORY_PROPERTY::HOST_COHERENT,
    });
}

// ---------------------------------------------------------------- InternViT
struct VitNet : NeuralNet
{
    evo::group::VisionBlock block;
    VitNet(Dtype dt, const evo::ModelConfig& cfg)
    : NeuralNet(netCfg(dt))
    , block(evo::group::VisionBlock::Config{ .base = cfg.vision })
    {
        input("x") - block - output("y");
    }
};

static void testVit(const Checkpoint& ckpt, Dtype dt)
{
    const evo::ModelConfig cfg = evo::ModelConfig::libero();
    VitNet net(dt, cfg);
    auto ln = [&](auto& n, const std::string& p) {
        n["scale"] = wt(ckpt, p + ".weight", Dtype::Fp32);
        n["shift"] = wt(ckpt, p + ".bias", Dtype::Fp32);
    };
    auto lin = [&](auto& l, const std::string& p) {
        l["weight"] = wt(ckpt, p + ".weight", dt);
        l["bias"] = wt(ckpt, p + ".bias", dt);
    };
    // Same fold as mint-weights.h: W' = diag(ls) W, b' = ls b.
    auto scaled = [&](auto& l, const std::string& p, const std::string& ls) {
        std::vector<float> w = floatsOf(ckpt, p + ".weight"), b = floatsOf(ckpt, p + ".bias"), s = floatsOf(ckpt, ls);
        const uint32_t o = uint32_t(b.size()), in = uint32_t(w.size() / b.size());
        for (uint32_t r = 0; r < o; ++r)
        {
            for (uint32_t c = 0; c < in; ++c)
                w[size_t(r) * in + c] *= s[r];
            b[r] *= s[r];
        }
        l["weight"] = Tensor({ o, in }, dt).setFloats(std::move(w));
        l["bias"] = Tensor({ o }, dt).setFloats(std::move(b));
    };
    ln(net.block.norm1, "vit.norm1");
    ln(net.block.norm2, "vit.norm2");
    lin(net.block.mhAttn.projQKV, "vit.attn.qkv");
    scaled(net.block.mhAttn.projOut, "vit.attn.proj", "vit.ls1");
    lin(net.block.ffn.fc1, "vit.mlp.fc1");
    scaled(net.block.ffn.fc2, "vit.mlp.fc2", "vit.ls2");

    const std::vector<float> x = floatsOf(ckpt, "vit.x");
    Tensor y;
    net({ { "x", Tensor({ 2, 65, 1024 }, dt).setFloats(x) } }, { { "y", &y } });
    net.sync();
    compare(
        "InternViT block",
        evo::toFloats(y),
        floatsOf(ckpt, "vit.y"),
        x,
        dt == Dtype::Fp32 ? 1e-5 : 2e-3,
        dt == Dtype::Fp32 ? 1e-4 : 5e-3);
}

// ---------------------------------------------------------------- Qwen2 decoder block
struct DecNet : NeuralNet
{
    evo::group::DecoderBlock block;
    eva::Buffer mask, positions;
    DecNet(Dtype dt, const evo::ModelConfig& cfg, uint32_t T)
    : NeuralNet(netCfg(dt))
    , block({ .base = cfg.language, .tokens = T })
    {
        input("x") - block - output("y");
        mask = createCausalMask(device(), 1);
        block.mhAttn.attn.setCausalMask(mask);
        positions = hostBuffer(*this, T * 3);
        block.mhAttn.setPositions(positions);
    }
};

static void testDecoder(const Checkpoint& ckpt, Dtype dt)
{
    const evo::ModelConfig cfg = evo::ModelConfig::libero();
    const std::vector<float> x = floatsOf(ckpt, "dec.x"), pos = floatsOf(ckpt, "dec.positions");
    const uint32_t T = uint32_t(x.size() / 896), valid = uint32_t(floatsOf(ckpt, "dec.valid")[0]);
    DecNet net(dt, cfg, T);
    auto& b = net.block;
    b.norm1["scale"] = wt(ckpt, "dec.input_layernorm.weight", Dtype::Fp32);
    b.norm2["scale"] = wt(ckpt, "dec.post_attention_layernorm.weight", Dtype::Fp32);
    const std::array projections = {
        std::pair{ &b.mhAttn.projQ, "q_proj" },
        std::pair{ &b.mhAttn.projK, "k_proj" },
        std::pair{ &b.mhAttn.projV, "v_proj" },
    };
    for (const auto& [node, name] : projections)
    {
        (*node)["weight"] = wt(ckpt, std::string("dec.self_attn.") + name + ".weight", dt);
        (*node)["bias"] = wt(ckpt, std::string("dec.self_attn.") + name + ".bias", dt);
    }
    b.mhAttn.projOut["weight"] = wt(ckpt, "dec.self_attn.o_proj.weight", dt);
    std::vector<float> gateUp = floatsOf(ckpt, "dec.mlp.gate_proj.weight");
    const std::vector<float> up = floatsOf(ckpt, "dec.mlp.up_proj.weight");
    gateUp.insert(gateUp.end(), up.begin(), up.end());
    b.ffn.gateValue["weight"] = Tensor({ 2 * 4864, 896 }, dt).setFloats(std::move(gateUp));
    b.ffn.out["weight"] = wt(ckpt, "dec.mlp.down_proj.weight", dt);

    uint32_t* p = (uint32_t*)net.positions.map();
    for (uint32_t r = 0; r < valid; ++r)
        p[3 * r] = p[3 * r + 1] = p[3 * r + 2] = uint32_t(pos[r]);
    b.setValidRows(valid, T);

    Tensor y;
    net({ { "x", Tensor({ T, 896 }, dt).setFloats(x) } }, { { "y", &y } });
    net.sync();
    const std::vector<float> got = evo::toFloats(y), ref = floatsOf(ckpt, "dec.y");
    const double lim = dt == Dtype::Fp32 ? 1e-5 : 2e-3, blim = dt == Dtype::Fp32 ? 1e-4 : 5e-3;
    compare("Qwen2 block (all)", got, ref, x, lim, blim);
    const size_t s = size_t(valid) * 896;
    compare(
        "Qwen2 block attended",
        { got.begin(), got.begin() + s },
        { ref.begin(), ref.begin() + s },
        { x.begin(), x.begin() + s },
        lim,
        blim);
    compare(
        "Qwen2 block masked",
        { got.begin() + s, got.end() },
        { ref.begin() + s, ref.end() },
        { x.begin() + s, x.end() },
        lim,
        blim);
}

// ---------------------------------------------------------------- action-head block
struct HeadNet : NeuralNet
{
    evo::group::HeadBlock block;
    gr00t::KvProjection kv;
    HeadNet(Dtype dt, const evo::ModelConfig& cfg)
    : NeuralNet(netCfg(dt))
    , block(cfg.action)
    , kv({ .base = cfg.action, .contextDim = cfg.language.embedDim })
    {
        input("x") - block - output("y");
        input("cond") - "cond" / block;
        input("ctx") - kv;
        kv / "K" - "K" / block;
        kv / "V" - "V" / block;
        for (auto& s : block.condRows)
            s.setODtype(Dtype::Fp32, dtypeKey());
    }
};

static void testHead(const Checkpoint& ckpt, Dtype dt)
{
    const evo::ModelConfig cfg = evo::ModelConfig::libero();
    HeadNet net(dt, cfg);
    const uint32_t D = 896;
    auto& b = net.block;
    const std::vector<float>
        w = floatsOf(ckpt, "head.attn.in_proj_weight"),
        bias = floatsOf(ckpt, "head.attn.in_proj_bias");
    auto part = [&](auto& lin, uint32_t k) {
        lin["weight"] =
            Tensor({ D, D }, dt)
                .setFloats(std::vector<float>(w.begin() + size_t(k) * D * D, w.begin() + size_t(k + 1) * D * D));
        lin["bias"] = Tensor({ D }, dt).setFloats(
            std::vector<float>(bias.begin() + size_t(k) * D, bias.begin() + size_t(k + 1) * D));
    };
    part(b.crossAttn.projQ, 0);
    part(net.kv.projK, 1);
    part(net.kv.projV, 2);
    b.crossAttn.projOut["weight"] = wt(ckpt, "head.attn.out_proj.weight", dt);
    b.crossAttn.projOut["bias"] = wt(ckpt, "head.attn.out_proj.bias", dt);
    b.norm1["scale"] = wt(ckpt, "head.norm1.weight", Dtype::Fp32);
    b.norm1["shift"] = wt(ckpt, "head.norm1.bias", Dtype::Fp32);
    b.ffn.fc1["weight"] = wt(ckpt, "head.ff.0.weight", dt);
    b.ffn.fc1["bias"] = wt(ckpt, "head.ff.0.bias", dt);
    b.ffn.fc2["weight"] = wt(ckpt, "head.ff.2.weight", dt);
    b.ffn.fc2["bias"] = wt(ckpt, "head.ff.2.bias", dt);

    // cond: norm2's scale, then its shift plus the time embedding (as the step table).
    std::vector<float> cond = floatsOf(ckpt, "head.norm2.weight");
    const std::vector<float> shift = floatsOf(ckpt, "head.norm2.bias"), t = floatsOf(ckpt, "head.time");
    for (uint32_t d = 0; d < D; ++d)
        cond.push_back(shift[d] + t[d]);

    const std::vector<float> x = floatsOf(ckpt, "head.x"), ctx = floatsOf(ckpt, "head.ctx");
    Tensor y;
    net({ { "x", Tensor({ 50, D }, dt).setFloats(x) },
          { "cond", Tensor({ 2, D }, Dtype::Fp32).setFloats(cond) },
          { "ctx", Tensor({ uint32_t(ctx.size() / D), D }, dt).setFloats(ctx) } },
        { { "y", &y } });
    net.sync();
    compare(
        "action-head block",
        evo::toFloats(y),
        floatsOf(ckpt, "head.y"),
        x,
        dt == Dtype::Fp32 ? 1e-5 : 2e-3,
        dt == Dtype::Fp32 ? 1e-4 : 5e-3);
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        fprintf(stderr, "usage: test-evo1-blocks DIR\n");
        return 2;
    }
    try
    {
        const Checkpoint ckpt(argv[1]);
        std::vector<Dtype> dts = { Dtype::Fp32, Dtype::Fp16 };
        if (argc > 2)
            dts = { std::string(argv[2]) == "fp16" ? Dtype::Fp16 : Dtype::Fp32 };
        for (Dtype dt : dts)
        {
            printf("=== %s ===\n", dt == Dtype::Fp32 ? "FP32" : "FP16");
            testVit(ckpt, dt);
            testDecoder(ckpt, dt);
            testHead(ckpt, dt);
        }
    }
    catch (const std::exception& e)
    {
        fprintf(stderr, "test-evo1-blocks: %s\n", e.what());
        return 2;
    }
    printf("Block tests %s\n", g_ok ? "PASSED" : "FAILED");
    return g_ok ? 0 : 1;
}
