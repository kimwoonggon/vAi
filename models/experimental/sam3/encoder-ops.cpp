/*=============================================================================
  Written by   (contributor)
  Bench        bench-sam3-encoder-ops - the ViT's attention and Linear shapes, one
               node at a time
               Usage: bench-sam3-encoder-ops [--repeats n] [--dump dir] [--only attn|linear]

               Attention (Dh 64, 16 heads, fp16, the ViT's 2D RoPE): the window
               blocks' [9, 16, 576, 64] and the global blocks' [1, 16, 5184, 64],
               plus Dh 32 / no RoPE (the DETR encoder's [1, 8, 5184, 32]). Each shape
               runs on the tiled kernel (the default) and on the scalar FA
               kernel (VAI_ATTN_TILE=0): the two outputs must agree within fp16 rounding,
               and without RoPE both against a float64 host reference.
               Linear: the ViT's GEMMs (5184 x 1024 -> 1024 / 3072 / 4736, 4736 ->
               1024), fp16.
               Times: the median of --repeats forwards (host, each waited), and the
               GFLOP/s that makes. --dump writes the inputs and outputs (raw fp32)
               for encoder-ops-check.py, which checks them against torch.
=============================================================================*/

#include "vai/engine/neural-net.h"
#include "vai/nodes/attention.h"
#include "vai/nodes/linear.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

struct AttnNet : public vai::NeuralNet
{
    vai::node::Attention attn;
    AttnNet(uint32_t Dh, uint32_t H, std::optional<vai::RopeConfig> rope, uint32_t gridW)
    : NeuralNet(vai::NeuralNetConfig{})
    , attn({ .headDim = Dh, .numQHeads = H, .ropeCfg = rope })
    {
        input("Q") - "Q"/attn;
        input("K") - "K"/attn;
        input("V") - "V"/attn;
        attn - output("out");
        if (rope)
            attn.setGridWidth(gridW);
    }
};

struct LinearNet : public vai::NeuralNet
{
    vai::node::Linear lin;
    LinearNet(uint32_t K, uint32_t N, vai::ActType act)
    : NeuralNet(vai::NeuralNetConfig{})
    , lin({ .inDim = K, .outDim = N, .actType = act })
    {
        input("x") - lin - output("y");
    }
};

std::vector<float> randn(size_t n, uint32_t seed, float scale)
{
    std::mt19937 rng(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v)
        x = d(rng);
    return v;
}

// fp16 rounding of the host values, as the GPU sees them
std::vector<float> roundF16(const std::vector<float>& v)
{
    vai::Tensor t({ uint32_t(v.size()) }, vai::Dtype::Fp16);
    t.setFloats(v);
    std::vector<float> out(v.size());
    const uint16_t* h = reinterpret_cast<const uint16_t*>(t.hostData());
    for (size_t i = 0; i < v.size(); ++i)
    {
        const uint32_t e = (h[i] >> 10) & 31, m = h[i] & 1023;
        float x = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), int(e) - 25);
        out[i] = (h[i] >> 15) ? -x : x;
    }
    return out;
}

std::vector<float> toFloats(vai::Tensor t)
{
    const size_t n = t.numElements();
    std::vector<float> out(n);
    if (t.dtype() == vai::Dtype::Fp32)
    {
        const float* p = t.getData<float>();
        std::copy(p, p + n, out.begin());
        return out;
    }
    const uint16_t* h = t.getData<uint16_t>();
    for (size_t i = 0; i < n; ++i)
    {
        const uint32_t e = (h[i] >> 10) & 31, m = h[i] & 1023;
        float x = e == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m + 1024), int(e) - 25);
        out[i] = (h[i] >> 15) ? -x : x;
    }
    return out;
}

void dump(const std::string& dir, const std::string& name, const std::vector<float>& v)
{
    if (dir.empty())
        return;
    std::ofstream f(dir + "/" + name + ".f32", std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
}

double median(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class Net>
double timeNet(Net& net, const vai::TensorDict& in, const std::string& outName, vai::Tensor& out, int repeats)
{
    std::vector<double> ms;
    for (int r = 0; r <= repeats; ++r)
    {
        const auto t0 = std::chrono::steady_clock::now();
        net(in, { { outName, &out } });
        net.sync();
        const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (r > 0)
            ms.push_back(t);
    }
    return median(ms);
}

struct AttnCase
{
    const char* name;
    uint32_t B, H, T, Dh;
    bool rope;
    uint32_t gridW, tile;   // Grid2D: tokens a grid row, RoPE tile
};

bool runAttention(const AttnCase& c, int repeats, const std::string& dumpDir)
{
    const uint32_t B = c.B, H = c.H, T = c.T, Dh = c.Dh;
    const size_t n = size_t(B) * H * T * Dh;
    const auto q = roundF16(randn(n, 1, 1.0f)), k = roundF16(randn(n, 2, 1.0f)), v = roundF16(randn(n, 3, 1.0f));
    std::optional<vai::RopeConfig> rope;
    if (c.rope)
        rope = vai::RopeConfig{ .posType = vai::RopePosType::Grid2D, .base = 10000.0f, .tileSize = c.tile };

    auto input = [&](const std::vector<float>& x) {
        return vai::Tensor({ B, H, T, Dh }, vai::Dtype::Fp16).setFloats(x);
    };
    std::vector<float> outs[2];
    double ms[2];
    bool tile[2];
    for (int pass = 0; pass < 2; ++pass)
    {
        // pass 0: the tiled kernel (the default); pass 1: the scalar FA kernel (VAI_ATTN_TILE=0)
        setenv("VAI_ATTN_TILE", pass == 0 ? "1" : "0", 1);
        AttnNet net(Dh, H, rope, c.gridW);
        vai::Tensor out;
        ms[pass] = timeNet(net, { { "Q", input(q) }, { "K", input(k) }, { "V", input(v) } }, "out", out, repeats);
        tile[pass] = net.attn.usingTileFa();
        outs[pass] = toFloats(out);
    }

    const double flop = 4.0 * B * H * double(T) * T * Dh;
    double maxDiff = 0, maxRef = 0;
    for (size_t i = 0; i < outs[0].size(); ++i)
    {
        maxDiff = std::max(maxDiff, double(std::fabs(outs[0][i] - outs[1][i])));
        maxRef = std::max(maxRef, double(std::fabs(outs[1][i])));
    }
    printf("attention %-28s %s %8.2f ms (%6.0f GFLOP/s) | scalar FA %8.2f ms (%6.0f GFLOP/s) | max |diff| %.2e (max |o| %.2f)\n",
           c.name, tile[0] ? "tile  " : "scalar", ms[0], flop / ms[0] / 1e6, ms[1], flop / ms[1] / 1e6, maxDiff, maxRef);
    bool ok = maxDiff <= 4e-3 * std::max(1.0, maxRef);

    // Without RoPE: both against float64 (O [B, T, H, Dh])
    if (!c.rope)
    {
        const double scale = 1.0 / std::sqrt(double(Dh));
        double err[2] = { 0, 0 };
        std::vector<double> s(T);
        for (uint32_t b = 0; b < B; ++b)
            for (uint32_t h = 0; h < H; h += std::max(1u, H / 2))   // two heads: the check stays quick
                for (uint32_t t = 0; t < T; t += 7)
                {
                    const float* qr = &q[((size_t(b) * H + h) * T + t) * Dh];
                    double mx = -1e300, sum = 0;
                    for (uint32_t j = 0; j < T; ++j)
                    {
                        const float* kr = &k[((size_t(b) * H + h) * T + j) * Dh];
                        double d = 0;
                        for (uint32_t e = 0; e < Dh; ++e)
                            d += double(qr[e]) * kr[e];
                        s[j] = d * scale;
                        mx = std::max(mx, s[j]);
                    }
                    for (uint32_t j = 0; j < T; ++j)
                        sum += (s[j] = std::exp(s[j] - mx));
                    for (uint32_t e = 0; e < Dh; ++e)
                    {
                        double o = 0;
                        for (uint32_t j = 0; j < T; ++j)
                            o += s[j] * v[((size_t(b) * H + h) * T + j) * Dh + e];
                        o /= sum;
                        const size_t at = ((size_t(b) * T + t) * H + h) * Dh + e;
                        for (int p = 0; p < 2; ++p)
                            err[p] = std::max(err[p], std::fabs(outs[p][at] - o));
                    }
                }
        printf("    vs float64: picked %.2e, scalar FA %.2e\n", err[0], err[1]);
        ok = ok && err[0] <= 2e-3 && err[0] <= 2.0 * err[1] + 5e-4;
    }

    if (!dumpDir.empty())
    {
        const std::string p = std::string(c.name);
        dump(dumpDir, p + ".q", q);
        dump(dumpDir, p + ".k", k);
        dump(dumpDir, p + ".v", v);
        dump(dumpDir, p + ".out", outs[0]);
        std::ofstream meta(dumpDir + "/" + p + ".json");
        meta << "{\"B\":" << B << ",\"H\":" << H << ",\"T\":" << T << ",\"Dh\":" << Dh << ",\"rope\":" << (c.rope ? 1 : 0)
             << ",\"gridW\":" << c.gridW << ",\"tile\":" << c.tile << "}\n";
    }
    if (!ok)
        printf("    FAIL\n");
    return ok;
}

void runLinear(const char* name, uint32_t M, uint32_t K, uint32_t N, vai::ActType act, int repeats)
{
    LinearNet net(K, N, act);
    const auto w = randn(size_t(N) * K, 4, 1.0f / std::sqrt(float(K)));
    net.lin["weight"] = vai::Tensor({ N, K }, vai::Dtype::Fp16).setFloats(w);
    net.lin["bias"] = vai::Tensor({ N }, vai::Dtype::Fp16).setFloats(randn(N, 5, 0.1f));
    vai::Tensor x = vai::Tensor({ M, K }, vai::Dtype::Fp16).setFloats(randn(size_t(M) * K, 6, 1.0f));
    vai::Tensor y;
    const double ms = timeNet(net, { { "x", x } }, "y", y, repeats);
    const double flop = 2.0 * M * double(K) * N;
    printf("linear    %-28s %8.2f ms (%6.0f GFLOP/s)\n", name, ms, flop / ms / 1e6);
}

}   // namespace


int main(int argc, char** argv)
{
    int repeats = 5;
    std::string dumpDir, only;
    for (int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if (a == "--repeats" && i + 1 < argc)
            repeats = std::atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc)
            dumpDir = argv[++i];
        else if (a == "--only" && i + 1 < argc)
            only = argv[++i];
    }
    bool ok = true;
    if (only.empty() || only == "attn")
    {
        const AttnCase cases[] = {
            { "window-9x16x576x64-rope", 9, 16, 576, 64, true, 24, 1 },
            { "global-1x16x5184x64-rope", 1, 16, 5184, 64, true, 72, 24 },
            { "plain-2x4x320x64", 2, 4, 320, 64, false, 0, 1 },
            { "plain-1x2x100x32", 1, 2, 100, 32, false, 0, 1 },   // a partial row and key tile
            { "detr-1x8x5184x32", 1, 8, 5184, 32, false, 0, 1 },
        };
        for (const auto& c : cases)
            ok = runAttention(c, repeats, dumpDir) && ok;
    }
    if (only.empty() || only == "linear")
    {
        const uint32_t M = 5184;
        runLinear("qkv 5184x1024->1024", M, 1024, 1024, vai::ActType::None, repeats);
        runLinear("qkv fused 5184x1024->3072", M, 1024, 3072, vai::ActType::None, repeats);
        runLinear("fc1 5184x1024->4736 gelu", M, 1024, 4736, vai::ActType::Gelu, repeats);
        runLinear("fc2 5184x4736->1024", M, 4736, 1024, vai::ActType::None, repeats);
    }
    printf("%s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
}
