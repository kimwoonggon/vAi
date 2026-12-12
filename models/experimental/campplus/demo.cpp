/*=============================================================================
  Written by   (contributor)
  Demo         CAM++ speaker embeddings on vAi.

               demo-campplus [--fp16 | --cpu] [--model zh_en-advanced|zh-cn] [--repeat N]
                             WAV [WAV ...]
               demo-campplus [--fp16 | --cpu] [--model ...] --verify DIR
                             [--perturb no-mean-norm|whole-context|no-tdnn-bn|no-mask]

               WAVs: 16 kHz mono PCM16. Each gets its embedding (192 values) and
               its time; with two or more, the cosine score of every pair.
               --fp16   FP16 weights and activations (the filterbank stays FP32)
               --cpu    the CPU fallback (cpu-net.h, FP32), not vAi
               --model  which official checkpoint (data/ckpts/campplus/<model>)
               --ckpt   the checkpoint folder itself (on a phone: no repo tree)
               --repeat time N forwards of each clip after the first
               --verify run DIR/audio.wav and compare every stage with the
                        reference (campplus-reference.py); exit 1 on a failure
               --perturb a known fault on purpose, for conformance.py's must-fail
                        cases: the filterbank's means left in, or the mask's
                        context taken over the whole clip (no 100-frame segments),
                        or the TDNN layer's BatchNorm left out, or the head's
                        padding past T not masked
=============================================================================*/

#include "campplus-weights.h"
#include "cpu-net.h"
#include "models/experimental/silerovad/processing.h"
#include "net.h"
#include "processing.h"
#include "verify.h"
#include <chrono>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>


namespace campplus = model::experimental::campplus;

namespace {

struct Options
{
    bool fp16 = false;
    bool cpu = false;
    std::string model = "zh_en-advanced";
    std::string ckpt;   // empty: VAI_DATA_DIR/ckpts/campplus/<model>
    std::string dir() const { return ckpt.empty() ? std::string(VAI_DATA_DIR "/ckpts/campplus/") + model : ckpt; }
    std::string verifyDir;
    std::string perturb;
    int repeat = 0;
    std::vector<std::string> wavs;
};

Options parseOptions(int argc, char** argv)
{
    Options o;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc)
                throw std::invalid_argument(arg + " needs a value");
            return argv[i];
        };
        if (arg == "--fp16")
            o.fp16 = true;
        else if (arg == "--cpu")
            o.cpu = true;
        else if (arg == "--model")
            o.model = value();
        else if (arg == "--ckpt")
            o.ckpt = value();
        else if (arg == "--verify")
            o.verifyDir = value();
        else if (arg == "--perturb")
            o.perturb = value();
        else if (arg == "--repeat")
            o.repeat = std::stoi(value());
        else if (!arg.empty() && arg[0] == '-')
            throw std::invalid_argument("unknown option " + arg);
        else
            o.wavs.push_back(arg);
    }
    if (o.verifyDir.empty() && o.wavs.empty())
        throw std::invalid_argument("usage: demo-campplus [--fp16] [--model M] WAV [WAV ...] | --verify DIR");
    if (!o.perturb.empty() && o.perturb != "no-mean-norm" && o.perturb != "whole-context" &&
        o.perturb != "no-tdnn-bn" && o.perturb != "no-mask")
        throw std::invalid_argument("unknown --perturb " + o.perturb);
    if (o.cpu && (o.fp16 || !o.perturb.empty()))
        throw std::invalid_argument("--cpu runs FP32 and takes no --perturb");
    return o;
}

double msSince(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

vai::Tensor fbankTensor(const std::vector<float>& audio, bool meanNorm, std::vector<float>* features = nullptr)
{
    std::vector<float> f = campplus::fbank(audio.data(), audio.size(), meanNorm);
    const uint32_t frames = campplus::fbankFrames(audio.size());
    if (frames < 3)
        throw std::runtime_error("clip too short: under 3 filterbank frames (40 ms)");
    vai::Tensor t = vai::Tensor({ 1, campplus::ModelConfig::bins, frames }, vai::Dtype::Fp32).setFloats(f);
    if (features)
        *features = std::move(f);
    return t;
}

// Every stage channel-major [C, T], as the reference saves them.
using Stages = campplus::CpuNet::Stages;

int verify(campplus::Net* net, const campplus::CpuNet* cpu, const Options& o)
{
    campplus::Verifier v(o.verifyDir, o.fp16);
    const std::vector<float> audio = model::experimental::silerovad::readWav(o.verifyDir + "/audio.wav");
    std::vector<float> features;
    const vai::Tensor in = fbankTensor(audio, o.perturb != "no-mean-norm", &features);
    const uint32_t frames = campplus::fbankFrames(audio.size());

    Stages st;
    std::vector<float> embedding;
    const auto t0 = std::chrono::steady_clock::now();
    if (cpu)
        embedding = cpu->forward(features, frames, &st);
    else
    {
        // the GPU keeps the x-vector part time-major, [T2, C]
        vai::Tensor emb, head, tdnn, b1, b2, b3, framesOut, stats;
        net->forward(in, &emb, { &head, &tdnn, &b1, &b2, &b3, &framesOut, &stats });
        embedding = campplus::toFloats(emb);
        auto ct = [](const vai::Tensor& t) {
            const auto& shape = t.shape();
            return campplus::Verifier::transpose(campplus::toFloats(t), shape[shape.size() - 2], shape.back());
        };
        st = { campplus::toFloats(head), ct(tdnn), ct(b1), ct(b2), ct(b3), ct(framesOut), campplus::toFloats(stats) };
    }
    const double ms = msSince(t0);

    std::printf("=== %s: %.2f s, %u frames, %s forward %.1f ms%s ===\n", o.verifyDir.c_str(), audio.size() / 16000.0,
                frames, cpu ? "CPU" : "vAi", ms, cpu ? "" : " (first, with pipeline setup)");
    // the reference's fbank is [T, 80]; ours is bin-major [80, T]
    v.checkRel("fbank", campplus::Verifier::transpose(features, campplus::ModelConfig::bins, frames), v.load("fbank"),
               v.limit("fbank"));
    v.checkRel("FCM output", st.head, v.load("head"), v.limit("head"));
    v.checkRel("TDNN output", st.tdnn, v.load("tdnn"), v.limit("tdnn"));
    v.checkRel("block 1 (transit)", st.block1, v.load("block1"), v.limit("block1"));
    v.checkRel("block 2 (transit)", st.block2, v.load("block2"), v.limit("block2"));
    v.checkRel("block 3 (transit)", st.block3, v.load("block3"), v.limit("block3"));
    v.checkRel("frames", st.frames, v.load("frames"), v.limit("frames"));
    v.checkRel("statistics", st.stats, v.load("stats"), v.limit("stats"));
    const std::vector<float> ref = v.load("embedding");
    v.checkRel("embedding", embedding, ref, v.limit("embedding"));
    v.reportCosine(embedding, ref);
    std::printf("Verification %s\n", v.passed() ? "PASSED" : "FAILED");
    return v.passed() ? 0 : 1;
}

int runCpu(const Options& o)
{
    const auto tl = std::chrono::steady_clock::now();
    const campplus::CpuNet cpu(vai::Checkpoint(o.dir()));
    std::printf("CAM++ %s (CPU fallback, FP32) loaded in %.0f ms\n", o.model.c_str(), msSince(tl));
    if (!o.verifyDir.empty())
        return verify(nullptr, &cpu, o);
    for (const std::string& path : o.wavs)
    {
        const std::vector<float> audio = model::experimental::silerovad::readWav(path);
        const uint32_t frames = campplus::fbankFrames(audio.size());
        const std::vector<float> f = campplus::fbank(audio.data(), audio.size());
        double best = 1e30;
        for (int r = 0; r <= o.repeat; ++r)
        {
            const auto t0 = std::chrono::steady_clock::now();
            cpu.forward(f, frames);
            best = std::min(best, msSince(t0));
        }
        std::printf("%-40s %6.2f s  CPU forward %7.1f ms (best of %d)\n", path.c_str(), audio.size() / 16000.0, best,
                    o.repeat + 1);
    }
    return 0;
}

int run(const Options& o)
{
    if (o.cpu)
        return runCpu(o);
    const vai::Dtype dt = o.fp16 ? vai::Dtype::Fp16 : vai::Dtype::Fp32;
    campplus::Net net({ .wDefaultDtype = dt, .oDefaultDtype = dt });
    const auto tl = std::chrono::steady_clock::now();
    campplus::loadWeights(net, vai::Checkpoint(o.dir()));
    std::printf("CAM++ %s (%s) loaded in %.0f ms\n", o.model.c_str(), o.fp16 ? "FP16" : "FP32", msSince(tl));
    if (o.perturb == "whole-context")
        for (auto& block : net.xvec.blocks)
            for (auto& layer : block)
                layer.context.config_.segment = 0;   // one segment: the whole clip
    net.maskPadding = o.perturb != "no-mask";
    if (o.perturb == "no-tdnn-bn")
    {
        const uint32_t c = campplus::ModelConfig::tdnnChannels;
        net.xvec.tdnnBn["scale"] = vai::Tensor({ c }, dt).setFloats(std::vector<float>(c, 1.0f));
        net.xvec.tdnnBn["shift"] = vai::Tensor({ c }, dt).setFloats(std::vector<float>(c, 0.0f));
    }

    if (!o.verifyDir.empty())
        return verify(&net, nullptr, o);

    std::vector<std::vector<float>> embeddings;
    for (const std::string& path : o.wavs)
    {
        const std::vector<float> audio = model::experimental::silerovad::readWav(path);
        const auto tf = std::chrono::steady_clock::now();
        const vai::Tensor in = fbankTensor(audio, o.perturb != "no-mean-norm");
        const double fbankMs = msSince(tf);
        vai::Tensor emb;
        auto t0 = std::chrono::steady_clock::now();
        net.forward(in, &emb);
        embeddings.push_back(campplus::toFloats(emb));
        const double first = msSince(t0);
        double best = first;
        for (int r = 0; r < o.repeat; ++r)
        {
            t0 = std::chrono::steady_clock::now();
            net.forward(in, &emb);
            campplus::toFloats(emb);
            best = std::min(best, msSince(t0));
        }
        std::printf("%-40s %6.2f s  fbank %6.1f ms  forward %7.1f ms (first)", path.c_str(), audio.size() / 16000.0,
                    fbankMs, first);
        if (o.repeat > 0)
            std::printf("  %7.1f ms (best of %d)", best, o.repeat);
        std::printf("\n");
        std::fflush(stdout);
    }
    // The first values of each embedding and its sums, for conformance.py's determinism check.
    std::printf("\n=== Embeddings (%zu) ===\n", embeddings.size());
    for (size_t i = 0; i < embeddings.size(); ++i)
    {
        double sum = 0.0, sumSq = 0.0;
        for (float x : embeddings[i])
        {
            sum += x;
            sumSq += double(x) * x;
        }
        std::printf("  e%zu", i);
        for (size_t k = 0; k < 6; ++k)
            std::printf(" %.9g", embeddings[i][k]);
        std::printf("  sum %.9g  sumsq %.9g\n", sum, sumSq);
    }
    if (embeddings.size() > 1)
    {
        std::printf("\ncosine scores\n");
        for (size_t i = 0; i < embeddings.size(); ++i)
        {
            std::printf("%3zu", i);
            for (size_t j = 0; j < embeddings.size(); ++j)
                std::printf(" %6.3f", campplus::Verifier::cosine(embeddings[i], embeddings[j]));
            std::printf("\n");
        }
    }
    return 0;
}

}   // namespace

int main(int argc, char** argv)
{
    try
    {
        return run(parseOptions(argc, argv));
    }
    catch (const std::exception& e)
    {
        std::fprintf(stderr, "demo-campplus: %s\n", e.what());
        return 2;
    }
}
