/*=============================================================================
  Written by   (contributor)
  Task         Silero VAD - a 16 kHz WAV in, the speech probability of every
               32 ms frame, the speech segments and the time each frame took;
               or a comparison with onnxruntime.
                 demo-silerovad [--fp16] [--cpu] [--batch N] [--verify dir]
                                [--perturb no-reflect|gate-order|no-context|
                                           state-reset|no-preroll]
                                [--probs file] [wav]
               --fp16   FP16 weights and activations (the state stays FP32)
               --cpu    the CPU fallback (cpu-net.h) in place of vAi
               --batch  N frames per vAi submission (offline), in place of the
                        streaming API's one frame at a time
               --verify compare every frame's stages, probability and the
                        segments with the reference in dir, which
                        silero-reference.py writes; the clip comes from there.
                        Exits with 1 on a mismatch.
               --probs  also write every frame's probability to file, one per
                        line, all digits (%.9g), to compare runs bit for bit
               --perturb a known fault on purpose, for conformance.py's must-fail
                        cases: no-reflect the STFT's right pad as zeros, not a
                        reflection; gate-order the LSTM's gate rows in ONNX's
                        order; no-context each frame without the previous 64
                        samples; state-reset the LSTM state cleared every frame;
                        no-preroll a segment's start without the 224 ms before it
  Assets       data/ckpts/silerovad/silero/model.safetensors
                 from  silero-weights-convertor.py and the official silero_vad.onnx
               data/audio/jfk.wav
=============================================================================*/

#include "net.h"
#include "cpu-net.h"
#include "processing.h"
#include "silero-weights.h"
#include "streaming.h"
#include "verify.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vai;
namespace silerovad = model::experimental::silerovad;
using Cfg = silerovad::ModelConfig;


struct Options
{
    Dtype dtype = Dtype::Fp32;
    bool cpu = false;
    uint32_t batch = 0;
    std::string verifyDir;
    std::string wavPath = VAI_DATA_DIR "/audio/jfk.wav";
    std::string perturb;
    std::string probsPath;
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
        if (arg == "--fp16")
            options.dtype = Dtype::Fp16;
        else if (arg == "--cpu")
            options.cpu = true;
        else if (arg == "--batch")
            options.batch = uint32_t(std::stoul(value()));
        else if (arg == "--verify")
            options.verifyDir = value();
        else if (arg == "--perturb")
            options.perturb = value();
        else if (arg == "--probs")
            options.probsPath = value();
        else if (arg.starts_with("--"))
            throw std::invalid_argument("unknown option " + arg);
        else
            options.wavPath = arg;
    }
    if (options.cpu && (options.dtype == Dtype::Fp16 || options.batch))
        throw std::invalid_argument("--cpu runs FP32, one frame at a time");
    return options;
}


/////////////////////////////////////////////////////////////////////////////////////////
// A scorer around the real one: times each frame, keeps its probability, and for
// --verify reads the stages back. The perturbations that act on a frame live here.
/////////////////////////////////////////////////////////////////////////////////////////
struct Probe : silerovad::FrameScorer
{
    silerovad::Net* net = nullptr;      // vAi, or
    silerovad::CpuNet* cpu = nullptr;   // the CPU fallback
    silerovad::FrameScorer& inner;
    bool stages = false;
    bool noContext = false, stateReset = false, zeroPad = false;

    std::vector<float> probs, times, magnitude, encoder, state;

    Probe(silerovad::FrameScorer& inner)
    : inner(inner)
    {
    }

    float score(const float* window) override
    {
        std::array<float, Cfg::windowSamples> w;
        std::copy_n(window, Cfg::windowSamples, w.begin());
        if (noContext)
            std::fill_n(w.begin(), Cfg::contextSamples, 0.0f);
        if (stateReset)
            inner.reset();

        const auto t0 = std::chrono::steady_clock::now();
        float p;
        if (!stages)
            p = inner.score(w.data());
        else if (cpu)
            p = scoreCpuStages(w.data());
        else
            p = scoreVaiStages(w.data());
        times.push_back(std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count());
        probs.push_back(p);
        return p;
    }

    void reset() override { inner.reset(); }

private:
    float scoreCpuStages(const float* w)
    {
        auto& st = static_cast<silerovad::CpuScorer&>(inner).state();
        std::vector<float> mag(Cfg::bins * 4), enc(Cfg::hidden);
        const float p = cpu->step(w, st.data(), mag.data(), enc.data(), zeroPad);
        append(magnitude, mag), append(encoder, enc), append(state, { st.begin(), st.end() });
        return p;
    }

    float scoreVaiStages(const float* w)
    {
        auto& scorer = static_cast<silerovad::VaiScorer&>(inner);
        Tensor windows = Tensor({ 1, 1, Cfg::windowSamples }).setFloats(w);
        Tensor prob, mag, enc;
        net->forward(windows, scorer.state(), &prob, &scorer.state(), &mag, &enc);
        append(magnitude, silerovad::VaiScorer::readAll(mag));
        append(encoder, silerovad::VaiScorer::readAll(enc));
        append(state, silerovad::VaiScorer::readAll(scorer.state()));
        return silerovad::VaiScorer::readFirst(prob);
    }

    static void append(std::vector<float>& to, const std::vector<float>& from)
    {
        to.insert(to.end(), from.begin(), from.end());
    }
};


// The ONNX gate layout (i, o, f, c) read as PyTorch's (i, f, g, o): rows of each
// [4H, ...] tensor moved block by block, as CpuNet::misorderGates() does.
void misorderGates(silerovad::Net& net)
{
    const uint32_t from[4] = { 0, 3, 1, 2 };
    const vai::Checkpoint ckpt(silerovad::silero::kCheckpointDir);
    for (const char* name : { "weight_ih", "weight_hh", "bias_ih", "bias_hh" })
    {
        const Tensor t(ckpt[std::string("decoder.rnn.") + name], Dtype::Fp32);
        const float* v = static_cast<const float*>(t.hostData());
        const size_t block = t.numElements() / 4;
        std::vector<float> moved(t.numElements());
        for (uint32_t g = 0; g < 4; ++g)
            std::copy_n(v + from[g] * block, block, moved.begin() + g * block);
        net.lstm[name] = Tensor(t.shape(), net.config().wDefaultDtype).setFloats(moved);
    }
}


struct Stats
{
    double mean, p50, p95, max;
};

Stats stats(std::vector<float> ms)
{
    std::sort(ms.begin(), ms.end());
    auto at = [&](double q) { return double(ms[std::min(ms.size() - 1, size_t(q * (ms.size() - 1) + 0.5))]); };
    return { std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size(), at(0.5), at(0.95), ms.back() };
}


int run(Options options)
{
    const bool fp16 = options.dtype == Dtype::Fp16;
    std::optional<silerovad::Verifier> verifier;
    if (!options.verifyDir.empty())
    {
        verifier.emplace(options.verifyDir, fp16);
        options.wavPath = options.verifyDir + "/clip.wav";
    }

    silerovad::SegmenterConfig segCfg;
    const std::string& perturb = options.perturb;
    if (perturb == "no-preroll")
        segCfg.prerollFrames = 0;
    else if (!perturb.empty() && perturb != "no-reflect" && perturb != "gate-order" && perturb != "no-context" &&
             perturb != "state-reset")
        throw std::invalid_argument("unknown --perturb " + perturb);
    if (!perturb.empty())
        printf("Perturbed on purpose: %s\n", perturb.c_str());

    const std::vector<float> audio = silerovad::readWav(options.wavPath);
    const size_t frames = (audio.size() + Cfg::frameSamples - 1) / Cfg::frameSamples;
    printf("Audio: %s, %.2f s, %zu frames of 32 ms\n", options.wavPath.c_str(), audio.size() / 16000.0, frames);

    // The network, on vAi or on the CPU
    std::unique_ptr<silerovad::Net> net;
    std::unique_ptr<silerovad::CpuNet> cpu;
    std::unique_ptr<silerovad::FrameScorer> scorer;
    {
        const auto t0 = std::chrono::steady_clock::now();
        if (options.cpu)
        {
            printf("Loading Silero VAD on the CPU (FP32, no GPU)...\n");
            cpu = std::make_unique<silerovad::CpuNet>(vai::Checkpoint(silerovad::silero::kCheckpointDir));
            if (perturb == "gate-order")
                cpu->misorderGates();
            scorer = std::make_unique<silerovad::CpuScorer>(*cpu);
        }
        else
        {
            printf("Loading Silero VAD on vAi (%s)...\n", fp16 ? "FP16" : "FP32");
            net = std::make_unique<silerovad::Net>(
                NeuralNetConfig{ .wDefaultDtype = options.dtype, .oDefaultDtype = options.dtype });
            if (perturb == "no-reflect")
                net->stft.config_.padMode = vai::node::Conv1d::PadMode::Zeros;
            loadWeights<"silero">(*net);
            if (perturb == "gate-order")
                misorderGates(*net);
            scorer = std::make_unique<silerovad::VaiScorer>(*net);
        }
        printf("Weights loaded in %.1f ms\n",
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }

    Probe probe(*scorer);
    probe.net = net.get();
    probe.cpu = cpu.get();
    probe.noContext = perturb == "no-context";
    probe.stateReset = perturb == "state-reset";
    probe.zeroPad = perturb == "no-reflect";
    if (options.cpu && probe.zeroPad)
        probe.stages = true;   // the CPU's zero pad is a step() argument

    // Warm-up: pipelines, buffers, the command buffer's recording
    {
        std::array<float, Cfg::windowSamples> silence{};
        for (int i = 0; i < 3; ++i)
            scorer->score(silence.data());
        scorer->reset();
    }

    std::vector<std::array<double, 4>> segments;
    auto collect = [&](const std::vector<silerovad::VadEvent>& events) {
        for (const auto& e : events)
            if (e.type == silerovad::VadEvent::Start)
                segments.push_back({ double(e.sample), -1, -1, 0 });
            else
            {
                segments.back()[1] = double(e.sample);
                segments.back()[2] = double(int(e.reason) - 1);   // 0 silence, 1 max length, 2 end of input
                segments.back()[3] = double(e.voicedSamples);
            }
    };

    double wallMs = 0.0;
    if (options.batch)
    {
        // Offline: N frames per submission, then the segmenter over the probabilities
        if (verifier)
            throw std::invalid_argument("--batch is a timing mode; --verify runs the streaming path");
        auto& vaiScorer = static_cast<silerovad::VaiScorer&>(*scorer);
        const std::vector<float> windows = silerovad::frameWindows(audio);
        probe.probs.resize(frames);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t f = 0; f < frames; f += options.batch)
        {
            const uint32_t n = uint32_t(std::min<size_t>(options.batch, frames - f));
            const auto c0 = std::chrono::steady_clock::now();
            vaiScorer.scoreBatch(windows.data() + f * Cfg::windowSamples, n, probe.probs.data() + f);
            const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - c0).count();
            probe.times.insert(probe.times.end(), n, ms / n);
        }
        wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        silerovad::Segmenter seg(segCfg);
        std::vector<silerovad::VadEvent> events;
        for (size_t f = 0; f < frames; ++f)
            seg.push(
                probe.probs[f],
                uint32_t(std::min<size_t>(Cfg::frameSamples, audio.size() - f * Cfg::frameSamples)),
                events);
        seg.flush(events);
        collect(events);
    }
    else
    {
        // Streaming, as the app runs it: 10 ms microphone buffers
        probe.stages = probe.stages || bool(verifier);
        silerovad::StreamingVad vad(probe, segCfg);
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t at = 0; at < audio.size(); at += 160)
            collect(vad.push(audio.data() + at, std::min<size_t>(160, audio.size() - at)));
        collect(vad.flush());
        wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    printf("\n=== Probabilities (%zu frames, 32 ms each) ===\n", probe.probs.size());
    for (size_t f = 0; f < probe.probs.size(); f += 16)
    {
        printf("  %7.3f s ", f * 0.032);
        for (size_t j = f; j < std::min(f + 16, probe.probs.size()); ++j)
            printf(" %.3f", probe.probs[j]);
        printf("\n");
    }

    printf(
        "\n=== Segments (start %.2f, end %.2f, pre-roll 224 ms, end after 800 ms quiet, max 12 s) ===\n",
        segCfg.startThreshold,
        segCfg.endThreshold);
    const char* reasons[] = { "silence", "max length", "end of input" };
    for (size_t i = 0; i < segments.size(); ++i)
        printf(
            "  segment %zu  %8.3f - %8.3f s  (%s, voiced %.3f s)\n",
            i + 1,
            segments[i][0] / 16000,
            segments[i][1] / 16000,
            reasons[int(segments[i][2])],
            segments[i][3] / 16000);
    if (segments.empty())
        printf("  none\n");

    if (!options.probsPath.empty())
    {
        FILE* file = fopen(options.probsPath.c_str(), "w");
        if (!file)
            throw std::runtime_error("cannot write " + options.probsPath);
        for (float p : probe.probs)
            fprintf(file, "%.9g\n", p);
        fclose(file);
    }

    const Stats s = stats(probe.times);
    printf(
        "\n=== Timing (%s%s) ===\n",
        options.cpu ? "CPU FP32"
        : fp16      ? "vAi FP16"
                    : "vAi FP32",
        options.batch ? (", " + std::to_string(options.batch) + " frames per submission").c_str()
        : probe.stages
            ? ", with stage readback"
            : ", streaming");
    printf(
        "  per frame  mean %.3f ms  p50 %.3f  p95 %.3f  max %.3f  (%zu frames)\n",
        s.mean,
        s.p50,
        s.p95,
        s.max,
        probe.times.size());
    printf(
        "  whole clip %.1f ms for %.2f s of audio: %.1fx real time, %.2f%% of each 32 ms frame\n",
        wallMs,
        audio.size() / 16000.0,
        audio.size() / 16.0 / wallMs,
        100.0 * s.mean / 32.0);

    if (!verifier)
        return 0;
    printf(
        "\n=== Comparison with %s (%s) ===\n",
        options.verifyDir.c_str(),
        options.cpu ? "CPU fallback"
        : fp16      ? "vAi FP16"
                    : "vAi FP32");
    verifier->checkAudio(audio);
    verifier->checkStages(probe.magnitude, probe.encoder, probe.state);
    verifier->checkProbabilities(probe.probs);
    verifier->checkSegments(segments);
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
        fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
