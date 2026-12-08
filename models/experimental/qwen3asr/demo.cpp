/*=============================================================================
  Written by   (contributor)
  Task         Qwen3-ASR — transcribes a WAV file, printing the text as it is
               generated, and reports the timings; or compares itself with
               Hugging Face stage by stage; or measures the app's two uses.
                 demo-qwen3asr [--fp16] [--language NAME] [--max-new-tokens N]
                               [--verify DIR] [--perturb rope-base|no-positions|no-window]
                               [--bench] [--live STEP_MS] [audio.wav]
               --fp16     FP16 weights, activations and KV cache in place of FP32
               --language force it ("English", "Korean", ...); the model names it
                          when left out
               --verify   compare every stage with the reference outputs in DIR,
                          which huggingface-reference.py writes. The audio and the
                          language come from there. Exits with 1 on a mismatch.
               --perturb  a known fault on purpose, for conformance.py's must-fail
                          cases: rope-base the decoder's RoPE base 1e4 in place of
                          1e6; no-positions the encoder's per-chunk sinusoids left
                          out; no-window one attention span over the whole clip in
                          place of 8 s windows (changes clips over 8 s only)
               --bench    the clip cut to 1, 5 and 12 s, each transcribed 5 times:
                          encoder ms, time to the first token, decode tokens/s, RTF
               --live     the clip fed as a microphone would, re-transcribed every
                          STEP_MS of audio as the app does with a growing VAD
                          segment, then once more as the final pass
  Assets       data/ckpts/qwen3asr/qwen/0.6B/model.safetensors
               data/tokenizers/qwen3asr/tokenizer.json
                 from  huggingface.co/Qwen/Qwen3-ASR-0.6B (see qwen-weights.h)
               data/audio/jfk.wav (included)
=============================================================================*/

#include "asr.h"
#include "net.h"
#include "processing.h"
#include "qwen-weights.h"
#include "verify.h"
#include "vai/utils/time-checker.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace vai;
namespace qwen3asr = model::experimental::qwen3asr;


struct Options
{
    Dtype dtype = Dtype::Fp32;
    std::string language;
    uint32_t maxNewTokens = 256;
    std::string verifyDir;
    std::string perturb;
    bool bench = false;
    uint32_t liveStepMs = 0;
    std::string audioPath = VAI_DATA_DIR "/audio/jfk.wav";
};

Options parseOptions(int argc, char** argv)
{
    Options options;
    std::vector<std::string> positional;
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
        else if (arg == "--language")
            options.language = value();
        else if (arg == "--max-new-tokens")
            options.maxNewTokens = uint32_t(std::stoul(value()));
        else if (arg == "--verify")
            options.verifyDir = value();
        else if (arg == "--perturb")
            options.perturb = value();
        else if (arg == "--bench")
            options.bench = true;
        else if (arg == "--live")
            options.liveStepMs = uint32_t(std::stoul(value()));
        else if (arg.starts_with("--"))
            throw std::invalid_argument("unknown option " + arg);
        else
            positional.push_back(arg);
    }
    if (positional.size() > 1)
        throw std::invalid_argument("more than one audio file");
    if (!positional.empty())
        options.audioPath = positional[0];
    return options;
}

std::string readText(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open " + path);
    return { std::istreambuf_iterator<char>(file), {} };
}

void printTimings(const qwen3asr::Timings& t)
{
    printf(
        "\n"
        "────────────────────────────────────────\n"
        "▶ Audio        %8.2f s  (%u window%s, %u audio tokens, prompt %u)\n"
        "▶ Log-mel      %8.1f ms (CPU)\n"
        "▶ Encoder      %8.1f ms\n"
        "▶ Prefill      %8.1f ms (through the first token)\n"
        "▶ First token  %8.1f ms (first text %.1f ms)\n"
        "▶ Decode       %8.1f ms (%u tokens, %.1f tokens/s)\n"
        "▶ Total        %8.1f ms (RTF %.3f)\n"
        "────────────────────────────────────────\n",
        t.audioSec,
        t.windows,
        t.windows == 1 ? "" : "s",
        t.audioTokens,
        t.promptTokens,
        t.melMs,
        t.encodeMs,
        t.prefillMs,
        t.firstTokenMs,
        t.firstTextMs,
        t.decodeMs,
        t.generated,
        t.decodeTokPerSec(),
        t.totalMs,
        t.rtf());
}


// The clip cut to 1, 5 and 12 s (as far as it reaches), each transcribed 5 times after a warm-up.
void bench(qwen3asr::Transcriber& asr, const std::vector<float>& audio, const qwen3asr::Options& options)
{
    printf("\n=== Bench (median of 5) ===\n");
    printf("%7s %8s %9s %9s %9s %9s %10s %7s %6s\n", "audio", "mel ms", "enc ms", "prefill", "1st tok", "1st text",
           "decode t/s", "RTF", "tokens");
    for (double seconds : { 1.0, 5.0, 12.0 })
    {
        const size_t n = std::min(audio.size(), size_t(seconds * qwen3asr::kSampleRate));
        asr.transcribe(audio.data(), n, options);   // warm-up: records this shape's commands
        std::vector<qwen3asr::Timings> runs;
        for (int r = 0; r < 5; ++r)
            runs.push_back(asr.transcribe(audio.data(), n, options).timings);
        auto median = [&](auto field) {
            std::vector<double> v;
            for (const auto& t : runs)
                v.push_back(field(t));
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        printf("%6.2fs %8.1f %9.1f %9.1f %9.1f %9.1f %10.1f %7.3f %6u\n",
               double(n) / qwen3asr::kSampleRate,
               median([](const qwen3asr::Timings& t) { return t.melMs; }),
               median([](const qwen3asr::Timings& t) { return t.encodeMs; }),
               median([](const qwen3asr::Timings& t) { return t.prefillMs; }),
               median([](const qwen3asr::Timings& t) { return t.firstTokenMs; }),
               median([](const qwen3asr::Timings& t) { return t.firstTextMs; }),
               median([](const qwen3asr::Timings& t) { return t.decodeTokPerSec(); }),
               median([](const qwen3asr::Timings& t) { return t.rtf(); }),
               runs[0].generated);
        if (n == audio.size())
            break;
    }
}


// The clip arriving in real time, re-transcribed every stepMs of audio, then a final pass.
void live(qwen3asr::Transcriber& asr, const std::vector<float>& audio, const qwen3asr::Options& options,
          uint32_t stepMs)
{
    printf("\n=== Live: a growing segment re-transcribed every %u ms of audio ===\n", stepMs);
    qwen3asr::Utterance utterance(asr, options);
    const size_t step = size_t(stepMs) * qwen3asr::kSampleRate / 1000;
    double worstMs = 0.0, sumMs = 0.0;
    uint32_t passes = 0;
    for (size_t at = 0; at < audio.size();)
    {
        const size_t n = std::min(step, audio.size() - at);
        utterance.append(audio.data() + at, n);
        at += n;
        const bool last = at == audio.size();
        const qwen3asr::Result r = last ? utterance.finish() : utterance.update();
        worstMs = std::max(worstMs, r.timings.totalMs);
        sumMs += r.timings.totalMs;
        ++passes;
        printf("[%5.2f s] %-7s %6.1f ms  ttft %5.1f ms  %s%s\n",
               double(at) / qwen3asr::kSampleRate,
               last ? "final" : "partial",
               r.timings.totalMs,
               r.timings.firstTokenMs,
               r.language.empty() ? "" : ("(" + r.language + ") ").c_str(),
               r.text.c_str());
    }
    printf("%u passes, mean %.1f ms, worst %.1f ms per pass (each must stay under %u ms to keep up)\n",
           passes, sumMs / passes, worstMs, stepMs);
}


int run(Options options)
{
    const bool fp16 = options.dtype == Dtype::Fp16;

    qwen3asr::ModelConfig modelCfg;
    if (options.perturb == "rope-base")
        modelCfg.decoder.ropeCfg->base = 10000.0f;
    else if (options.perturb == "no-window")
        modelCfg.windowChunks = 1u << 16;   // one window over the whole clip
    else if (options.perturb != "" && options.perturb != "no-positions" && options.perturb != "no-window")
        throw std::invalid_argument("unknown --perturb " + options.perturb);
    if (!options.perturb.empty())
        printf("Perturbed on purpose: %s\n", options.perturb.c_str());

    printf("Loading Qwen3-ASR-%s model (%s)...\n", modelCfg.variant, fp16 ? "FP16" : "FP32");
    // clang-format off
    qwen3asr::Net net({
        .wDefaultDtype = options.dtype,
        .oDefaultDtype = options.dtype,
    }, modelCfg, {
        .kvCacheDtype = options.dtype,
    });
    // clang-format on
    {
        utils::TimeChecker loadTimer("Weights loaded successfully in {}ms");
        loadWeights<"qwen">(net);
    }
    if (options.perturb == "no-positions")
        std::fill(net.chunkPositions.begin(), net.chunkPositions.end(), 0.0f);
    utils::Tokenizer tokenizer(VAI_DATA_DIR "/tokenizers/qwen3asr/tokenizer.json");
    qwen3asr::Transcriber asr(net, tokenizer);

    std::optional<qwen3asr::Verifier> verifier;
    if (!options.verifyDir.empty())
    {
        verifier.emplace(options.verifyDir, fp16);
        options.audioPath = options.verifyDir + "/audio.wav";
        options.language = readText(options.verifyDir + "/language.txt");
        options.maxNewTokens = uint32_t(verifier->tokens.size());
    }

    uint32_t rate = 0;
    std::vector<float> audio = qwen3asr::readWav(options.audioPath, &rate);
    if (rate != qwen3asr::kSampleRate)
    {
        printf("Resampling %u Hz -> %u Hz (linearly)\n", rate, qwen3asr::kSampleRate);
        audio = qwen3asr::resampleTo16k(audio, rate);
    }
    printf("Audio: \"%s\" (%.2f s)\n", options.audioPath.c_str(), audio.size() / double(qwen3asr::kSampleRate));
    if (!options.language.empty())
        printf("Language: %s (forced)\n", options.language.c_str());

    const qwen3asr::Options asrOptions{ .language = options.language, .maxNewTokens = options.maxNewTokens };

    // Warm-up: compiles the pipelines and records both graphs for this clip's shapes
    {
        qwen3asr::Options warm = asrOptions;
        warm.maxNewTokens = 2;
        asr.transcribe(audio.data(), audio.size(), warm);
    }

    if (options.bench)
    {
        bench(asr, audio, asrOptions);
        return 0;
    }
    if (options.liveStepMs)
    {
        live(asr, audio, asrOptions, options.liveStepMs);
        return 0;
    }

    // The transcript is printed as it grows, a whole character at a time.
    qwen3asr::Probe probe;
    printf("\n=== Streaming ===\n");
    bool languageShown = false;
    const qwen3asr::Result result = asr.transcribe(
        audio.data(),
        audio.size(),
        asrOptions,
        [&](const qwen3asr::Token& token) {
            if (token.inTranscript && !languageShown)
            {
                printf("[%s] ", token.language.empty() ? "?" : token.language.c_str());
                languageShown = true;
            }
            printf("%s", token.rewritten ? ("\n" + token.text).c_str() : token.delta.c_str());
            fflush(stdout);
            return true;
        },
        verifier ? &probe : nullptr);
    printf("\n");

    printf("\n=== Transcript (%zu tokens) ===\n%s%s\n",
           result.ids.size(),
           result.language.empty() ? "" : ("[" + result.language + "] ").c_str(),
           result.text.c_str());
    printTimings(result.timings);
    if (!verifier)
        return 0;

    printf("\n=== Comparison with %s ===\n", options.verifyDir.c_str());
    verifier->checkMel(probe.mel.values);
    verifier->checkPrompt(probe.promptIds);
    verifier->checkEncoderStates(probe.encoderStates);
    verifier->checkAudioFeatures(probe.audioFeatures);
    std::vector<int> soFar;
    for (size_t i = 0; i < probe.logits.size(); ++i)
    {
        verifier->addLogits(probe.logits[i], soFar);
        soFar.push_back(result.ids[i]);
    }
    return verifier->finish(result.ids) ? 0 : 1;
}


int main(int argc, char** argv)
{
    try
    {
        return run(parseOptions(argc, argv));
    }
    catch (const std::exception& error)
    {
        fprintf(stderr, "demo-qwen3asr: %s\n", error.what());
        return 2;
    }
}
