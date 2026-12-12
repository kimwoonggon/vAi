/*=============================================================================
  Written by   (contributor)
  Task         Qwen3-ASR — transcribes a WAV file, printing the text as it is
               generated, and reports the timings; or compares itself with
               Hugging Face stage by stage; or measures the app's two uses.
                 demo-qwen3asr [--fp16] [--language NAME] [--max-new-tokens N]
                               [--verify DIR] [--perturb rope-base|no-positions|no-window|locked-final|trust-drafts]
                               [--bench] [--live STEP_MS] [--stream STEP_MS] [audio.wav]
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
                          place of 8 s windows (changes clips over 8 s only);
                          locked-final (with --stream) finish() keeping stable ids
                          unchecked, as the official streaming keeps its prefix;
                          trust-drafts (with --stream) draft ids kept unchecked
               --bench    the clip cut to 1, 5 and 12 s, each transcribed 5 times:
                          encoder ms, time to the first token, decode tokens/s, RTF
               --live     the clip fed as a microphone would, re-transcribed every
                          STEP_MS of audio as the app does with a growing VAD
                          segment, then once more as the final pass
               --stream   the clip arriving in real time (a simulated clock), both
                          ways: re-transcribed whole, and a StreamingSession updated
                          every STEP_MS; how stale the text on screen gets. With
                          --verify: the golden's clip streamed in STEP_MS pieces,
                          its final result compared with the reference and with
                          vAi's own offline pass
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
#include <chrono>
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
    bool profile = false;
    uint32_t liveStepMs = 0;
    uint32_t streamStepMs = 0;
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
        else if (arg == "--profile")
            options.profile = true;
        else if (arg == "--live")
            options.liveStepMs = uint32_t(std::stoul(value()));
        else if (arg == "--stream")
            options.streamStepMs = uint32_t(std::stoul(value()));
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


// GPU time per decoder node kind (summed over the blocks) for one prefill of the clip cut
// to 1, 5 and 12 s, then for the decode steps after it.
void profile(qwen3asr::Net& net, qwen3asr::Transcriber& asr, const std::vector<float>& audio,
             const qwen3asr::Options& options)
{
    for (auto& b : net.decoder.blocks)
    {
        b.norm1.setProfileTag("Dec.Norm");
        b.norm2.setProfileTag("Dec.Norm");
        auto& a = b.mhAttn;
        if constexpr (requires { a.projQ; })
        {
            a.projQ.setProfileTag("Dec.Attn.LinearQ");
            a.projK.setProfileTag("Dec.Attn.LinearK");
            a.projV.setProfileTag("Dec.Attn.LinearV");
            a.perQ.setProfileTag("Dec.Attn.Permute");
            a.perK.setProfileTag("Dec.Attn.Permute");
            a.perV.setProfileTag("Dec.Attn.Permute");
        }
        if (a.normQ)
            a.normQ->setProfileTag("Dec.Attn.QkNorm");
        if (a.normK)
            a.normK->setProfileTag("Dec.Attn.QkNorm");
        if (a.cacheMgr)
            a.cacheMgr->setProfileTag("Dec.Attn.CacheRope");
        a.attn.setProfileTag("Dec.Attn.Attention");
        a.projOut.setProfileTag("Dec.Attn.LinearO");
        if (b.lastRow)
            b.lastRow->setProfileTag("Dec.Slice");
        b.ffn.gateValue.setProfileTag("Dec.Ffn.LinearGateUp");
        b.ffn.gatedMul.setProfileTag("Dec.Ffn.GatedMul");
        b.ffn.out.setProfileTag("Dec.Ffn.LinearDown");
    }
    net.decoder.finalNorm.setProfileTag("Dec.Norm");
    net.catTokens.setProfileTag("Embed.Concat");
    net.embedding.setProfileTag("Embed.Tokens");
    net.embedPrefix.setProfileTag("Embed.Tokens");
    net.lmHead.setProfileTag("Head.Linear");
    net.argmax.setProfileTag("Head.Argmax");

    for (double seconds : { 1.0, 5.0, 12.0 })
    {
        const size_t n = std::min(audio.size(), size_t(seconds * qwen3asr::kSampleRate));
        qwen3asr::Options one = options;
        one.maxNewTokens = 1;
        asr.transcribe(audio.data(), n, one);   // records this shape
        net.resetProfileRecords();
        const qwen3asr::Timings t = asr.transcribe(audio.data(), n, one).timings;
        printf("\n=== Profile: prefill of %.2f s (%u rows), wall %.1f ms ===\n", double(n) / qwen3asr::kSampleRate,
               t.promptTokens, t.prefillMs);
        net.printProfile();
        if (n == audio.size())
            break;
    }
    // Decode steps after a prefill of 1 s and of the whole clip: 16 steps, each waited for
    // (the profile reads its timestamps at a sync), averaged per step.
    for (double seconds : { 1.0, 30.0 })
    {
        const size_t n = std::min(audio.size(), size_t(seconds * qwen3asr::kSampleRate));
        qwen3asr::Options one = options;
        one.maxNewTokens = 1;
        const qwen3asr::Result r = asr.transcribe(audio.data(), n, one);
        int id = r.ids.empty() ? 0 : r.ids.back();
        vai::Tensor token = vai::Tensor({ 1 }).setData(&id);
        net.decode(&token);   // records the decode shape
        net.sync();
        net.resetProfileRecords();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 16; ++i)
        {
            net.decode(&token);
            net.sync();
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("\n=== Profile: decode after %.2f s (%u cached), wall %.1f ms per step ===\n",
               double(n) / qwen3asr::kSampleRate, net.tokensSoFar(), ms / 16);
        net.printProfile();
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


// The clip arriving in real time on a simulated clock: the audio's own time, plus the
// compute, which runs one update at a time. An update starts once stepMs of new audio is in
// (or at once, if more came in while the last one ran); the last one when the audio ends.
// update(samples, final) returns the update's text and wall time.
struct SimRow
{
    double audioSec, startSec, costMs, staleMs;
    std::string shown;
};

template <typename Update>
std::vector<SimRow> simulate(size_t total, uint32_t stepMs, Update update)
{
    const size_t step = size_t(stepMs) * qwen3asr::kSampleRate / 1000;
    std::vector<SimRow> rows;
    size_t done = 0;
    double clock = 0.0;
    while (done < total)
    {
        const size_t ready = std::min(total, done + step);
        clock = std::max(clock, double(ready) / qwen3asr::kSampleRate);
        const size_t available = std::min(total, size_t(clock * qwen3asr::kSampleRate + 0.5));
        const bool final = available == total;
        auto [shown, costMs] = update(done, available, final);
        SimRow row{ double(available) / qwen3asr::kSampleRate, clock, costMs, 0.0, shown };
        clock += costMs / 1000.0;
        row.staleMs = (clock - row.audioSec) * 1000.0;   // the newest audio's age as its text shows
        rows.push_back(row);
        done = available;
    }
    return rows;
}

void summarize(const char* name, const std::vector<SimRow>& rows, uint32_t stepMs)
{
    double sumCost = 0, worstCost = 0, sumStale = 0, worstStale = 0, firstText = -1;
    for (const SimRow& r : rows)
    {
        sumCost += r.costMs;
        worstCost = std::max(worstCost, r.costMs);
        sumStale += r.staleMs;
        worstStale = std::max(worstStale, r.staleMs);
        if (firstText < 0 && !r.shown.empty())
            firstText = r.startSec * 1000.0 + r.costMs;
    }
    const SimRow& last = rows.back();
    printf("%-15s %4zu updates  cost mean %6.1f worst %6.1f ms  text age mean %6.1f worst %6.1f ms  "
           "first text at %6.1f ms  final %6.1f ms after the audio ends\n",
           name, rows.size(), sumCost / rows.size(), worstCost, sumStale / rows.size(), worstStale, firstText,
           last.staleMs);
    (void)stepMs;
}

void stream(qwen3asr::Transcriber& asr, const std::vector<float>& audio, const qwen3asr::Options& options,
            uint32_t stepMs)
{
    printf("\n=== Stream: the clip in real time, an update every %u ms of audio ===\n", stepMs);
    const qwen3asr::StreamingOptions so{ .asr = options, .stepSec = stepMs / 1000.0 };

    // Each way runs twice and the second run counts: the first compiles the pipelines and
    // records the shapes, as an app's first segment would.
    bool quiet = true;
    qwen3asr::StreamingSession session(asr, so);
    auto incrementalUpdate = [&](size_t from, size_t to, bool final) {
        session.pushAudio(audio.data() + from, to - from);
        std::string stable, tentative;
        double ms;
        uint32_t reused = 0, encoded = 0, kept = 0, checked = 0, added = 0;
        if (final)
        {
            const qwen3asr::Result r = session.finish();
            stable = r.text;
            ms = r.timings.totalMs;
            const auto& t = session.last().timings;
            kept = t.keptTokens, checked = t.checkedTokens, added = t.newTokens;
            if (!quiet)
                printf("[final] decode %.1f ms/+%u, %u drafts gave %u\n", t.decodeMs, t.newTokens, t.draftForwards,
                       t.draftAccepted);
        }
        else
        {
            const qwen3asr::Partial p = session.poll();
            stable = p.stableText;
            tentative = p.tentativeText;
            ms = p.timings.totalMs;
            reused = p.timings.windowsReused, encoded = p.timings.windowsEncoded;
            kept = p.timings.keptTokens, checked = p.timings.checkedTokens, added = p.timings.newTokens;
        }
        if (!quiet)
            printf("[%5.2f s] %-7s %6.1f ms  windows %u kept %u run  ids %3u/%-3u kept +%-2u  %s | %s\n",
                   double(to) / qwen3asr::kSampleRate, final ? "final" : "update", ms, reused, encoded, kept,
                   checked, added, stable.c_str(), tentative.c_str());
        return std::pair{ stable + tentative, ms };
    };
    qwen3asr::Utterance utterance(asr, options);
    auto wholeUpdate = [&](size_t from, size_t to, bool final) {
        utterance.append(audio.data() + from, to - from);
        const qwen3asr::Result r = final ? utterance.finish() : utterance.update();
        return std::pair{ r.text, r.timings.totalMs };
    };
    simulate(audio.size(), stepMs, incrementalUpdate);
    simulate(audio.size(), stepMs, wholeUpdate);
    quiet = false;
    const auto incremental = simulate(audio.size(), stepMs, incrementalUpdate);
    const auto whole = simulate(audio.size(), stepMs, wholeUpdate);

    printf("\n");
    summarize("re-transcribe", whole, stepMs);
    summarize("streaming", incremental, stepMs);

    // An update's cost by the segment's length so far
    printf("\nupdate cost by segment length (streaming | re-transcribe), ms:\n");
    for (double at : { 1.0, 5.0, 12.0 })
    {
        auto nearest = [&](const std::vector<SimRow>& rows) {
            const SimRow* best = &rows.front();
            for (const SimRow& r : rows)
                if (std::abs(r.audioSec - at) < std::abs(best->audioSec - at))
                    best = &r;
            return best;
        };
        const SimRow* a = nearest(incremental);
        const SimRow* b = nearest(whole);
        printf("  ~%4.1f s   %6.1f (at %5.2f s) | %6.1f (at %5.2f s)\n", at, a->costMs, a->audioSec, b->costMs,
               b->audioSec);
    }
}



// --verify with --stream: the golden's clip in stepMs pieces through a StreamingSession, an
// update after each. Its final result against the reference, as --verify checks an offline
// pass (the logits aside: the session only picks), and against vAi's own offline pass.
int verifyStream(qwen3asr::Transcriber& asr, const std::vector<float>& audio, const qwen3asr::Options& options,
                 uint32_t stepMs, qwen3asr::Verifier& verifier, const std::string& dir, bool recheckStable,
                 bool checkDrafts)
{
    printf("\n=== Streamed in %u ms pieces ===\n", stepMs);
    qwen3asr::Probe probe;
    qwen3asr::StreamingSession session(
        asr, { .asr = options, .stepSec = stepMs / 1000.0, .recheckStable = recheckStable, .checkDrafts = checkDrafts },
        &probe);
    const size_t step = size_t(stepMs) * qwen3asr::kSampleRate / 1000;
    uint32_t revisions = 0, updates = 0, reused = 0;
    for (size_t at = 0; at + step < audio.size(); at += step)
    {
        session.pushAudio(audio.data() + at, step);
        const qwen3asr::Partial p = session.poll();
        revisions = p.revisions, updates = p.updates;
        reused += p.timings.windowsReused;
        const auto& t = p.timings;
        printf("[%5.2f s] %6.1f ms (mel %4.1f enc %5.1f prefill %5.1f/%3u decode %5.1f/+%-2u)  %s | %s\n", t.audioSec,
               t.totalMs, t.melMs, t.encodeMs, t.prefillMs, t.prefillTokens, t.decodeMs, t.newTokens,
               p.stableText.c_str(), p.tentativeText.c_str());
    }
    const size_t fed = (updates ? size_t(updates) * step : 0);
    session.pushAudio(audio.data() + fed, audio.size() - fed);
    const qwen3asr::Result streamed = session.finish();
    {
        const auto& t = session.last().timings;
        printf("[%5.2f s] final %6.1f ms (mel %4.1f enc %5.1f prefill %5.1f/%3u decode %5.1f/+%-2u, %u of %u ids kept, "
               "%u drafts gave %u)\n",
               t.audioSec, t.totalMs, t.melMs, t.encodeMs, t.prefillMs, t.prefillTokens, t.decodeMs, t.newTokens,
               t.keptTokens, t.checkedTokens, t.draftForwards, t.draftAccepted);
    }
    revisions = session.last().revisions;
    printf("%u updates, %u windows reused, stable text revised %u times (%s)\n", updates + 1, reused, revisions,
           revisions ? "by the final, exact update" : "never");

    printf("\n=== Transcript (%zu tokens) ===\n%s%s\n", streamed.ids.size(),
           streamed.language.empty() ? "" : ("[" + streamed.language + "] ").c_str(), streamed.text.c_str());

    qwen3asr::Probe offlineProbe;
    const qwen3asr::Result offline = asr.transcribe(audio.data(), audio.size(), options, {}, &offlineProbe);

    printf("\n=== Comparison with %s ===\n", dir.c_str());
    verifier.checkMel(probe.mel.values);
    verifier.checkPrompt(probe.promptIds);
    verifier.checkEncoderStates(probe.encoderStates);
    verifier.checkAudioFeatures(probe.audioFeatures);
    verifier.checkSame("features = offline", probe.audioFeatures, offlineProbe.audioFeatures);
    verifier.checkSameIds("ids = offline", streamed.ids, offline.ids);
    return verifier.finishStreamed(streamed.ids) ? 0 : 1;
}

int run(Options options)
{
    const bool fp16 = options.dtype == Dtype::Fp16;

    qwen3asr::ModelConfig modelCfg;
    if (options.perturb == "rope-base")
        modelCfg.decoder.ropeCfg->base = 10000.0f;
    else if (options.perturb == "no-window")
        modelCfg.windowChunks = 1u << 16;   // one window over the whole clip
    else if (options.perturb != "" && options.perturb != "no-positions" && options.perturb != "no-window" &&
             options.perturb != "locked-final" && options.perturb != "trust-drafts")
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

    if (options.profile)
    {
        profile(net, asr, audio, asrOptions);
        return 0;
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
    if (options.streamStepMs && !verifier)
    {
        stream(asr, audio, asrOptions, options.streamStepMs);
        return 0;
    }
    if (options.streamStepMs)
        return verifyStream(asr, audio, asrOptions, options.streamStepMs, *verifier, options.verifyDir,
                            options.perturb != "locked-final", options.perturb != "trust-drafts");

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
