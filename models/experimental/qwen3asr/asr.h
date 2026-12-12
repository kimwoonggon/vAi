/*=============================================================================
  Written by   (contributor)
  Brief        Qwen3-ASR for an app: one utterance (a VAD segment) in, its
               transcript out a token at a time through a callback; and a
               segment that keeps growing while the user talks, transcribed
               incrementally (StreamingSession) or over again (Utterance).

    qwen3asr::Transcriber asr(net, tokenizer);
    asr.transcribe(samples, count, {}, [](const qwen3asr::Token& t) {
        show(t.text);            // the transcript so far, whole UTF-8 characters
        return true;             // false stops the pass
    });

    qwen3asr::StreamingSession live(asr);   // a growing VAD segment, incrementally
    live.pushAudio(chunk, n);               // as the microphone delivers
    live.poll(onToken);                     // an update per 0.5 s of new audio: stable
                                            // and tentative text
    live.finish(onToken);                   // at the segment's end: offline's result

    qwen3asr::Utterance whole(asr);  // the same, re-transcribed from the start each time
    whole.append(chunk, n);
    whole.update(onToken);
    whole.finish(onToken);

  The model answers "language <NAME><asr_text><transcript>"; a forced language
  goes into the prompt instead and the answer is the transcript alone. A
  transcribe() pass starts from an empty KV cache; a StreamingSession keeps what
  the new audio did not change (see it below).
  One Transcriber per Net, one pass at a time (callbacks run on its thread).
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN3ASR_ASR_H
#define EXPERIMENTAL_QWEN3ASR_ASR_H

#include "net.h"
#include "processing.h"
#include "vai/utils/tokenizer.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>


namespace model::experimental::qwen3asr {


struct Options
{
    std::string language;   // "English", "Korean", ...; empty: the model names it
    std::string context;    // the system turn: hot words or domain text; usually empty
    uint32_t maxNewTokens = 256;
};


// One generated token, as the callback sees it.
struct Token
{
    int id;
    uint32_t index;          // 0 for the first generated token
    bool inTranscript;       // past <asr_text> (always, with a forced language)
    bool rewritten;          // text is not the last text plus delta (rare): show text whole
    const std::string& language;   // as named so far ("English"), or the forced one
    const std::string& text;       // the transcript so far, ending on a whole character
    const std::string& delta;      // what this token added to text (may be empty)
    size_t stableBytes = 0;        // StreamingSession: text's first bytes that are stable
};

// Return false to stop the pass early (e.g. newer audio has arrived).
using TokenCallback = std::function<bool(const Token&)>;


struct Timings
{
    double audioSec = 0.0;
    double melMs = 0.0;
    double encodeMs = 0.0;    // every window, the GPU's work waited for
    double prefillMs = 0.0;   // the prompt, through the first generated token
    double firstTokenMs = 0.0;   // transcribe() called -> first token in hand
    double firstTextMs = 0.0;    // transcribe() called -> first transcript character
    double decodeMs = 0.0;       // the tokens after the first
    uint32_t windows = 0;
    uint32_t audioTokens = 0;
    uint32_t promptTokens = 0;
    uint32_t generated = 0;
    double totalMs = 0.0;

    double decodeTokPerSec() const { return generated > 1 ? (generated - 1) / (decodeMs / 1000.0) : 0.0; }
    double rtf() const { return audioSec > 0 ? totalMs / 1000.0 / audioSec : 0.0; }
};


struct Result
{
    std::string language;
    std::string text;
    std::vector<int> ids;   // every generated id, the end token included
    bool stopped = false;   // the callback (or cancel()) ended it early
    Timings timings;
};


// Optional per-stage outputs, for comparing with a reference.
struct Probe
{
    Mel mel;
    std::vector<int> promptIds;
    std::vector<float> encoderStates;   // [T, 896], every window's
    std::vector<float> audioFeatures;   // [T, 1024]
    std::vector<std::vector<float>> logits;   // per generated token
};


class Transcriber
{
public:
    Transcriber(Net& net, const vai::utils::Tokenizer& tokenizer)
    : net_(net)
    , tokenizer_(tokenizer)
    , asrTextId_(special("<asr_text>"))
    , eosIds_{ special("<|endoftext|>"), special("<|im_end|>") }
    {
    }

    // Stops the running pass after its current token; harmless when none runs.
    void cancel() { cancelled_ = true; }

    // The checkpoint's chat template with an empty system turn (or `context`), as the
    // official qwen-asr builds it; the audio placeholder is expanded to `audioTokens`.
    std::vector<int> promptIds(uint32_t audioTokens, const Options& options = {}) const
    {
        std::vector<int> ids = tokenizer_.encode(prefixText(options));
        ids.insert(ids.end(), audioTokens, int(net_.modelCfg.audioTokenId));
        const std::vector<int> tail = tokenizer_.encode(suffixText(options));
        ids.insert(ids.end(), tail.begin(), tail.end());
        return ids;
    }

    Result transcribe(const float* samples, size_t count, const Options& options = {},
                      const TokenCallback& onToken = {}, Probe* probe = nullptr)
    {
        using Clock = std::chrono::steady_clock;
        auto msSince = [](Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        };
        const auto t0 = Clock::now();
        cancelled_ = false;

        Result result;
        Timings& tm = result.timings;
        tm.audioSec = double(count) / kSampleRate;
        if (count == 0)
            return result;

        // Log-mel on the CPU
        auto t = Clock::now();
        Mel mel = logMel(samples, count);
        tm.melMs = msSince(t);

        const std::vector<Window> wins = windows(mel.frames, net_.modelCfg.windowChunks);
        tm.windows = uint32_t(wins.size());
        tm.audioTokens = audioTokens(mel.frames);

        const std::vector<int> prefix = tokenizer_.encode(prefixText(options));
        const std::vector<int> suffix = tokenizer_.encode(suffixText(options));
        tm.promptTokens = uint32_t(prefix.size() + tm.audioTokens + suffix.size());
        if (probe)
        {
            probe->promptIds = prefix;
            probe->promptIds.insert(probe->promptIds.end(), tm.audioTokens, int(net_.modelCfg.audioTokenId));
            probe->promptIds.insert(probe->promptIds.end(), suffix.begin(), suffix.end());
        }

        // The encoder runs per window. One window (up to 8 s) goes into the decoder as it is,
        // on the GPU; several are gathered first, through the host (a lossless copy), so the
        // prompt is still one prefill forward with the text around the audio.
        net_.resetCache();
        vai::Tensor nextTokenId, logits;
        vai::Tensor* wantedLogits = probe ? &logits : nullptr;
        vai::Tensor audio;
        std::vector<float> gathered;
        for (const Window& win : wins)
        {
            t = Clock::now();
            vai::Tensor chunks = vai::Tensor({ win.chunks, 1, kNumMels, kChunkFrames }).setFloats(windowChunks(mel, win));
            vai::Tensor features, states;
            net_.encode(chunks, win.tokens, &features, probe ? &states : nullptr);
            if (wins.size() == 1)
                audio = features;
            else
                append(gathered, toHost(features));   // waits for it
            net_.sync();
            tm.encodeMs += msSince(t);
            if (probe)
            {
                append(probe->encoderStates, toHost(states));
                append(probe->audioFeatures, toHost(features));
            }
        }
        if (wins.size() > 1)
            audio = vai::Tensor({ tm.audioTokens, net_.modelCfg.audioDim }, net_.config().oDefaultDtype).setFloats(gathered);

        t = Clock::now();
        net_.prefill(vai::Tensor({ uint32_t(prefix.size()) }).setData(prefix.data()),
                     audio,
                     vai::Tensor({ uint32_t(suffix.size()) }).setData(suffix.data()),
                     &nextTokenId,
                     wantedLogits);
        tm.prefillMs += msSince(t);
        if (probe)
            probe->mel = std::move(mel);

        // Generation, a token per step
        std::string delta;
        std::vector<int> textIds;
        bool inTranscript = !options.language.empty();
        if (inTranscript)
            result.language = options.language;
        std::vector<int> headIds;   // the ids ahead of <asr_text>: "language English"

        t = Clock::now();
        auto prefillEnd = Clock::now();
        for (uint32_t n = 0; n < options.maxNewTokens; ++n)
        {
            if (n > 0)
                net_.decode(&nextTokenId, wantedLogits);
            const int id = int(nextTokenId.getData<uint32_t>()[0]);
            if (n == 0)
            {
                prefillEnd = Clock::now();
                tm.prefillMs += std::chrono::duration<double, std::milli>(prefillEnd - t).count();
                tm.firstTokenMs = msSince(t0);
            }
            if (probe)
                probe->logits.push_back(toHost(logits));
            result.ids.push_back(id);
            ++tm.generated;

            const bool end = id == eosIds_[0] || id == eosIds_[1];
            delta.clear();
            bool rewritten = false;
            if (!end)
            {
                if (id == asrTextId_ && !inTranscript)
                {
                    inTranscript = true;
                    result.language = parseLanguage(tokenizer_.decode(headIds));
                }
                else if (inTranscript)
                {
                    textIds.push_back(id);
                    const std::string text = wholeCharacters(tokenizer_.decode(textIds));
                    if (text.compare(0, result.text.size(), result.text) == 0)
                        delta = text.substr(result.text.size());
                    else
                        rewritten = true;   // the tokenizer joined bytes differently; text is whole again
                    if (!delta.empty() && tm.firstTextMs == 0.0)
                        tm.firstTextMs = msSince(t0);
                    result.text = text;
                }
                else
                {
                    headIds.push_back(id);
                    result.language = parseLanguage(tokenizer_.decode(headIds));
                }
            }

            if (onToken)
            {
                const Token token{ id, n, inTranscript, rewritten, result.language, result.text, delta };
                if (!onToken(token))
                    result.stopped = true;
            }
            if (cancelled_)
                result.stopped = true;
            if (end || result.stopped)
                break;
        }
        if (!result.stopped && !textIds.empty())
            result.text = tokenizer_.decode(textIds);   // the tail, should a character be cut
        tm.decodeMs = std::chrono::duration<double, std::milli>(Clock::now() - prefillEnd).count();
        tm.totalMs = msSince(t0);
        return result;
    }

    // "language Korean" -> "Korean"; "language None" (no speech) -> ""
    static std::string parseLanguage(const std::string& head)
    {
        std::string s = head;
        const std::string tag = "language ";
        if (s.compare(0, tag.size(), tag) == 0)
            s = s.substr(tag.size());
        while (!s.empty() && (s.back() == ' ' || s.back() == '\n'))
            s.pop_back();
        return s == "None" ? std::string() : s;
    }

    // Drops a trailing U+FFFD or an unfinished UTF-8 sequence: what a token cut in
    // the middle of a character decodes to until the rest of it comes.
    static std::string wholeCharacters(std::string s)
    {
        static const std::string replacement = "\xEF\xBF\xBD";
        while (s.size() >= 3 && s.compare(s.size() - 3, 3, replacement) == 0)
            s.resize(s.size() - 3);
        size_t i = s.size(), continuation = 0;
        while (i > 0 && continuation < 3 && (uint8_t(s[i - 1]) & 0xC0) == 0x80)
            --i, ++continuation;
        if (i == 0)
            return s;
        const uint8_t lead = uint8_t(s[i - 1]);
        const size_t need = lead >= 0xF0 ? 3 : lead >= 0xE0 ? 2 : lead >= 0xC0 ? 1 : 0;
        if (lead >= 0xC0 && continuation < need)
            s.resize(i - 1);
        return s;
    }

private:
    friend class StreamingSession;

    Net& net_;
    const vai::utils::Tokenizer& tokenizer_;
    int asrTextId_;
    int eosIds_[2];
    std::atomic<bool> cancelled_ = false;

    int special(const char* piece) const
    {
        const int id = tokenizer_.pieceToId(piece);
        if (id < 0)
            throw std::runtime_error(std::string("the tokenizer has no ") + piece);
        return id;
    }

    static std::string prefixText(const Options& options)
    {
        return "<|im_start|>system\n" + options.context + "<|im_end|>\n<|im_start|>user\n<|audio_start|>";
    }

    static std::string suffixText(const Options& options)
    {
        std::string s = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
        if (!options.language.empty())
            s += "language " + options.language + "<asr_text>";
        return s;
    }

    static std::vector<float> toHost(const vai::Tensor& tensor) { return toFloats(tensor); }

    static void append(std::vector<float>& to, const std::vector<float>& from)
    {
        to.insert(to.end(), from.begin(), from.end());
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Utterance - a VAD segment that grows while the user talks
//
// update() re-transcribes everything so far and its text replaces the last partial;
// finish() is the same pass over the whole segment, marked final. Nothing is reused
// between passes: a later pass may rewrite the start of the text as well as add to it.
/////////////////////////////////////////////////////////////////////////////////////////
class Utterance
{
public:
    explicit Utterance(Transcriber& asr, Options options = {}) : asr_(asr), options_(std::move(options)) {}

    void append(const float* samples, size_t count) { samples_.insert(samples_.end(), samples, samples + count); }
    void reset() { samples_.clear(); passes_ = 0; }

    size_t samples() const { return samples_.size(); }
    double seconds() const { return double(samples_.size()) / kSampleRate; }
    uint32_t passes() const { return passes_; }

    // A partial pass over the samples so far.
    Result update(const TokenCallback& onToken = {})
    {
        ++passes_;
        return asr_.transcribe(samples_.data(), samples_.size(), options_, onToken);
    }

    // The final pass; the segment starts over empty afterwards.
    Result finish(const TokenCallback& onToken = {})
    {
        Result result = update(onToken);
        reset();
        return result;
    }

private:
    Transcriber& asr_;
    Options options_;
    std::vector<float> samples_;
    uint32_t passes_ = 0;
};


/////////////////////////////////////////////////////////////////////////////////////////
// StreamingSession - a VAD segment transcribed while it grows, without starting over
//
//   qwen3asr::StreamingSession session(asr, { .asr = { .language = "" }, .stepSec = 0.5 });
//   session.pushAudio(chunk, n);                 // as the microphone delivers
//   const auto p = session.poll(onToken);        // runs an update once stepSec of new audio is in
//   show(p.stableText, p.tentativeText);         // normal weight, lighter
//   const qwen3asr::Result r = session.finish(); // at the segment's end
//
// Each update does only what the new audio changed:
//   Log-mel   over the whole segment on the CPU (~2 ms per second of audio).
//   Encoder   its attention never crosses an 8 s window, so a window followed by another
//             is done for good: only windows whose input changed run again, normally the
//             last one. Input is compared exactly; a louder sound later lifts the mel's
//             floor (max - 8) and that window runs again.
//   Decoder   the KV cache keeps the prompt's head and the finished windows' audio
//             tokens. The last window's tokens, the prompt's tail and the text so far go
//             in as one prefill (the text attends to the new audio, so it goes in again)
//             that also picks the greedy token after each tentative token: the text is
//             kept up to the first one the model would no longer generate (as speculative
//             decoding checks a draft), and decoding goes on from there, at most
//             maxNewTokensPerUpdate tokens.
//
// Stable text, as the official streaming (qwen-asr's streaming_transcribe) fixes its
// prefix: from the unfixedUpdates-th update (its unfixed_chunk_num) on, the ids this
// update and the last agree on, less the last rollbackTokens (its unfixed_token_num),
// become stable. Partial updates take stable ids as they are, so stable text only grows;
// what follows it is the greedy continuation of it.
//
// finish() checks every id, stable ones too, against the whole segment, and decodes on
// from the first one the model would no longer generate: its result is transcribe()'s
// for the segment (up to the order GPU sums run in; equal ids on the conformance clips).
// Should that take stable text back (a near tie the end of the audio settles otherwise),
// Partial::revisions counts it. The official streaming keeps its prefix to the end
// instead, so its final text can differ from its offline one.
/////////////////////////////////////////////////////////////////////////////////////////
struct StreamingOptions
{
    Options asr;                          // language, context; maxNewTokens caps the transcript
    double stepSec = 0.5;                 // poll() updates once this much new audio is in
    uint32_t maxNewTokensPerUpdate = 32;  // a partial update's decoding (finish() decodes to the end)
    uint32_t rollbackTokens = 5;          // the official unfixed_token_num
    uint32_t unfixedUpdates = 2;          // the official unfixed_chunk_num
    bool recheckStable = true;            // false: finish() keeps stable ids as the official
                                          // streaming does: cheaper, not transcribe()'s result
    bool checkDrafts = true;              // false: draft ids kept unchecked (a must-fail test only)
};


struct UpdateTimings
{
    double audioSec = 0.0;      // the segment's length at the update
    double melMs = 0.0;
    double encodeMs = 0.0;
    double prefillMs = 0.0;     // the cut-off prompt and the text so far, checked
    double decodeMs = 0.0;      // the new tokens
    double firstTextMs = 0.0;   // update start -> its first new transcript character (0: none)
    double totalMs = 0.0;
    uint32_t windowsReused = 0;    // encoder windows and their KV kept from before
    uint32_t windowsEncoded = 0;
    uint32_t prefillTokens = 0;
    uint32_t checkedTokens = 0;    // text ids from the last update, checked again
    uint32_t keptTokens = 0;       // of those, the ones the model still generates
    uint32_t newTokens = 0;
    uint32_t draftForwards = 0;    // forwards that checked a draft of ids from the text so far
    uint32_t draftAccepted = 0;    // the draft ids they kept
};


struct Partial
{
    std::string language;
    std::string stableText;      // not expected to change again
    std::string tentativeText;   // follows stableText; may still change
    bool updated = false;        // poll() ran an update
    bool ended = false;          // the model ended the transcript (more audio may extend it)
    uint32_t updates = 0;
    uint32_t revisions = 0;      // stable text taken back, over the segment
    UpdateTimings timings;       // the last update's
    std::string text() const { return stableText + tentativeText; }
};


class StreamingSession
{
public:
    // A probe, when given, receives the final update's per-stage outputs (finish()).
    StreamingSession(Transcriber& asr, StreamingOptions options = {}, Probe* probe = nullptr)
    : asr_(asr)
    , net_(asr.net_)
    , options_(std::move(options))
    , probe_(probe)
    , prefix_(asr.tokenizer_.encode(Transcriber::prefixText(options_.asr)))
    , suffix_(asr.tokenizer_.encode(Transcriber::suffixText(options_.asr)))
    {
        if (options_.stepSec <= 0.0)
            throw std::invalid_argument("qwen3asr::StreamingSession: stepSec must be > 0");
    }

    void pushAudio(const float* samples, size_t count) { samples_.insert(samples_.end(), samples, samples + count); }

    double seconds() const { return double(samples_.size()) / kSampleRate; }
    const Partial& last() const { return partial_; }

    // Runs an update when stepSec of audio has come in since the last one; else returns
    // the last partial with updated false. onToken sees each new token as it is generated.
    Partial poll(const TokenCallback& onToken = {})
    {
        const size_t step = std::max<size_t>(1, size_t(options_.stepSec * kSampleRate));
        if (samples_.size() < updatedAt_ + step)
        {
            Partial p = partial_;
            p.updated = false;
            return p;
        }
        update(false, onToken);
        return partial_;
    }

    // The last update, over the whole segment and decoded to the end; then the session
    // starts over empty. Same result as transcribe() over the segment.
    Result finish(const TokenCallback& onToken = {})
    {
        Result result;
        if (!samples_.empty())
        {
            update(true, onToken);
            result.language = partial_.language;
            result.text = partial_.text();
            result.ids = hyp_;
            if (partial_.ended)
                result.ids.push_back(endId_);
            result.stopped = stopped_;
            result.timings.audioSec = partial_.timings.audioSec;
            result.timings.melMs = partial_.timings.melMs;
            result.timings.encodeMs = partial_.timings.encodeMs;
            result.timings.prefillMs = partial_.timings.prefillMs;
            result.timings.decodeMs = partial_.timings.decodeMs;
            result.timings.firstTextMs = partial_.timings.firstTextMs;
            result.timings.totalMs = partial_.timings.totalMs;
            result.timings.generated = uint32_t(result.ids.size());
        }
        const Partial final = partial_;
        reset();
        partial_ = final;   // last() still tells how the final update went
        return result;
    }

    void reset()
    {
        samples_.clear();
        growingMel_.reset();
        updatedAt_ = 0;
        windowInputs_.clear();
        windowFeatures_.clear();
        windowStates_.clear();
        prefixCached_ = false;
        hyp_.clear();
        lastHyp_.clear();
        stableIds_ = 0;
        stable_.clear();
        partial_ = {};
    }

private:
    Transcriber& asr_;
    Net& net_;
    StreamingOptions options_;
    Probe* probe_;
    std::vector<int> prefix_, suffix_;

    std::vector<float> samples_;
    GrowingMel growingMel_;   // samples_'s mel, its settled frames kept
    size_t updatedAt_ = 0;   // samples at the last update

    // Finished windows, whose audio tokens sit in the KV cache after the prompt's head
    std::vector<std::vector<float>> windowInputs_;   // each one's mel chunks, to tell a change
    std::vector<std::vector<float>> windowFeatures_, windowStates_;   // for the probe only
    bool prefixCached_ = false;

    std::vector<int> hyp_;       // the generated ids so far, without the end token
    std::vector<int> lastHyp_;   // the last update's
    size_t stableIds_ = 0;       // hyp_'s first ids, fixed for partial updates
    std::string stable_;         // the transcript's start shown as stable
    bool stopped_ = false;
    int endId_ = 0;
    Partial partial_;

    void update(bool final, const TokenCallback& onToken)
    {
        using Clock = std::chrono::steady_clock;
        auto msSince = [](Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        };
        const auto t0 = Clock::now();
        UpdateTimings tm;
        tm.audioSec = double(samples_.size()) / kSampleRate;
        updatedAt_ = samples_.size();
        stopped_ = false;

        auto t = Clock::now();
        Mel mel = growingMel_.compute(samples_.data(), samples_.size());   // the new frames only
        tm.melMs = msSince(t);
        const std::vector<Window> wins = windows(mel.frames, net_.modelCfg.windowChunks);

        // The finished windows whose input is as it was keep their audio tokens' KV.
        std::vector<std::vector<float>> inputs(wins.size());
        size_t reuse = 0;
        for (size_t w = 0; w < wins.size(); ++w)
        {
            inputs[w] = windowChunks(mel, wins[w]);
            if (reuse == w && w + 1 < wins.size() && w < windowInputs_.size() && inputs[w] == windowInputs_[w])
                ++reuse;
        }
        windowInputs_.resize(reuse);
        windowFeatures_.resize(probe_ ? wins.size() : 0);
        windowStates_.resize(probe_ ? wins.size() : 0);
        tm.windowsReused = uint32_t(reuse);
        tm.windowsEncoded = uint32_t(wins.size() - reuse);

        uint32_t keep = prefixCached_ ? uint32_t(prefix_.size()) : 0;
        for (size_t w = 0; w < reuse; ++w)
            keep += wins[w].tokens;
        if (prefixCached_)
            net_.truncateCache(keep);
        else
            net_.resetCache();

        // Encoder: the windows from the first changed one on
        vai::Tensor audio;
        std::vector<float> gathered;
        uint32_t newAudioTokens = 0;
        t = Clock::now();
        for (size_t w = reuse; w < wins.size(); ++w)
        {
            const Window& win = wins[w];
            vai::Tensor chunks = vai::Tensor({ win.chunks, 1, kNumMels, kChunkFrames }).setFloats(inputs[w]);
            vai::Tensor features, states;
            net_.encode(chunks, win.tokens, &features, probe_ ? &states : nullptr);
            newAudioTokens += win.tokens;
            if (wins.size() - reuse == 1)
                audio = features;
            else
                Transcriber::append(gathered, Transcriber::toHost(features));
            if (probe_)
            {
                windowFeatures_[w] = Transcriber::toHost(features);
                windowStates_[w] = Transcriber::toHost(states);
            }
            if (w + 1 < wins.size())
                windowInputs_.push_back(std::move(inputs[w]));
        }
        net_.sync();
        if (wins.size() - reuse > 1)
            audio = vai::Tensor({ newAudioTokens, net_.modelCfg.audioDim }, net_.config().oDefaultDtype).setFloats(gathered);
        tm.encodeMs = msSince(t);

        // Prefill: [the prompt's head] + changed audio + the prompt's tail + the text so far,
        // with a greedy pick after each text id past the stable ones (all of them, finally)
        // and after the tail.
        t = Clock::now();
        std::vector<int> ids = suffix_;
        ids.insert(ids.end(), hyp_.begin(), hyp_.end());
        const size_t from = final && options_.recheckStable ? 0 : std::min(stableIds_, hyp_.size());
        const uint32_t checked = uint32_t(hyp_.size() - from);
        vai::Tensor picksTensor;
        net_.prefillPicks(prefixCached_ ? vai::Tensor{} : vai::Tensor({ uint32_t(prefix_.size()) }).setData(prefix_.data()),
                          audio,
                          vai::Tensor({ uint32_t(ids.size()) }).setData(ids.data()),
                          checked + 1,
                          &picksTensor);
        tm.prefillTokens = (prefixCached_ ? 0 : uint32_t(prefix_.size())) + newAudioTokens + uint32_t(ids.size());
        const uint32_t* picks = picksTensor.getData<uint32_t>();   // waits for it; picks[i] follows hyp_[from + i - 1]
        prefixCached_ = true;

        size_t kept = from;
        while (kept < hyp_.size() && int(picks[kept - from]) == hyp_[kept])
            ++kept;
        int next = int(picks[kept - from]);
        if (kept < stableIds_)
            stableIds_ = kept;   // finish(): the offline transcript leaves the stable text here
        // The text so far, as it was: where the decoding below looks for drafts.
        const std::vector<int> oldHyp = hyp_;
        if (kept < hyp_.size())
        {
            net_.truncateCache(net_.tokensSoFar() - uint32_t(hyp_.size() - kept));
            hyp_.resize(kept);
        }
        tm.checkedTokens = checked;
        tm.keptTokens = uint32_t(kept - from);
        tm.prefillMs = msSince(t);

        // Decoding from the first token the text so far did not have
        t = Clock::now();
        const size_t maxTotal = options_.asr.maxNewTokens;   // as transcribe() counts: the end token too
        const size_t budget = final ? maxTotal : std::min<size_t>(maxTotal, hyp_.size() + options_.maxNewTokensPerUpdate);
        bool ended = false;
        std::string shown = partial_.text();
        vai::Tensor token;
        std::deque<int> known;   // greedy ids a checked draft gave, in the cache already but the last
        while (hyp_.size() < budget)
        {
            if (next == asr_.eosIds_[0] || next == asr_.eosIds_[1])
            {
                ended = true;
                endId_ = next;
                break;
            }
            hyp_.push_back(next);
            ++tm.newTokens;

            if (onToken)
            {
                const Split split = splitText(false);
                const std::string& text = split.text;
                const bool grew = text.compare(0, shown.size(), shown) == 0;
                const std::string delta = grew ? text.substr(shown.size()) : std::string();
                if (!delta.empty() && tm.firstTextMs == 0.0 && split.inTranscript)
                    tm.firstTextMs = msSince(t0);
                const Token tok{ next, uint32_t(hyp_.size() - 1), split.inTranscript, !grew, split.language,
                                 text, delta, commonPrefix(stable_, text).size() };
                shown = text;
                if (!onToken(tok))
                {
                    stopped_ = true;
                    break;
                }
            }
            if (hyp_.size() == budget)
                break;
            if (!known.empty())
            {
                next = known.front();
                known.pop_front();
                continue;
            }
            // A draft from the text so far: the ids that followed the same few ids there. One
            // forward checks them all (the last id and the draft in, a greedy pick after each);
            // the draft is kept up to its first miss, and the pick there is the next id, so the
            // ids are those token-by-token decoding gives, in a fraction of its forwards.
            if (const std::vector<int> draft = lookupDraft(oldHyp, hyp_, std::min(kMaxDraft, budget - hyp_.size()));
                !draft.empty())
            {
                // Always 1 + kMaxDraft rows, the draft padded with its last id: one shape, so
                // one recording and one tile pipeline (a few rows would each want a slab
                // pipeline of their own, compiled on first use). A padding row comes after
                // the draft and the cache forgets it, so it changes no pick that counts.
                std::vector<int> feed{ hyp_.back() };
                feed.insert(feed.end(), draft.begin(), draft.end());
                feed.resize(1 + kMaxDraft, feed.back());
                vai::Tensor draftPicks;
                net_.prefillPicks({}, {}, vai::Tensor({ uint32_t(feed.size()) }).setData(feed.data()),
                                  uint32_t(feed.size()), &draftPicks);
                const uint32_t* p = draftPicks.getData<uint32_t>();
                size_t accepted = 0;
                while (accepted < draft.size() && (int(p[accepted]) == draft[accepted] || !options_.checkDrafts))
                    ++accepted;
                net_.truncateCache(net_.tokensSoFar() - uint32_t(feed.size() - 1 - accepted));
                known.assign(draft.begin(), draft.begin() + accepted);
                known.push_back(int(p[accepted]));
                ++tm.draftForwards;
                tm.draftAccepted += uint32_t(accepted);
                token = vai::Tensor{};   // the next decode step uploads its id
                next = known.front();
                known.pop_front();
                continue;
            }
            // After the first step the token is the last step's output, already on the GPU:
            // no upload, and the recorded decode is reused as it is.
            if (!token.validShape())
                token = vai::Tensor({ 1 }).setData(&next);
            net_.decode(&token);
            next = int(token.getData<uint32_t>()[0]);
        }
        tm.decodeMs = msSince(t);

        // Stable: the ids this update and the last agree on, less the last rollbackTokens.
        // Partial updates keep them as they are; only finish() checks them again, and should
        // the offline transcript differ there, the final text takes stable text back.
        ++partial_.updates;
        if (final)
            stableIds_ = hyp_.size();
        else if (partial_.updates >= options_.unfixedUpdates)
        {
            size_t same = 0;
            while (same < hyp_.size() && same < lastHyp_.size() && hyp_[same] == lastHyp_[same])
                ++same;
            const size_t cut = hyp_.size() > options_.rollbackTokens ? hyp_.size() - options_.rollbackTokens : 0;
            stableIds_ = std::max(stableIds_, std::min(same, cut));
        }
        lastHyp_ = hyp_;

        const Split split = splitText(final);
        if (split.text.compare(0, stable_.size(), stable_) != 0)
            ++partial_.revisions;
        if (final)
            stable_ = split.text;
        else if (stableIds_ > split.textStart)
            stable_ = commonPrefix(Transcriber::wholeCharacters(asr_.tokenizer_.decode(
                                       std::vector<int>(hyp_.begin() + split.textStart, hyp_.begin() + stableIds_))),
                                   split.text);
        else
            stable_.clear();

        partial_.language = split.language;
        partial_.stableText = stable_;
        partial_.tentativeText = split.text.substr(stable_.size());
        partial_.ended = ended;
        partial_.updated = true;
        tm.totalMs = msSince(t0);
        partial_.timings = tm;

        if (final && probe_)
        {
            probe_->promptIds = prefix_;
            probe_->promptIds.insert(probe_->promptIds.end(), audioTokens(mel.frames), int(net_.modelCfg.audioTokenId));
            probe_->promptIds.insert(probe_->promptIds.end(), suffix_.begin(), suffix_.end());
            probe_->audioFeatures.clear();
            probe_->encoderStates.clear();
            for (size_t w = 0; w < wins.size(); ++w)
            {
                Transcriber::append(probe_->audioFeatures, windowFeatures_[w]);
                Transcriber::append(probe_->encoderStates, windowStates_[w]);
            }
            probe_->mel = std::move(mel);
        }
    }

    struct Split
    {
        std::string language, text;
        bool inTranscript = false;
        size_t textStart = 0;   // hyp_'s first transcript id
    };

    // The longest common start of a and b, ending on a whole character
    static std::string commonPrefix(const std::string& a, const std::string& b)
    {
        size_t n = 0;
        while (n < a.size() && n < b.size() && a[n] == b[n])
            ++n;
        return Transcriber::wholeCharacters(a.substr(0, n));
    }

    // hyp_ as the language and the transcript
    static constexpr size_t kMaxDraft = 16;

    // Up to maxLen ids from old: those after the latest place where old has cur's last 3 ids
    // (else 2, else 1), near where cur ends (old and cur differ by a few ids at most).
    static std::vector<int> lookupDraft(const std::vector<int>& old, const std::vector<int>& cur, size_t maxLen)
    {
        if (maxLen == 0 || cur.empty())
            return {};
        const ptrdiff_t at = ptrdiff_t(cur.size()) - 1;
        for (size_t n = std::min<size_t>(3, cur.size()); n >= 1; --n)
        {
            for (ptrdiff_t j = std::min<ptrdiff_t>(ptrdiff_t(old.size()) - 2, at + 8); j >= std::max<ptrdiff_t>(ptrdiff_t(n) - 1, at - 8); --j)
            {
                if (!std::equal(cur.end() - ptrdiff_t(n), cur.end(), old.begin() + (j - ptrdiff_t(n) + 1)))
                    continue;
                const size_t len = std::min(maxLen, old.size() - size_t(j) - 1);
                return std::vector<int>(old.begin() + j + 1, old.begin() + j + 1 + ptrdiff_t(len));
            }
        }
        return {};
    }

    Split splitText(bool final) const
    {
        Split s;
        const auto& tok = asr_.tokenizer_;
        size_t start = 0;
        if (!options_.asr.language.empty())
        {
            s.language = options_.asr.language;
            s.inTranscript = true;
        }
        else
        {
            const auto at = std::find(hyp_.begin(), hyp_.end(), asr_.asrTextId_);
            s.language = Transcriber::parseLanguage(tok.decode(std::vector<int>(hyp_.begin(), at)));
            if (at == hyp_.end())
                return s;
            s.inTranscript = true;
            start = size_t(at - hyp_.begin()) + 1;
        }
        s.textStart = start;
        const std::vector<int> text(hyp_.begin() + start, hyp_.end());
        s.text = final ? tok.decode(text) : Transcriber::wholeCharacters(tok.decode(text));
        return s;
    }
};


}   // namespace model::experimental::qwen3asr

#endif   // EXPERIMENTAL_QWEN3ASR_ASR_H
