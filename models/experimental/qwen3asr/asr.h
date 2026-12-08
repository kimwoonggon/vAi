/*=============================================================================
  Written by   (contributor)
  Brief        Qwen3-ASR for an app: one utterance (a VAD segment) in, its
               transcript out a token at a time through a callback, and the
               re-transcription of a buffer that keeps growing while the user
               talks (each pass replaces the previous partial text).

    qwen3asr::Transcriber asr(net, tokenizer);
    asr.transcribe(samples, count, {}, [](const qwen3asr::Token& t) {
        show(t.text);            // the transcript so far, whole UTF-8 characters
        return true;             // false stops the pass
    });

    qwen3asr::Utterance live(asr);   // a growing VAD segment
    live.append(chunk, n);           // as the microphone delivers
    live.update(onToken);            // every 0.5-1 s: a new partial pass
    live.finish(onToken);            // at the segment's end: the final pass

  The model answers "language <NAME><asr_text><transcript>"; a forced language
  goes into the prompt instead and the answer is the transcript alone. Every
  pass starts from an empty KV cache; nothing carries over between passes.
  One Transcriber per Net, one pass at a time (callbacks run on its thread).
=============================================================================*/

#ifndef EXPERIMENTAL_QWEN3ASR_ASR_H
#define EXPERIMENTAL_QWEN3ASR_ASR_H

#include "net.h"
#include "processing.h"
#include "vai/utils/tokenizer.h"
#include <atomic>
#include <chrono>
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


}   // namespace model::experimental::qwen3asr

#endif   // EXPERIMENTAL_QWEN3ASR_ASR_H
