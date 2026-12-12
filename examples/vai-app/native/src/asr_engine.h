/*=============================================================================
  Written by   (contributor)
  Header       The voice tab's speech to text: Qwen3-ASR 0.6B
               (models/experimental/qwen3asr, qwen3asr::Transcriber). One
               pass over a segment's 16 kHz samples, the transcript so far
               handed to a callback after every token (whole characters; the
               "language X<asr_text>" head is not part of it), the timings and
               the detected language back. cancel() from another thread ends
               the running pass after its current token.
=============================================================================*/

#ifndef VAI_APP_ASR_ENGINE_H
#define VAI_APP_ASR_ENGINE_H

#include <cstddef>
#include <functional>
#include <memory>
#include <string>

namespace vai_app {

struct AsrPass
{
    std::string language;   // "Korean", "English", ... ("" when the model found no speech)
    std::string text;
    bool stopped = false;
    double audioMs = 0, encoderMs = 0, firstTokenMs = 0, firstTextMs = 0, decodeMs = 0, totalMs = 0;
    unsigned generated = 0;
};

// Incremental streaming (qwen3asr::StreamingSession): the segment's audio comes in as it is
// heard; each update redoes only what the new audio changed and splits the text in a stable
// part (will not change again during the segment) and a tentative rest.
struct AsrStreamUpdate
{
    bool updated = false;     // poll(): an update ran (else the last one is returned)
    std::string language;
    std::string stableText;
    std::string tentativeText;
    unsigned revisions = 0;   // stable text taken back over the segment (finish()'s re-check)
    double segmentSec = 0;    // the audio the update covered
    // The update's work (qwen3asr::UpdateTimings): text ids checked again and kept (the first
    // changed one is at kept), ids decoded, encoder windows run / reused, stage times.
    unsigned checked = 0, kept = 0, decoded = 0, windowsEncoded = 0, windowsReused = 0;
    double melMs = 0, encodeMs = 0, prefillMs = 0, decodeMs = 0;
    unsigned draftForwards = 0, draftAccepted = 0;   // drafts from the text so far checked, their ids kept
    AsrPass pass;             // the update's timings (finish(): the final pass)
};

class AsrEngine
{
public:
    virtual ~AsrEngine() = default;
    // language: "Korean", "English", ... or "" to let the model name it.
    virtual AsrPass transcribe(const float* samples, size_t count, const std::string& language,
                               const std::function<void(const std::string& textSoFar)>& onText) = 0;
    virtual void cancel() = 0;

    // One streaming segment at a time. onText: the transcript so far and how many of its first
    // bytes are stable, after each new token.
    using StreamText = std::function<void(const std::string& textSoFar, size_t stableBytes)>;
    virtual void streamBegin(const std::string& language) = 0;
    virtual void streamPush(const float* samples, size_t count) = 0;
    // An update once stepSec (0.5 s) of new audio is in; else updated = false.
    virtual AsrStreamUpdate streamPoll(const StreamText& onText) = 0;
    // The last update over the whole segment, every id checked again (= transcribe()'s text);
    // the session then starts over empty.
    virtual AsrStreamUpdate streamFinish(const StreamText& onText) = 0;
    double loadMs = 0;
};

// modelDir: the repo's model.safetensors and tokenizer.json (made from its vocab.json,
// merges.txt and tokenizer_config.json). fp16: a load-time cast (the default); false: FP32.
std::unique_ptr<AsrEngine> createAsrEngine(const std::string& modelDir, bool fp16);

}   // namespace vai_app

#endif   // VAI_APP_ASR_ENGINE_H
