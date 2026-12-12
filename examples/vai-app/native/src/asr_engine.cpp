/*=============================================================================
  Written by   (contributor)
  Source       asr_engine.h on qwen3asr::Transcriber, loaded the way the
               port's demo.cpp loads it.
=============================================================================*/

#include "asr_engine.h"
#include "vkinfo.h"

#include "models/experimental/qwen3asr/asr.h"
#include "models/experimental/qwen3asr/net.h"
#include "models/experimental/qwen3asr/qwen-weights.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>

namespace vai_app {

namespace {

namespace qwen3asr = model::experimental::qwen3asr;

class AsrEngineImpl final : public AsrEngine
{
    vai::utils::Tokenizer tokenizer_;
    qwen3asr::Net net_;
    qwen3asr::Transcriber asr_;

    static vai::Dtype dtype(bool fp16) { return fp16 ? vai::Dtype::Fp16 : vai::Dtype::Fp32; }

public:
    AsrEngineImpl(const std::string& dir, bool fp16)
    : tokenizer_((std::filesystem::path(dir) / "tokenizer.json").string())
    , net_({ .wDefaultDtype = dtype(fp16), .oDefaultDtype = dtype(fp16) }, qwen3asr::ModelConfig{},
           { .kvCacheDtype = dtype(fp16) })
    , asr_(net_, tokenizer_)
    {
        const auto t0 = std::chrono::steady_clock::now();
        qwen3asr::qwen::loadWeights(net_, vai::Checkpoint(dir));
        loadMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        // The app cuts every net's forward into 16-node submissions, one in flight
        // (VAI_SUBMIT_SLICING, for SAM's seconds-long forwards). Qwen3-ASR's forwards are
        // 20-400 ms and come one after another; one piece in flight makes the CPU wait on
        // each. 64 nodes with 2 in flight keep each submission short for the compositor and
        // the GPU fed: on the test phone (21 s clip through the voice tab) updates 340 -> 297 ms,
        // a final's 77 ids 0.87-0.91 -> 0.64-0.76 s (whole forwards, 0,0: 295 ms, 0.62 s).
        // `adb shell setprop debug.vai.asr.slice N,M` overrides it at the next load.
        unsigned nodes = 64, inFlight = 2;
        if (const std::string prop = systemProperty("debug.vai.asr.slice"); !prop.empty())
            std::sscanf(prop.c_str(), "%u,%u", &nodes, &inFlight);
#if defined(__ANDROID__)
        net_.setSubmitSlicing(nodes, inFlight);
#endif
    }

    // The port's net keeps its two attention masks as plain eva::Buffers (it is shared
    // byte-identical with the port): freed here, or each load would leave them behind.
    ~AsrEngineImpl() override
    {
        session_.reset();
        net_.sync();
        net_.bidirectionalMask.destroy();
        net_.causalMask.destroy();
    }

    AsrPass transcribe(const float* samples, size_t count, const std::string& language,
                       const std::function<void(const std::string&)>& onText) override
    {
        qwen3asr::Options options;
        options.language = language;
        std::string last;
        const qwen3asr::Result r = asr_.transcribe(samples, count, options, [&](const qwen3asr::Token& t) {
            if (t.inTranscript && t.text != last)
            {
                last = t.text;
                if (onText)
                    onText(t.text);
            }
            return true;
        });
        const qwen3asr::Timings& tm = r.timings;
        AsrPass p;
        p.language = r.language;
        p.text = r.text;
        p.stopped = r.stopped;
        p.audioMs = tm.audioSec * 1000.0;
        p.encoderMs = tm.melMs + tm.encodeMs;
        p.firstTokenMs = tm.firstTokenMs;
        p.firstTextMs = tm.firstTextMs;
        p.decodeMs = tm.decodeMs;
        p.totalMs = tm.totalMs;
        p.generated = tm.generated;
        return p;
    }

    void cancel() override
    {
        asr_.cancel();
        streamCancelled_ = true;
    }

    void streamBegin(const std::string& language) override
    {
        qwen3asr::StreamingOptions options;
        options.asr.language = language;
        session_ = std::make_unique<qwen3asr::StreamingSession>(asr_, options);
        streamCancelled_ = false;
    }

    void streamPush(const float* samples, size_t count) override
    {
        if (!session_)
            streamBegin("");
        session_->pushAudio(samples, count);
    }

    AsrStreamUpdate streamPoll(const StreamText& onText) override
    {
        if (!session_)
            return {};
        const qwen3asr::Partial p = session_->poll(tokenCallback(onText));
        return fromPartial(p, p.updated);
    }

    AsrStreamUpdate streamFinish(const StreamText& onText) override
    {
        if (!session_)
            return {};
        const double sec = session_->seconds();
        const qwen3asr::Result r = session_->finish(tokenCallback(onText));
        AsrStreamUpdate u = fromPartial(session_->last(), true);
        u.segmentSec = sec;
        u.language = r.language;
        u.stableText = r.text;   // the final text, whole
        u.tentativeText.clear();
        u.pass = toPass(r);
        // Its tokens decoded in this update (r's ids are the whole segment's): tok/s stays per update.
        u.pass.generated = session_->last().timings.newTokens;
        session_.reset();
        return u;
    }

private:
    std::unique_ptr<qwen3asr::StreamingSession> session_;
    std::atomic<bool> streamCancelled_ = false;

    qwen3asr::TokenCallback tokenCallback(const StreamText& onText)
    {
        return [this, onText, last = std::string()](const qwen3asr::Token& t) mutable {
            if (streamCancelled_)
                return false;
            if (t.inTranscript && onText && t.text != last)
            {
                last = t.text;
                onText(t.text, std::min(t.stableBytes, t.text.size()));
            }
            return !streamCancelled_.load();
        };
    }

    AsrStreamUpdate fromPartial(const qwen3asr::Partial& p, bool updated) const
    {
        AsrStreamUpdate u;
        u.updated = updated;
        u.language = p.language;
        u.stableText = p.stableText;
        u.tentativeText = p.tentativeText;
        u.revisions = p.revisions;
        const qwen3asr::UpdateTimings& tm = p.timings;
        u.segmentSec = tm.audioSec;
        u.checked = tm.checkedTokens;
        u.kept = tm.keptTokens;
        u.decoded = tm.newTokens;
        u.windowsEncoded = tm.windowsEncoded;
        u.windowsReused = tm.windowsReused;
        u.melMs = tm.melMs;
        u.encodeMs = tm.encodeMs;
        u.prefillMs = tm.prefillMs;
        u.decodeMs = tm.decodeMs;
        u.draftForwards = tm.draftForwards;
        u.draftAccepted = tm.draftAccepted;
        u.pass.language = p.language;
        u.pass.text = p.text();
        u.pass.audioMs = tm.audioSec * 1000.0;
        u.pass.encoderMs = tm.melMs + tm.encodeMs;
        u.pass.firstTokenMs = tm.prefillMs;
        u.pass.firstTextMs = tm.firstTextMs;
        u.pass.decodeMs = tm.decodeMs;
        u.pass.totalMs = tm.totalMs;
        u.pass.generated = tm.newTokens;
        return u;
    }

    static AsrPass toPass(const qwen3asr::Result& r)
    {
        const qwen3asr::Timings& tm = r.timings;
        AsrPass p;
        p.language = r.language;
        p.text = r.text;
        p.stopped = r.stopped;
        p.audioMs = tm.audioSec * 1000.0;
        p.encoderMs = tm.melMs + tm.encodeMs;
        p.firstTokenMs = tm.firstTokenMs > 0 ? tm.firstTokenMs : tm.prefillMs;
        p.firstTextMs = tm.firstTextMs;
        p.decodeMs = tm.decodeMs;
        p.totalMs = tm.totalMs;
        p.generated = tm.generated;
        return p;
    }
};

}   // namespace

std::unique_ptr<AsrEngine> createAsrEngine(const std::string& modelDir, bool fp16)
{
    return std::make_unique<AsrEngineImpl>(modelDir, fp16);
}

}   // namespace vai_app
