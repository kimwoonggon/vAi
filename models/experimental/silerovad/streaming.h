/*=============================================================================
  Written by   (contributor)
  Streaming    The app-facing API: push 16 kHz samples as they arrive, get the
               speech probability of every 32 ms frame and segment start / end
               events. The recurrent state and the 64-sample context are kept
               between pushes; a frame is scored on vAi (VaiScorer) or on the
               CPU fallback (CpuScorer), the same network either way.

                 silerovad::Net net({ .wDefaultDtype = Fp32, .oDefaultDtype = Fp32 });
                 loadWeights<"silero">(net);
                 silerovad::VaiScorer scorer(net);
                 silerovad::StreamingVad vad(scorer);
                 for (each microphone buffer)
                     for (const VadEvent& e : vad.push(samples, count))
                         e.type == VadEvent::Start ? beginUtterance(e.sample)
                                                   : endUtterance(e.sample, e.reason);
                 vad.flush();   // at the end of the stream

  Segmenter    start at p >= 0.5 with up to 7 frames (224 ms) of pre-roll; in a
               segment, p >= 0.5 clears the quiet count, p < 0.35 adds the frame
               to it, anything between leaves it; end after 800 ms of quiet or at
               12 s; flush() closes an open segment. End events carry the voiced
               samples, so a caller can drop clicks (under 100 ms voiced: keep()).
               silero-reference.py's Segmenter is its twin, for the goldens.
=============================================================================*/

#ifndef EXPERIMENTAL_SILEROVAD_STREAMING_H
#define EXPERIMENTAL_SILEROVAD_STREAMING_H

#include "cpu-net.h"
#include "net.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <vector>


namespace model::experimental::silerovad {


struct SegmenterConfig
{
    float startThreshold = 0.5f;
    float endThreshold = 0.35f;             // Silero's own: max(start - 0.15, 0.01)
    uint32_t prerollFrames = 7;             // 224 ms
    uint32_t silenceSamples = 800 * 16;     // 800 ms
    uint32_t maxSamples = 12 * 16000;       // 12 s
    uint32_t minVoicedSamples = 100 * 16;   // 100 ms: under it, keep() says no
};


struct VadEvent
{
    enum Type { Start, End } type;
    enum Reason { None, Silence, MaxLength, Flush } reason = None;
    uint64_t sample;              // Start: first sample (pre-roll included); End: one past the last
    uint64_t voicedSamples = 0;   // End: samples in frames at p >= startThreshold

    bool keep(const SegmenterConfig& cfg = {}) const { return voicedSamples >= cfg.minVoicedSamples; }
};


class Segmenter
{
    SegmenterConfig cfg_;
    std::deque<uint32_t> preroll_;   // sample counts of the frames before a start
    bool active_ = false;
    uint64_t total_ = 0, start_ = 0, length_ = 0, voiced_ = 0, quiet_ = 0;

    void close(VadEvent::Reason reason, std::vector<VadEvent>& events)
    {
        events.push_back({ VadEvent::End, reason, total_, voiced_ });
        active_ = false;
    }

public:
    explicit Segmenter(SegmenterConfig cfg = {})
    : cfg_(cfg)
    {
    }

    const SegmenterConfig& config() const { return cfg_; }
    bool active() const { return active_; }

    // One frame: its probability and how many real samples it holds (512, or fewer
    // for the zero-padded last one).
    void push(float p, uint32_t samples, std::vector<VadEvent>& events)
    {
        const uint64_t frameStart = total_;
        total_ += samples;
        if (!active_)
        {
            if (p >= cfg_.startThreshold)
            {
                uint64_t pre = 0;
                for (uint32_t n : preroll_)
                    pre += n;
                preroll_.clear();
                active_ = true;
                start_ = frameStart - pre;
                length_ = pre + samples;
                voiced_ = samples;
                quiet_ = 0;
                events.push_back({ VadEvent::Start, VadEvent::None, start_, 0 });
            }
            else
            {
                preroll_.push_back(samples);
                if (preroll_.size() > cfg_.prerollFrames)
                    preroll_.pop_front();
            }
            return;
        }
        length_ += samples;
        if (p >= cfg_.startThreshold)
        {
            voiced_ += samples;
            quiet_ = 0;
        }
        else if (p < cfg_.endThreshold)
            quiet_ += samples;

        if (quiet_ >= cfg_.silenceSamples)
            close(VadEvent::Silence, events);
        else if (length_ >= cfg_.maxSamples)
            close(VadEvent::MaxLength, events);
    }

    void flush(std::vector<VadEvent>& events)
    {
        if (active_)
            close(VadEvent::Flush, events);
    }

    void reset()
    {
        preroll_.clear();
        active_ = false;
        total_ = start_ = length_ = voiced_ = quiet_ = 0;
    }
};


/////////////////////////////////////////////////////////////////////////////////////////
// Scorers - one 576-sample window (64 context + 512 new) in, its probability out,
// the recurrent state kept inside.
/////////////////////////////////////////////////////////////////////////////////////////
class FrameScorer
{
public:
    virtual ~FrameScorer() = default;
    virtual float score(const float* window) = 0;
    virtual void reset() = 0;
};


// On vAi. The state stays on the GPU: each call's outState is the next one's inState.
class VaiScorer : public FrameScorer
{
    Net& net_;
    vai::Tensor windows_, batch_, state_, prob_;

    static vai::Tensor zeroState()
    {
        return vai::Tensor({ 2, ModelConfig::hidden }).setFloats(std::vector<float>(2 * ModelConfig::hidden, 0.0f));
    }

public:
    explicit VaiScorer(Net& net)
    : net_(net)
    , windows_({ 1, 1, ModelConfig::windowSamples })
    , state_(zeroState())
    {
    }

    float score(const float* window) override
    {
        windows_.setFloats(window);
        net_.forward(windows_, state_, &prob_, &state_);
        return readFirst(prob_);
    }

    // N frames in one submission: windows [N * 576] -> probs [N]. The LSTM still
    // steps through them in order, so the result equals N score() calls. The batch
    // tensor is kept while N stays put, so a steady N replays the recorded commands.
    void scoreBatch(const float* windows, uint32_t count, float* probs)
    {
        if (!batch_.validShape() || batch_.shape()[0] != count)
            batch_ = vai::Tensor({ count, 1, ModelConfig::windowSamples });
        batch_.setFloats(windows);
        net_.forward(batch_, state_, &prob_, &state_);
        const std::vector<float> values = readAll(prob_);
        std::copy_n(values.begin(), count, probs);
    }

    void reset() override { state_ = zeroState(); }

    vai::Tensor& state() { return state_; }

    static float readFirst(vai::Tensor& t) { return readAll(t)[0]; }

    static std::vector<float> readAll(vai::Tensor& t)
    {
        const size_t n = t.numElements();
        if (t.dtype() == vai::Dtype::Fp32)
        {
            const float* v = t.getData<float>();
            return { v, v + n };
        }
        std::vector<float> out(n);
        vai::convertDtype(t.getData<uint16_t>(), vai::Dtype::Fp16, out.data(), vai::Dtype::Fp32, n);
        return out;
    }
};


// On the CPU (cpu-net.h), FP32.
class CpuScorer : public FrameScorer
{
    CpuNet& net_;
    std::array<float, 2 * ModelConfig::hidden> state_{};

public:
    explicit CpuScorer(CpuNet& net)
    : net_(net)
    {
    }

    float score(const float* window) override { return net_.step(window, state_.data()); }
    void reset() override { state_.fill(0.0f); }

    std::array<float, 2 * ModelConfig::hidden>& state() { return state_; }
};


/////////////////////////////////////////////////////////////////////////////////////////
// StreamingVad - any number of samples per push; frames of 512 inside.
/////////////////////////////////////////////////////////////////////////////////////////
class StreamingVad
{
    using Cfg = ModelConfig;

    FrameScorer& scorer_;
    Segmenter segmenter_;
    std::array<float, Cfg::windowSamples> window_{};   // [0, 64) context, then the frame
    uint32_t filled_ = 0;                              // samples of the current frame
    float probability_ = 0.0f;
    uint64_t frames_ = 0;

    void scoreFrame(uint32_t realSamples, std::vector<VadEvent>& events)
    {
        probability_ = scorer_.score(window_.data());
        ++frames_;
        segmenter_.push(probability_, realSamples, events);
        std::copy_n(window_.end() - Cfg::contextSamples, Cfg::contextSamples, window_.begin());
        filled_ = 0;
    }

public:
    explicit StreamingVad(FrameScorer& scorer, SegmenterConfig cfg = {})
    : scorer_(scorer)
    , segmenter_(cfg)
    {
    }

    // samples: 16 kHz mono in [-1, 1]
    std::vector<VadEvent> push(const float* samples, size_t count)
    {
        std::vector<VadEvent> events;
        while (count)
        {
            const size_t take = std::min<size_t>(count, Cfg::frameSamples - filled_);
            std::copy_n(samples, take, window_.begin() + Cfg::contextSamples + filled_);
            filled_ += uint32_t(take);
            samples += take;
            count -= take;
            if (filled_ == Cfg::frameSamples)
                scoreFrame(Cfg::frameSamples, events);
        }
        return events;
    }

    // PCM16, as a microphone gives it
    std::vector<VadEvent> push(const int16_t* pcm, size_t count)
    {
        std::vector<VadEvent> events;
        float buf[Cfg::frameSamples];
        while (count)
        {
            const size_t take = std::min<size_t>(count, Cfg::frameSamples);
            for (size_t i = 0; i < take; ++i)
                buf[i] = float(pcm[i]) / 32768.0f;
            std::vector<VadEvent> more = push(buf, take);
            events.insert(events.end(), more.begin(), more.end());
            pcm += take;
            count -= take;
        }
        return events;
    }

    // Scores a partial last frame, zero-padded, and closes an open segment.
    std::vector<VadEvent> flush()
    {
        std::vector<VadEvent> events;
        if (filled_)
        {
            const uint32_t real = filled_;
            std::fill(window_.begin() + Cfg::contextSamples + filled_, window_.end(), 0.0f);
            scoreFrame(real, events);
        }
        segmenter_.flush(events);
        return events;
    }

    void reset()
    {
        scorer_.reset();
        segmenter_.reset();
        window_.fill(0.0f);
        filled_ = 0;
        probability_ = 0.0f;
        frames_ = 0;
    }

    float probability() const { return probability_; }   // the last frame's
    uint64_t frames() const { return frames_; }
    bool inSpeech() const { return segmenter_.active(); }
};


}   // namespace model::experimental::silerovad

#endif   // EXPERIMENTAL_SILEROVAD_STREAMING_H
