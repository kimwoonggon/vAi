/*=============================================================================
  Written by   (contributor)
  JNI          libvai_app: the Compose app's bridge to vAi
               (ai.vai.app.engine.VaiNative). The same file builds for the
               desktop (macOS, JDK headers) and later for Android (NDK).

                 buildInfo()                         JSON: shader folder, kinds, platform
                 vulkanInfo()                        JSON (vkinfo.h), its own VkInstance
                 vaiDeviceInfo()                     JSON: vAi's own device
                 processMemory()                     JSON: resident / peak / footprint MiB
                 textLoad(kind, dir, fp16, ctx, cb)  handle (> 0)
                 textUnload(handle)                  frees the model, then the shared
                                                     pool's idle buffers (BufferPool::trim)
                 textReset(handle)                   a new conversation
                 textGenerate(handle, text, images, temperature, topK, maxTokens, cb)
                                                     JSON: GenStats; tokens stream to
                                                     cb.onToken(byte[]) as they come
                 vadLoad(dir, gpu)                   Silero VAD handle (> 0): vAi or the CPU fallback
                 vadProbability(handle, frame)       one 512-sample frame's speech probability
                 vadReset / vadUnload(handle)        a new stream / frees it
                 asrLoad(dir, fp16)                  Qwen3-ASR handle (> 0)
                 asrTranscribe(handle, pcm, lang, cb) one pass; the text so far to cb.onToken
                 asrStreamBegin/Push/Poll/Finish     incremental streaming of one segment
                 asrCancel / asrUnload(handle)       ends the running pass / frees it
                 sam3Load(dir, fp16, cb)             SAM 3.1 handle (> 0); dir from prepare-assets.py
                 sam3Unload(handle)                  frees it, then the shared pool's idle buffers
                 sam3SetImage(handle, argb, w, h)    ViT + FPN, cached for the next prompts; ms
                 sam3Click(handle, points, labels, box, multimask, maskInput)
                                                     float[]: K, maskSize, objectScore, ms,
                                                     iou[K], logits[K * maskSize^2]; box and
                                                     maskInput may be null
                 sam3Segment(handle, prompt, floor)  float[]: presence, maskSize, n, promptMs, then
                                                     n x (query, score, x0, y0, x1, y1), then
                                                     n x maskSize^2 probabilities; score >= floor
                 sam3SegmentExemplars(handle, prompt, boxes, labels, floor)
                 faceswapLoad(dir, fp16, cb)         face swap handle (> 0); dir from
                                                     convert-checkpoint.py (faceswap_engine.h)
                 faceswapUnload(handle)              frees it, then the pool's idle buffers
                 faceswapDetect(handle, argb, w, h)  float[]: ms, n, then n x 16 (score, box[4],
                                                     kps[10], turn)
                 faceswapIdentity(handle, argb, w, h) float[]: ms, found, face[16], latent[512]
                                                     (found 0: ms, 0 only)
                 faceswapSwap(handle, argb, w, h, latent, faces)  int[] ARGB, the same size;
                                                     faces n x 16 as faceswapDetect's
                 faceswapTimings(handle)             double[]: load, detect, identity, align,
                                                     generator, paste, swap total, swapped
                                                     the same with exemplar boxes (x0, y0, x1,
                                                     y1 per box, labels 1 positive / 0
                                                     negative); prompt may be empty
                 stop(on)                            asks a running load / generation to
                                                     stop at its next token / phase

               Every call blocks: the app makes them from one background thread
               (NativeExecutor). C++ exceptions come back as RuntimeException.
=============================================================================*/

#include "process_memory.h"
#include "faceswap_engine.h"
#include "sam3_engine.h"
#include "splat_engine.h"
#include "text_engines.h"
#include "vad_engine.h"
#include "asr_engine.h"
#include "vkinfo.h"

#include <jni.h>
#include <sys/resource.h>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#if defined(__ANDROID__)
    #include <android/log.h>
    #include <fstream>
#endif

using namespace vai_app;

namespace {

std::atomic<bool> gStop{ false };
std::mutex gEnginesMutex;
// Never destroyed: an engine still loaded when the process exits is not torn down by the static
// destructors, which may run after the Vulkan device is gone (its buffers' handles with it).
std::map<jlong, std::unique_ptr<TextEngine>>& gEngines = *new std::map<jlong, std::unique_ptr<TextEngine>>;
std::map<jlong, std::unique_ptr<Sam3Engine>>& gSam3Engines = *new std::map<jlong, std::unique_ptr<Sam3Engine>>;   // same handle counter and mutex
std::map<jlong, std::unique_ptr<VadEngine>>& gVadEngines = *new std::map<jlong, std::unique_ptr<VadEngine>>;     // same handle counter and mutex
std::map<jlong, std::unique_ptr<AsrEngine>>& gAsrEngines = *new std::map<jlong, std::unique_ptr<AsrEngine>>;     // same handle counter and mutex
std::map<jlong, std::unique_ptr<SplatEngine>>& gSplatEngines = *new std::map<jlong, std::unique_ptr<SplatEngine>>;   // same handle counter and mutex
std::map<jlong, std::unique_ptr<FaceSwapEngine>>& gFaceSwapEngines = *new std::map<jlong, std::unique_ptr<FaceSwapEngine>>;   // same handle counter and mutex
jlong gNextHandle = 1;
int gLoadsInFlight = 0;   // under gEnginesMutex: a net being built takes descriptor sets

// While a model loads, the descriptor-set blocks must stay (its nodes take sets from them).
struct LoadInFlight
{
    LoadInFlight() { std::lock_guard lock(gEnginesMutex); ++gLoadsInFlight; }
    ~LoadInFlight() { std::lock_guard lock(gEnginesMutex); --gLoadsInFlight; }
};

// After an unload (and on the system's memory pressure): the shared pool's idle buffers, and the
// descriptor-set blocks once no model is loaded or loading. Returns the pooled bytes freed.
size_t trimAfterUnload()
{
    bool none;
    {
        std::lock_guard lock(gEnginesMutex);
        none = gLoadsInFlight == 0 && gEngines.empty() && gSam3Engines.empty() && gVadEngines.empty() &&
               gAsrEngines.empty() && gSplatEngines.empty() && gFaceSwapEngines.empty();
    }
    return trimGpuMemory(none);
}

std::string toString(JNIEnv* env, jstring text)
{
    if (!text)
        return {};
    // GetStringUTFChars gives modified UTF-8; go through the UTF-16 chars and the
    // JVM's own encoder instead, so text beyond the BMP (emoji) arrives as real UTF-8.
    jclass stringClass = env->FindClass("java/lang/String");
    jmethodID getBytes = env->GetMethodID(stringClass, "getBytes", "(Ljava/lang/String;)[B");
    jstring charset = env->NewStringUTF("UTF-8");
    auto bytes = (jbyteArray)env->CallObjectMethod(text, getBytes, charset);
    std::string out;
    if (bytes)
    {
        const jsize n = env->GetArrayLength(bytes);
        out.resize(size_t(n));
        env->GetByteArrayRegion(bytes, 0, n, reinterpret_cast<jbyte*>(out.data()));
        env->DeleteLocalRef(bytes);
    }
    env->DeleteLocalRef(charset);
    env->DeleteLocalRef(stringClass);
    return out;
}

jstring toJava(JNIEnv* env, const std::string& text)
{
    // The JSON we return is ASCII apart from model text, which jsonString keeps as UTF-8 bytes:
    // build the String from bytes so non-ASCII survives (NewStringUTF wants modified UTF-8).
    jbyteArray bytes = env->NewByteArray(jsize(text.size()));
    env->SetByteArrayRegion(bytes, 0, jsize(text.size()), reinterpret_cast<const jbyte*>(text.data()));
    jclass stringClass = env->FindClass("java/lang/String");
    jmethodID ctor = env->GetMethodID(stringClass, "<init>", "([BLjava/lang/String;)V");
    jstring charset = env->NewStringUTF("UTF-8");
    auto out = (jstring)env->NewObject(stringClass, ctor, bytes, charset);
    env->DeleteLocalRef(bytes);
    env->DeleteLocalRef(charset);
    env->DeleteLocalRef(stringClass);
    return out;
}

void throwJava(JNIEnv* env, const std::string& message)
{
#if defined(__ANDROID__)
    __android_log_print(ANDROID_LOG_ERROR, "vai", "%s", message.c_str());
#endif
    env->ThrowNew(env->FindClass("java/lang/RuntimeException"), message.c_str());
}

// listener.onProgress(String) / listener.onToken(byte[]), when a listener is given.
struct Listener
{
    JNIEnv* env;
    jobject obj;
    jmethodID onProgress = nullptr;
    jmethodID onToken = nullptr;

    Listener(JNIEnv* env, jobject obj)
    : env(env)
    , obj(obj)
    {
        if (!obj)
            return;
        jclass cls = env->GetObjectClass(obj);
        onProgress = env->GetMethodID(cls, "onProgress", "(Ljava/lang/String;)V");
        onToken = env->GetMethodID(cls, "onToken", "([B)V");
        env->DeleteLocalRef(cls);
        if (env->ExceptionCheck())
            env->ExceptionClear();
    }

    void progress(const std::string& stage) const
    {
        if (!obj || !onProgress)
            return;
        jstring text = env->NewStringUTF(stage.c_str());
        env->CallVoidMethod(obj, onProgress, text);
        env->DeleteLocalRef(text);
        if (env->ExceptionCheck())
            env->ExceptionClear();
    }

    void token(const std::string& piece) const
    {
        if (!obj || !onToken)
            return;
        jbyteArray bytes = env->NewByteArray(jsize(piece.size()));
        env->SetByteArrayRegion(bytes, 0, jsize(piece.size()), reinterpret_cast<const jbyte*>(piece.data()));
        env->CallVoidMethod(obj, onToken, bytes);
        env->DeleteLocalRef(bytes);
        if (env->ExceptionCheck())
            env->ExceptionClear();
    }
};

TextEngine* engine(jlong handle)
{
    std::lock_guard lock(gEnginesMutex);
    auto it = gEngines.find(handle);
    if (it == gEngines.end())
        throw std::runtime_error("no loaded model with handle " + std::to_string(handle));
    return it->second.get();
}

// Resident, peak resident and physical footprint of the process, MiB (process_memory.h).
std::string memoryJson()
{
    std::string m = processMemoryJson();
    m.pop_back();
    return m + ",\"gpu\":" + gpuPoolJson() + "}";
}

std::string statsJson(const GenStats& s, const std::string& kind)
{
    std::string ids = "[";
    for (size_t i = 0; i < s.tokenIds.size(); ++i)
        ids += (i ? "," : "") + std::to_string(s.tokenIds[i]);
    ids += "]";
    return "{\"kind\":" + jsonString(kind) + ",\"promptTokens\":" + std::to_string(s.promptTokens) +
           ",\"newTokens\":" + std::to_string(s.newTokens) + ",\"contextUsed\":" + std::to_string(s.contextUsed) +
           ",\"contextMax\":" + std::to_string(s.contextMax) + ",\"prefillMs\":" + std::to_string(s.prefillMs) +
           ",\"decodeMs\":" + std::to_string(s.decodeMs) + ",\"stopReason\":" + jsonString(s.stopReason) +
           ",\"tokenIds\":" + ids + ",\"memory\":" + memoryJson() + "}";
}

#if defined(__ANDROID__)
constexpr const char* kDefaultSlicing = "16,1";
#endif

}   // namespace


extern "C"
{

    JNIEXPORT jint JNI_OnLoad(JavaVM*, void*)
    {
#if defined(__APPLE__)
        // The Mac's Vulkan is KosmicKrisp (Mesa on Metal). The loader reads VK_ICD_FILENAMES when
        // the first instance is made, so pointing it here works when the launcher did not.
        const char* icd = "/opt/homebrew/share/vulkan/icd.d/kosmickrisp_mesa_icd.aarch64.json";
        if (!getenv("VK_ICD_FILENAMES") && !getenv("VK_DRIVER_FILES") && std::filesystem::exists(icd))
            setenv("VK_ICD_FILENAMES", icd, 0);
#endif
#if defined(__ANDROID__)
        // No forward as one seconds-long GPU submission on a phone (SAM 3.1's ViT + FPN is one
        // ~4 s command buffer): every net's recording is cut into submissions of 16 nodes, at
        // most 1 queued, so the compositor reaches the GPU between them (bit-identical results;
        // NeuralNetConfig::submitSliceNodes). `adb shell setprop debug.vai.slice N,M` overrides
        // it at the next start; "0,0" is one submission per forward.
        if (!getenv("VAI_SUBMIT_SLICING"))
        {
            const std::string prop = vai_app::systemProperty("debug.vai.slice");
            setenv("VAI_SUBMIT_SLICING", prop.empty() ? kDefaultSlicing : prop.c_str(), 1);
        }
#endif
        return JNI_VERSION_1_6;
    }

    JNIEXPORT jstring JNICALL Java_ai_vai_app_engine_VaiNative_buildInfo(JNIEnv* env, jobject)
    {
        const char* icd = getenv("VK_ICD_FILENAMES");
        const std::string json = "{\"shaderDir\":" + jsonString(SHADER_OUTPUT_DIR) +
                                 ",\"kinds\":" + jsonString(knownKinds()) +
                                 ",\"vaiDataDir\":" + jsonString(VAI_DATA_DIR) +   // its parent: the vAi tree
                                 ",\"submitSlicing\":" + jsonString(getenv("VAI_SUBMIT_SLICING") ? getenv("VAI_SUBMIT_SLICING") : "") +
                                 ",\"icd\":" + jsonString(icd ? icd : "") +
#if defined(__ANDROID__)
                                 ",\"platform\":\"android\"" +
#elif defined(__APPLE__)
                                 ",\"platform\":\"macos\"" +
#else
                                 ",\"platform\":\"other\"" +
#endif
                                 ",\"compiled\":" + jsonString(std::string(__DATE__) + " " + __TIME__) + "}";
        return toJava(env, json);
    }

    JNIEXPORT jstring JNICALL Java_ai_vai_app_engine_VaiNative_vulkanInfo(JNIEnv* env, jobject)
    {
        return toJava(env, vai_app::vulkanInfoJson());
    }

    JNIEXPORT jstring JNICALL Java_ai_vai_app_engine_VaiNative_vaiDeviceInfo(JNIEnv* env, jobject)
    {
        try
        {
            return toJava(env, vaiDeviceJson());
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    // The resource monitor's native numbers, once a second, into [out] (no allocation):
    // [0] resident MiB, [1] physical footprint MiB (0 where the OS has none), [2] vAi's shared
    // pool allocated MiB, [3] VK_EXT_memory_budget usage MiB, [4] its budget MiB; [3] and [4]
    // are NaN without the extension.
    // The GPU pipelines compiled in earlier launches (a file in the app's own folder): call once,
    // before the first model loads. Returns the bytes taken in (0: none or another driver).
    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_pipelineCacheInit(JNIEnv* env, jobject, jstring jPath)
    {
        try
        {
            return jlong(initPipelineCache(toString(env, jPath)));
        }
        catch (const std::exception&)
        {
            return 0;
        }
    }

    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_vaiTrimMemory(JNIEnv*, jobject)
    {
        try
        {
            return jlong(trimAfterUnload());
        }
        catch (const std::exception&)
        {
            return 0;
        }
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_resourceSample(JNIEnv* env, jobject, jdoubleArray out)
    {
        if (!out || env->GetArrayLength(out) < 5)
            return;
        const ProcessMemory m = processMemory();
        double usage = std::nan(""), budget = std::nan("");
        memoryBudgetMiB(usage, budget);
        const double v[5] = { m.residentMiB, m.footprintMiB, sharedPoolAllocatedMiB(), usage, budget };
        env->SetDoubleArrayRegion(out, 0, 5, v);
    }

    JNIEXPORT jstring JNICALL Java_ai_vai_app_engine_VaiNative_processMemory(JNIEnv* env, jobject)
    {
        return toJava(env, memoryJson());
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_stop(JNIEnv*, jobject, jboolean on)
    {
        gStop = on;
    }

    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_textLoad(
        JNIEnv* env, jobject, jstring jKind, jstring jDir, jboolean fp16, jint maxContext, jobject listener)
    {
        try
        {
            const LoadInFlight loading;
            takePipelineCache();
            gStop = false;
            const Listener cb(env, listener);
            auto engine = createTextEngine(
                toString(env, jKind), toString(env, jDir), fp16, uint32_t(std::max(256, int(maxContext))),
                [&](const std::string& stage) { cb.progress(stage); }, gStop);
            std::lock_guard lock(gEnginesMutex);
            const jlong handle = gNextHandle++;
            gEngines[handle] = std::move(engine);
            return handle;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    JNIEXPORT jdouble JNICALL Java_ai_vai_app_engine_VaiNative_textLoadMs(JNIEnv* env, jobject, jlong handle)
    {
        try
        {
            return engine(handle)->loadMs;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_textUnload(JNIEnv*, jobject, jlong handle)
    {
        std::unique_ptr<TextEngine> gone;
        {
            std::lock_guard lock(gEnginesMutex);
            auto it = gEngines.find(handle);
            if (it == gEngines.end())
                return;
            gone = std::move(it->second);
            gEngines.erase(it);
        }
        gone.reset();             // outside the lock: freeing GPU memory takes a moment
        trimAfterUnload();   // and what the shared pool kept for reuse
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_textReset(JNIEnv* env, jobject, jlong handle)
    {
        try
        {
            engine(handle)->reset();
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
        }
    }

    JNIEXPORT jstring JNICALL Java_ai_vai_app_engine_VaiNative_textGenerate(
        JNIEnv* env, jobject, jlong handle, jstring jText, jobjectArray jImages, jfloat temperature, jint topK,
        jint maxTokens, jobject listener)
    {
        try
        {
            gStop = false;
            TextEngine* e = engine(handle);
            std::vector<std::string> images;
            const jsize n = jImages ? env->GetArrayLength(jImages) : 0;
            for (jsize i = 0; i < n; ++i)
            {
                auto s = (jstring)env->GetObjectArrayElement(jImages, i);
                images.push_back(toString(env, s));
                env->DeleteLocalRef(s);
            }
            const Listener cb(env, listener);
            GenParams params{
                .temperature = temperature,
                .topK = uint32_t(std::max(1, int(topK))),
                .maxNewTokens = uint32_t(std::max(1, int(maxTokens))),
            };
            GenStats stats = e->generate(
                toString(env, jText), images, params, [&](const std::string& piece) { cb.token(piece); }, gStop);
            savePipelineCache();   // the first turn built the decoder's pipelines
            return toJava(env, statsJson(stats, e->kind()));
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    // Silero VAD (vad_engine.h). gpu: on vAi, so the engine thread calls it; CPU: any one thread.
    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_vadLoad(JNIEnv* env, jobject, jstring jDir, jboolean gpu)
    {
        try
        {
            const LoadInFlight loading;
            takePipelineCache();
            auto engine = createVadEngine(toString(env, jDir), gpu);
            std::lock_guard lock(gEnginesMutex);
            const jlong handle = gNextHandle++;
            gVadEngines[handle] = std::move(engine);
            return handle;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    JNIEXPORT jdouble JNICALL Java_ai_vai_app_engine_VaiNative_vadLoadMs(JNIEnv*, jobject, jlong handle)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gVadEngines.find(handle);
        return it == gVadEngines.end() ? 0.0 : it->second->loadMs;
    }

    JNIEXPORT jfloat JNICALL Java_ai_vai_app_engine_VaiNative_vadProbability(
        JNIEnv* env, jobject, jlong handle, jfloatArray jFrame)
    {
        try
        {
            VadEngine* engine = nullptr;
            {
                std::lock_guard lock(gEnginesMutex);
                auto it = gVadEngines.find(handle);
                if (it == gVadEngines.end())
                    throw std::invalid_argument("vadProbability: no such handle");
                engine = it->second.get();
            }
            if (env->GetArrayLength(jFrame) != 512)
                throw std::invalid_argument("vadProbability: a frame is 512 samples");
            float frame[512];
            env->GetFloatArrayRegion(jFrame, 0, 512, frame);
            return engine->probability(frame);
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0.0f;
        }
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_vadReset(JNIEnv*, jobject, jlong handle)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gVadEngines.find(handle);
        if (it != gVadEngines.end())
            it->second->reset();
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_vadUnload(JNIEnv*, jobject, jlong handle)
    {
        std::unique_ptr<VadEngine> gone;
        {
            std::lock_guard lock(gEnginesMutex);
            auto it = gVadEngines.find(handle);
            if (it == gVadEngines.end())
                return;
            gone = std::move(it->second);
            gVadEngines.erase(it);
        }
        gone.reset();
        trimAfterUnload();
    }

    // Qwen3-ASR (asr_engine.h), on the engine thread; asrCancel from any thread.
    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_asrLoad(JNIEnv* env, jobject, jstring jDir, jboolean fp16)
    {
        try
        {
            const LoadInFlight loading;
            takePipelineCache();
            auto engine = createAsrEngine(toString(env, jDir), fp16);
            std::lock_guard lock(gEnginesMutex);
            const jlong handle = gNextHandle++;
            gAsrEngines[handle] = std::move(engine);
            return handle;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    JNIEXPORT jdouble JNICALL Java_ai_vai_app_engine_VaiNative_asrLoadMs(JNIEnv*, jobject, jlong handle)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gAsrEngines.find(handle);
        return it == gAsrEngines.end() ? 0.0 : it->second->loadMs;
    }

    // "language\naudioMs,encoderMs,firstTokenMs,firstTextMs,decodeMs,totalMs,generated,stopped\ntext";
    // the transcript so far goes to listener.onToken (UTF-8) after every token that changes it.
    JNIEXPORT jstring JNICALL Java_ai_vai_app_engine_VaiNative_asrTranscribe(
        JNIEnv* env, jobject, jlong handle, jfloatArray jAudio, jstring jLanguage, jobject listener)
    {
        try
        {
            AsrEngine* engine = nullptr;
            {
                std::lock_guard lock(gEnginesMutex);
                auto it = gAsrEngines.find(handle);
                if (it == gAsrEngines.end())
                    throw std::invalid_argument("asrTranscribe: no such handle");
                engine = it->second.get();
            }
            std::vector<float> audio(size_t(env->GetArrayLength(jAudio)));
            env->GetFloatArrayRegion(jAudio, 0, jsize(audio.size()), audio.data());
            const Listener cb(env, listener);
            const AsrPass p = engine->transcribe(audio.data(), audio.size(), toString(env, jLanguage),
                                                 [&](const std::string& text) { cb.token(text); });
            savePipelineCache();
            char stats[256];
            snprintf(stats, sizeof(stats), "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%d", p.audioMs, p.encoderMs, p.firstTokenMs,
                     p.firstTextMs, p.decodeMs, p.totalMs, p.generated, p.stopped ? 1 : 0);
            const std::string out = p.language + "\n" + stats + "\n" + p.text;
            return toJava(env, out);
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    // Streaming (asr_engine.h AsrStreamUpdate): one session per engine, on the engine thread.
    // poll/finish return "updated,revisions,segmentSec,checked,kept,decoded,windowsEncoded,
    // windowsReused,melMs,encodeMs,prefillMs,decodeMs,draftForwards,draftAccepted\nlanguage\nstats\n
    // stable\x01tentative"
    // (stats as asrTranscribe's); the listener gets the text so far with \x01 at the stable end.
    static AsrEngine* asrEngine(jlong handle, const char* what)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gAsrEngines.find(handle);
        if (it == gAsrEngines.end())
            throw std::invalid_argument(std::string(what) + ": no such handle");
        return it->second.get();
    }

    static std::string streamOut(const AsrStreamUpdate& u)
    {
        const AsrPass& p = u.pass;
        char head[256];
        snprintf(head, sizeof(head), "%d,%u,%.3f,%u,%u,%u,%u,%u,%.3f,%.3f,%.3f,%.3f,%u,%u", u.updated ? 1 : 0,
                 u.revisions, u.segmentSec, u.checked, u.kept, u.decoded, u.windowsEncoded, u.windowsReused, u.melMs,
                 u.encodeMs, u.prefillMs, u.decodeMs, u.draftForwards, u.draftAccepted);
        char stats[256];
        snprintf(stats, sizeof(stats), "%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%u,%d", p.audioMs, p.encoderMs, p.firstTokenMs,
                 p.firstTextMs, p.decodeMs, p.totalMs, p.generated, p.stopped ? 1 : 0);
        return std::string(head) + "\n" + u.language + "\n" + stats + "\n" + u.stableText + "\x01" + u.tentativeText;
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_asrStreamBegin(
        JNIEnv* env, jobject, jlong handle, jstring jLanguage)
    {
        try
        {
            asrEngine(handle, "asrStreamBegin")->streamBegin(toString(env, jLanguage));
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
        }
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_asrStreamPush(
        JNIEnv* env, jobject, jlong handle, jfloatArray jAudio)
    {
        try
        {
            AsrEngine* engine = asrEngine(handle, "asrStreamPush");
            std::vector<float> audio(size_t(env->GetArrayLength(jAudio)));
            env->GetFloatArrayRegion(jAudio, 0, jsize(audio.size()), audio.data());
            engine->streamPush(audio.data(), audio.size());
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
        }
    }

    static jstring asrStreamStep(JNIEnv* env, jlong handle, jobject listener, bool final)
    {
        try
        {
            AsrEngine* engine = asrEngine(handle, final ? "asrStreamFinish" : "asrStreamPoll");
            const Listener cb(env, listener);
            const AsrEngine::StreamText onText = [&](const std::string& text, size_t stableBytes) {
                cb.token(text.substr(0, stableBytes) + "\x01" + text.substr(stableBytes));
            };
            const AsrStreamUpdate u = final ? engine->streamFinish(onText) : engine->streamPoll(onText);
            if (u.updated)
                savePipelineCache();
            return toJava(env, streamOut(u));
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    JNIEXPORT jstring JNICALL Java_ai_vai_app_engine_VaiNative_asrStreamPoll(
        JNIEnv* env, jobject, jlong handle, jobject listener)
    {
        return asrStreamStep(env, handle, listener, false);
    }

    JNIEXPORT jstring JNICALL Java_ai_vai_app_engine_VaiNative_asrStreamFinish(
        JNIEnv* env, jobject, jlong handle, jobject listener)
    {
        return asrStreamStep(env, handle, listener, true);
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_asrCancel(JNIEnv*, jobject, jlong handle)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gAsrEngines.find(handle);
        if (it != gAsrEngines.end())
            it->second->cancel();
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_asrUnload(JNIEnv*, jobject, jlong handle)
    {
        std::unique_ptr<AsrEngine> gone;
        {
            std::lock_guard lock(gEnginesMutex);
            auto it = gAsrEngines.find(handle);
            if (it == gAsrEngines.end())
                return;
            gone = std::move(it->second);
            gAsrEngines.erase(it);
        }
        gone.reset();
        trimAfterUnload();
    }

    // SAM 3.1 (sam3_engine.h). The same engine thread as the chat engines calls these.
    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_sam3Load(
        JNIEnv* env, jobject, jstring jDir, jboolean fp16, jobject listener)
    {
        try
        {
            const LoadInFlight loading;
            takePipelineCache();
            gStop = false;
            const Listener cb(env, listener);
            auto engine = createSam3Engine(toString(env, jDir), fp16,
                                           [&](const std::string& stage) { cb.progress(stage); }, gStop);
            std::lock_guard lock(gEnginesMutex);
            const jlong handle = gNextHandle++;
            gSam3Engines[handle] = std::move(engine);
            return handle;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    JNIEXPORT jdouble JNICALL Java_ai_vai_app_engine_VaiNative_sam3LoadMs(JNIEnv*, jobject, jlong handle)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gSam3Engines.find(handle);
        return it == gSam3Engines.end() ? 0.0 : it->second->loadMs;
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_sam3Unload(JNIEnv*, jobject, jlong handle)
    {
        std::unique_ptr<Sam3Engine> gone;
        {
            std::lock_guard lock(gEnginesMutex);
            auto it = gSam3Engines.find(handle);
            if (it == gSam3Engines.end())
                return;
            gone = std::move(it->second);
            gSam3Engines.erase(it);
        }
        gone.reset();
        trimAfterUnload();
    }

    // sam3SetImage with its stages: listener.onProgress("resize" / "vit_fpn") as each starts;
    // returns [prepMs, visionMs, totalMs].
    JNIEXPORT jdoubleArray JNICALL Java_ai_vai_app_engine_VaiNative_sam3SetImageStaged(
        JNIEnv* env, jobject, jlong handle, jintArray jArgb, jint width, jint height, jobject listener)
    {
        try
        {
            Sam3Engine* engine = nullptr;
            {
                std::lock_guard lock(gEnginesMutex);
                auto it = gSam3Engines.find(handle);
                if (it == gSam3Engines.end())
                    throw std::runtime_error("no SAM 3.1 engine " + std::to_string(handle));
                engine = it->second.get();
            }
            const jsize n = env->GetArrayLength(jArgb);
            if (width <= 0 || height <= 0 || n != width * height)
                throw std::invalid_argument("sam3SetImageStaged: " + std::to_string(n) + " pixels for " +
                                            std::to_string(width) + "x" + std::to_string(height));
            std::vector<uint8_t> rgba(size_t(n) * 4);
            {
                jint* argb = env->GetIntArrayElements(jArgb, nullptr);
                for (jsize i = 0; i < n; ++i)
                {
                    const uint32_t p = uint32_t(argb[i]);
                    rgba[4 * i + 0] = uint8_t(p >> 16);
                    rgba[4 * i + 1] = uint8_t(p >> 8);
                    rgba[4 * i + 2] = uint8_t(p);
                    rgba[4 * i + 3] = 255;
                }
                env->ReleaseIntArrayElements(jArgb, argb, JNI_ABORT);
            }
            const Listener cb(env, listener);
            engine->setImageStaged(rgba.data(), uint32_t(width), uint32_t(height),
                                   [&](const std::string& stage) { cb.progress(stage); });
            savePipelineCache();   // the first encode built the encoder's pipelines
            const double out[3] = { engine->prepMs, engine->visionMs, engine->imageMs };
            jdoubleArray arr = env->NewDoubleArray(3);
            env->SetDoubleArrayRegion(arr, 0, 3, out);
            return arr;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    JNIEXPORT jdouble JNICALL Java_ai_vai_app_engine_VaiNative_sam3SetImage(
        JNIEnv* env, jobject, jlong handle, jintArray jArgb, jint width, jint height)
    {
        try
        {
            Sam3Engine* engine = nullptr;
            {
                std::lock_guard lock(gEnginesMutex);
                auto it = gSam3Engines.find(handle);
                if (it == gSam3Engines.end())
                    throw std::runtime_error("no SAM 3.1 engine " + std::to_string(handle));
                engine = it->second.get();
            }
            const jsize n = env->GetArrayLength(jArgb);
            if (width <= 0 || height <= 0 || n != width * height)
                throw std::invalid_argument("sam3SetImage: " + std::to_string(n) + " pixels for " +
                                            std::to_string(width) + "x" + std::to_string(height));
            std::vector<uint8_t> rgba(size_t(n) * 4);
            {
                jint* argb = env->GetIntArrayElements(jArgb, nullptr);
                for (jsize i = 0; i < n; ++i)
                {
                    const uint32_t p = uint32_t(argb[i]);
                    rgba[4 * i + 0] = uint8_t(p >> 16);
                    rgba[4 * i + 1] = uint8_t(p >> 8);
                    rgba[4 * i + 2] = uint8_t(p);
                    rgba[4 * i + 3] = 255;
                }
                env->ReleaseIntArrayElements(jArgb, argb, JNI_ABORT);
            }
            engine->setImage(rgba.data(), uint32_t(width), uint32_t(height));
            return engine->imageMs;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    // sam3Segment's packing: presence, maskSize, n, promptMs, n x (query, score, box), n masks.
    static jfloatArray packSam3Result(JNIEnv* env, const Sam3Result& r)
    {
        const size_t n = r.instances.size();
        std::vector<float> packed;
        packed.reserve(4 + n * 6 + r.masks.size());
        packed.insert(packed.end(), { r.presence, float(r.maskSize), float(n), float(r.promptMs) });
        for (const auto& inst : r.instances)
            packed.insert(packed.end(),
                          { float(inst.query), inst.score, inst.box[0], inst.box[1], inst.box[2], inst.box[3] });
        packed.insert(packed.end(), r.masks.begin(), r.masks.end());
        jfloatArray out = env->NewFloatArray(jsize(packed.size()));
        env->SetFloatArrayRegion(out, 0, jsize(packed.size()), packed.data());
        return out;
    }

    static Sam3Engine* sam3Engine(jlong handle)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gSam3Engines.find(handle);
        if (it == gSam3Engines.end())
            throw std::runtime_error("no SAM 3.1 engine " + std::to_string(handle));
        return it->second.get();
    }

    JNIEXPORT jfloatArray JNICALL Java_ai_vai_app_engine_VaiNative_sam3Segment(
        JNIEnv* env, jobject, jlong handle, jstring jPrompt, jfloat floor)
    {
        try
        {
            return packSam3Result(env, sam3Engine(handle)->segment(toString(env, jPrompt), floor));
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    JNIEXPORT jfloatArray JNICALL Java_ai_vai_app_engine_VaiNative_sam3SegmentExemplars(
        JNIEnv* env, jobject, jlong handle, jstring jPrompt, jfloatArray jBoxes, jintArray jLabels, jfloat floor)
    {
        try
        {
            Sam3Engine* engine = sam3Engine(handle);
            std::vector<float> boxes(jBoxes ? size_t(env->GetArrayLength(jBoxes)) : 0);
            if (jBoxes)
                env->GetFloatArrayRegion(jBoxes, 0, jsize(boxes.size()), boxes.data());
            std::vector<int> labels(jLabels ? size_t(env->GetArrayLength(jLabels)) : 0);
            if (jLabels)
                env->GetIntArrayRegion(jLabels, 0, jsize(labels.size()), reinterpret_cast<jint*>(labels.data()));
            if (boxes.size() != labels.size() * 4)
                throw std::invalid_argument("sam3SegmentExemplars: boxes are x0, y0, x1, y1, one label each");
            if (!labels.empty() && !engine->hasExemplars())
                throw std::runtime_error("this SAM 3.1 checkpoint has no geometry encoder: prepare it again");
            return packSam3Result(env, engine->segment(toString(env, jPrompt), boxes, labels, floor));
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    JNIEXPORT jfloatArray JNICALL Java_ai_vai_app_engine_VaiNative_sam3Click(
        JNIEnv* env, jobject, jlong handle, jfloatArray jPoints, jintArray jLabels, jfloatArray jBox,
        jboolean multimask, jfloatArray jMask)
    {
        try
        {
            Sam3Engine* engine = nullptr;
            {
                std::lock_guard lock(gEnginesMutex);
                auto it = gSam3Engines.find(handle);
                if (it == gSam3Engines.end())
                    throw std::runtime_error("no SAM 3.1 engine " + std::to_string(handle));
                engine = it->second.get();
            }
            if (!engine->hasClickHead())
                throw std::runtime_error("this SAM 3.1 checkpoint has no click head: prepare it again");
            auto floats = [&](jfloatArray a) {
                std::vector<float> v(a ? size_t(env->GetArrayLength(a)) : 0);
                if (a)
                    env->GetFloatArrayRegion(a, 0, jsize(v.size()), v.data());
                return v;
            };
            const std::vector<float> points = floats(jPoints), box = floats(jBox), mask = floats(jMask);
            std::vector<int> labels(jLabels ? size_t(env->GetArrayLength(jLabels)) : 0);
            if (jLabels)
                env->GetIntArrayRegion(jLabels, 0, jsize(labels.size()), reinterpret_cast<jint*>(labels.data()));
            if (points.size() != labels.size() * 2)
                throw std::invalid_argument("sam3Click: points are x, y pairs, one label each");
            if (!box.empty() && box.size() != 4)
                throw std::invalid_argument("sam3Click: box is x0, y0, x1, y1");
            if (labels.empty() && box.empty())
                throw std::invalid_argument("sam3Click: a point or a box");
            const Sam3Click r = engine->click(points, labels, box.empty() ? nullptr : box.data(), multimask,
                                              mask.empty() ? nullptr : &mask);
            std::vector<float> packed;
            packed.reserve(4 + r.iou.size() + r.logits.size());
            packed.insert(packed.end(), { float(r.iou.size()), float(r.maskSize), r.objectScore, float(r.ms) });
            packed.insert(packed.end(), r.iou.begin(), r.iou.end());
            packed.insert(packed.end(), r.logits.begin(), r.logits.end());
            jfloatArray out = env->NewFloatArray(jsize(packed.size()));
            env->SetFloatArrayRegion(out, 0, jsize(packed.size()), packed.data());
            return out;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    // 3D Gaussian splats (splat_engine.h): the 3D viewer's scene and its views.
    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_splatLoadPly(JNIEnv* env, jobject, jstring jPath)
    {
        try
        {
            const LoadInFlight loading;
            auto engine = createSplatEngineFromPly(toString(env, jPath));
            std::lock_guard lock(gEnginesMutex);
            const jlong handle = gNextHandle++;
            gSplatEngines[handle] = std::move(engine);
            return handle;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_splatLoadArrays(JNIEnv* env, jobject, jfloatArray jMeans,
                                                                             jfloatArray jScales, jfloatArray jQuats,
                                                                             jfloatArray jOpacities, jfloatArray jColors)
    {
        try
        {
            const LoadInFlight loading;
            auto floats = [&](jfloatArray a) {
                std::vector<float> v(a ? size_t(env->GetArrayLength(a)) : 0);
                if (a)
                    env->GetFloatArrayRegion(a, 0, jsize(v.size()), v.data());
                return v;
            };
            auto engine = createSplatEngine(floats(jMeans), floats(jScales), floats(jQuats), floats(jOpacities),
                                            floats(jColors));
            std::lock_guard lock(gEnginesMutex);
            const jlong handle = gNextHandle++;
            gSplatEngines[handle] = std::move(engine);
            return handle;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    // [count, lo xyz, hi xyz, center xyz, radius]
    JNIEXPORT jfloatArray JNICALL Java_ai_vai_app_engine_VaiNative_splatBounds(JNIEnv* env, jobject, jlong handle)
    {
        SplatBounds b;
        {
            std::lock_guard lock(gEnginesMutex);
            auto it = gSplatEngines.find(handle);
            if (it == gSplatEngines.end())
            {
                throwJava(env, "no splat scene " + std::to_string(handle));
                return nullptr;
            }
            b = it->second->bounds();
        }
        const float v[11] = { float(b.count), b.lo[0],     b.lo[1],     b.lo[2],     b.hi[0],  b.hi[1],
                              b.hi[2],        b.center[0], b.center[1], b.center[2], b.radius };
        jfloatArray out = env->NewFloatArray(11);
        env->SetFloatArrayRegion(out, 0, 11, v);
        return out;
    }

    // ARGB [height * width]; out ms: the render's time (GPU wait and the blend included).
    JNIEXPORT jintArray JNICALL Java_ai_vai_app_engine_VaiNative_splatRender(JNIEnv* env, jobject, jlong handle,
                                                                            jfloatArray jCamera, jint width,
                                                                            jint height, jint background)
    {
        try
        {
            SplatEngine* engine = nullptr;
            {
                std::lock_guard lock(gEnginesMutex);
                auto it = gSplatEngines.find(handle);
                if (it == gSplatEngines.end())
                    throw std::runtime_error("no splat scene " + std::to_string(handle));
                engine = it->second.get();
            }
            if (!jCamera || env->GetArrayLength(jCamera) != 20)
                throw std::invalid_argument("splatRender: camera is 20 floats");
            std::array<float, 20> cam{};
            env->GetFloatArrayRegion(jCamera, 0, 20, cam.data());
            if (width <= 0 || height <= 0)
                throw std::invalid_argument("splatRender: size");
            const auto px = engine->render(cam, uint32_t(width), uint32_t(height), SplatBackground(background));
            jintArray out = env->NewIntArray(jsize(px.size()));
            env->SetIntArrayRegion(out, 0, jsize(px.size()), reinterpret_cast<const jint*>(px.data()));
            return out;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    JNIEXPORT jdouble JNICALL Java_ai_vai_app_engine_VaiNative_splatLastMs(JNIEnv*, jobject, jlong handle)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gSplatEngines.find(handle);
        return it == gSplatEngines.end() ? 0.0 : it->second->lastMs;
    }

    // [last ms, sessions built, capacity, pairs the last view needed, gpu ms, host ms, build ms]
    JNIEXPORT jdoubleArray JNICALL Java_ai_vai_app_engine_VaiNative_splatStats(JNIEnv* env, jobject, jlong handle)
    {
        double v[7] = { 0, 0, 0, 0, 0, 0, 0 };
        {
            std::lock_guard lock(gEnginesMutex);
            auto it = gSplatEngines.find(handle);
            if (it != gSplatEngines.end())
            {
                const SplatEngine& e = *it->second;
                v[0] = e.lastMs, v[1] = e.rebuilds, v[2] = e.capacity, v[3] = e.pairs, v[4] = e.gpuMs, v[5] = e.hostMs, v[6] = e.buildMs;
            }
        }
        jdoubleArray out = env->NewDoubleArray(7);
        env->SetDoubleArrayRegion(out, 0, 7, v);
        return out;
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_splatUnload(JNIEnv*, jobject, jlong handle)
    {
        std::unique_ptr<SplatEngine> gone;
        {
            std::lock_guard lock(gEnginesMutex);
            auto it = gSplatEngines.find(handle);
            if (it == gSplatEngines.end())
                return;
            gone = std::move(it->second);
            gSplatEngines.erase(it);
        }
        gone.reset();
        trimAfterUnload();
    }

    // Face swap (faceswap_engine.h). The same engine thread as the other models calls these.
    static std::vector<uint8_t> argbToRgba(JNIEnv* env, jintArray jArgb, jint width, jint height, const char* who)
    {
        const jsize n = env->GetArrayLength(jArgb);
        if (width <= 0 || height <= 0 || n != width * height)
            throw std::invalid_argument(std::string(who) + ": " + std::to_string(n) + " pixels for " +
                                        std::to_string(width) + "x" + std::to_string(height));
        std::vector<uint8_t> rgba(size_t(n) * 4);
        jint* argb = env->GetIntArrayElements(jArgb, nullptr);
        for (jsize i = 0; i < n; ++i)
        {
            const uint32_t p = uint32_t(argb[i]);
            rgba[4 * i + 0] = uint8_t(p >> 16);
            rgba[4 * i + 1] = uint8_t(p >> 8);
            rgba[4 * i + 2] = uint8_t(p);
            rgba[4 * i + 3] = 255;
        }
        env->ReleaseIntArrayElements(jArgb, argb, JNI_ABORT);
        return rgba;
    }

    static FaceSwapEngine* faceSwapEngine(jlong handle)
    {
        std::lock_guard lock(gEnginesMutex);
        auto it = gFaceSwapEngines.find(handle);
        if (it == gFaceSwapEngines.end())
            throw std::runtime_error("no face swap engine " + std::to_string(handle));
        return it->second.get();
    }

    static void packFace(std::vector<float>& out, const FaceBox& f)
    {
        out.push_back(f.score);
        out.insert(out.end(), f.box.begin(), f.box.end());
        out.insert(out.end(), f.kps.begin(), f.kps.end());
        out.push_back(float(f.turn));
    }

    static jfloatArray toJavaFloats(JNIEnv* env, const std::vector<float>& v)
    {
        jfloatArray arr = env->NewFloatArray(jsize(v.size()));
        env->SetFloatArrayRegion(arr, 0, jsize(v.size()), v.data());
        return arr;
    }

    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_faceswapLoad(
        JNIEnv* env, jobject, jstring jDir, jboolean fp16, jobject listener)
    {
        try
        {
            const LoadInFlight loading;
            takePipelineCache();
            gStop = false;
            const Listener cb(env, listener);
            auto engine = createFaceSwapEngine(toString(env, jDir), fp16,
                                               [&](const std::string& stage) { cb.progress(stage); }, gStop);
            std::lock_guard lock(gEnginesMutex);
            const jlong handle = gNextHandle++;
            gFaceSwapEngines[handle] = std::move(engine);
            return handle;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return 0;
        }
    }

    JNIEXPORT void JNICALL Java_ai_vai_app_engine_VaiNative_faceswapUnload(JNIEnv*, jobject, jlong handle)
    {
        std::unique_ptr<FaceSwapEngine> gone;
        {
            std::lock_guard lock(gEnginesMutex);
            auto it = gFaceSwapEngines.find(handle);
            if (it == gFaceSwapEngines.end())
                return;
            gone = std::move(it->second);
            gFaceSwapEngines.erase(it);
        }
        gone.reset();
        trimAfterUnload();
    }

    JNIEXPORT jfloatArray JNICALL Java_ai_vai_app_engine_VaiNative_faceswapDetect(
        JNIEnv* env, jobject, jlong handle, jintArray jArgb, jint width, jint height)
    {
        try
        {
            FaceSwapEngine* engine = faceSwapEngine(handle);
            const std::vector<uint8_t> rgba = argbToRgba(env, jArgb, width, height, "faceswapDetect");
            const std::vector<FaceBox> faces = engine->detect(rgba.data(), uint32_t(width), uint32_t(height));
            savePipelineCache();
            std::vector<float> out{ float(engine->detectMs), float(faces.size()) };
            for (const auto& f : faces)
                packFace(out, f);
            return toJavaFloats(env, out);
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    JNIEXPORT jfloatArray JNICALL Java_ai_vai_app_engine_VaiNative_faceswapIdentity(
        JNIEnv* env, jobject, jlong handle, jintArray jArgb, jint width, jint height)
    {
        try
        {
            FaceSwapEngine* engine = faceSwapEngine(handle);
            const std::vector<uint8_t> rgba = argbToRgba(env, jArgb, width, height, "faceswapIdentity");
            const auto id = engine->identity(rgba.data(), uint32_t(width), uint32_t(height));
            savePipelineCache();
            std::vector<float> out{ float(engine->identityMs), id ? 1.0f : 0.0f };
            if (id)
            {
                packFace(out, id->face);
                out.insert(out.end(), id->latent.begin(), id->latent.end());
            }
            return toJavaFloats(env, out);
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    JNIEXPORT jintArray JNICALL Java_ai_vai_app_engine_VaiNative_faceswapSwap(
        JNIEnv* env, jobject, jlong handle, jintArray jArgb, jint width, jint height, jfloatArray jLatent,
        jfloatArray jFaces)
    {
        try
        {
            FaceSwapEngine* engine = faceSwapEngine(handle);
            const std::vector<uint8_t> rgba = argbToRgba(env, jArgb, width, height, "faceswapSwap");
            std::vector<float> latent(size_t(env->GetArrayLength(jLatent)));
            env->GetFloatArrayRegion(jLatent, 0, jsize(latent.size()), latent.data());
            std::vector<float> packed(size_t(env->GetArrayLength(jFaces)));
            env->GetFloatArrayRegion(jFaces, 0, jsize(packed.size()), packed.data());
            if (packed.size() % 16 != 0)
                throw std::invalid_argument("faceswapSwap: faces are 16 values each");
            std::vector<FaceBox> faces(packed.size() / 16);
            for (size_t i = 0; i < faces.size(); ++i)
            {
                const float* p = packed.data() + 16 * i;
                faces[i].score = p[0];
                std::copy_n(p + 1, 4, faces[i].box.begin());
                std::copy_n(p + 5, 10, faces[i].kps.begin());
                faces[i].turn = int(p[15]);
            }
            const std::vector<uint8_t> out = engine->swap(rgba.data(), uint32_t(width), uint32_t(height), latent, faces);
            savePipelineCache();
            const jsize n = width * height;
            std::vector<jint> argb(static_cast<size_t>(n));
            for (jsize i = 0; i < n; ++i)
                argb[i] = jint(0xFF000000u | (uint32_t(out[4 * i]) << 16) | (uint32_t(out[4 * i + 1]) << 8) |
                               uint32_t(out[4 * i + 2]));
            jintArray arr = env->NewIntArray(n);
            env->SetIntArrayRegion(arr, 0, n, argb.data());
            return arr;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    JNIEXPORT jdoubleArray JNICALL Java_ai_vai_app_engine_VaiNative_faceswapTimings(JNIEnv* env, jobject, jlong handle)
    {
        try
        {
            FaceSwapEngine* e = faceSwapEngine(handle);
            const auto& t = e->swapTimings;
            const double out[8] = { e->loadMs, e->detectMs, e->identityMs, t.align, t.generator, t.paste, t.total,
                                    double(t.swapped) };
            jdoubleArray arr = env->NewDoubleArray(8);
            env->SetDoubleArrayRegion(arr, 0, 8, out);
            return arr;
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }
}
