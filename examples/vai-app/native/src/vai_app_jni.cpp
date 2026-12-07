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
                 stop(on)                            asks a running load / generation to
                                                     stop at its next token / phase

               Every call blocks: the app makes them from one background thread
               (NativeExecutor). C++ exceptions come back as RuntimeException.
=============================================================================*/

#include "process_memory.h"
#include "sam3_engine.h"
#include "text_engines.h"
#include "vkinfo.h"

#include <jni.h>
#include <sys/resource.h>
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
std::map<jlong, std::unique_ptr<TextEngine>> gEngines;
std::map<jlong, std::unique_ptr<Sam3Engine>> gSam3Engines;   // same handle counter and mutex
jlong gNextHandle = 1;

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
        releaseIdleGpuMemory();   // and what the shared pool kept for reuse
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
            return toJava(env, statsJson(stats, e->kind()));
        }
        catch (const std::exception& e)
        {
            throwJava(env, e.what());
            return nullptr;
        }
    }

    // SAM 3.1 (sam3_engine.h). The same engine thread as the chat engines calls these.
    JNIEXPORT jlong JNICALL Java_ai_vai_app_engine_VaiNative_sam3Load(
        JNIEnv* env, jobject, jstring jDir, jboolean fp16, jobject listener)
    {
        try
        {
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
        releaseIdleGpuMemory();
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

    JNIEXPORT jfloatArray JNICALL Java_ai_vai_app_engine_VaiNative_sam3Segment(
        JNIEnv* env, jobject, jlong handle, jstring jPrompt, jfloat floor)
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
            const Sam3Result r = engine->segment(toString(env, jPrompt), floor);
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
}
