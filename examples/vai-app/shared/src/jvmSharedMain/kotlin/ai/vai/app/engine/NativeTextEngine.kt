/*=============================================================================
  Written by   (contributor)
  Engine       TextEngineProvider over libvai_app: a model loads from its
               folder in the model store (Models tab), runs on the caller's
               thread (the app's engine thread), and streams its reply's
               bytes through Utf8StreamDecoder so only whole characters
               reach the UI.
=============================================================================*/

package ai.vai.app.engine

import ai.vai.app.chat.GenParams
import ai.vai.app.chat.GenStats
import ai.vai.app.chat.TextEngine
import ai.vai.app.chat.TextEngineProvider
import ai.vai.app.chat.Utf8StreamDecoder
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.ModelStore
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive

class NativeTextEngineProvider(private val store: ModelStore) : TextEngineProvider {

    override fun unavailableReason(spec: ModelSpec): String? {
        VaiNative.loadError?.let { return it }
        if (spec.pendingReason != null) return spec.pendingReason
        val s = store.state(spec)
        if (!s.complete) return "model files not downloaded (Models tab): ${s.dir}"
        return null
    }

    override fun load(spec: ModelSpec, fp16: Boolean, maxContext: Int, onProgress: (String) -> Unit): TextEngine {
        unavailableReason(spec)?.let { throw IllegalStateException(it) }
        val handle = VaiNative.textLoad(spec.id, store.dir(spec), fp16, maxContext, object : NativeListener {
            override fun onProgress(stage: String) = onProgress(stage)
        })
        return NativeTextEngine(handle, spec, fp16, VaiNative.textLoadMs(handle))
    }

    override fun requestStop() = VaiNative.stop(true)

    override fun installState(spec: ModelSpec) = store.state(spec)
}

class NativeTextEngine(
    private var handle: Long,
    override val spec: ModelSpec,
    override val fp16: Boolean,
    override val loadMillis: Double,
) : TextEngine {

    override fun generate(text: String, imagePaths: List<String>, params: GenParams, onToken: (String) -> Unit): GenStats {
        check(handle > 0) { "engine closed" }
        val decoder = Utf8StreamDecoder()
        val json = VaiNative.textGenerate(handle, text, imagePaths.toTypedArray(), params.temperature, params.topK,
            params.maxTokens, object : NativeListener {
                override fun onToken(bytes: ByteArray) {
                    val piece = decoder.feed(bytes)
                    if (piece.isNotEmpty()) onToken(piece)
                }
            })
        // A tail still held is a character the token limit (or Stop) cut in half: dropped, not shown as U+FFFD.
        decoder.flush()
        return parseStats(json)
    }

    override fun reset() {
        if (handle > 0) VaiNative.textReset(handle)
    }

    override fun close() {
        if (handle > 0) VaiNative.textUnload(handle)
        handle = 0
    }

    companion object {
        fun parseStats(json: String): GenStats {
            val o: JsonObject = Json.parseToJsonElement(json).jsonObject
            val mem = o["memory"]?.jsonObject
            return GenStats(
                promptTokens = o["promptTokens"]!!.jsonPrimitive.int,
                newTokens = o["newTokens"]!!.jsonPrimitive.int,
                prefillMs = o["prefillMs"]!!.jsonPrimitive.double,
                decodeMs = o["decodeMs"]!!.jsonPrimitive.double,
                stopReason = o["stopReason"]!!.jsonPrimitive.content,
                contextUsed = o["contextUsed"]!!.jsonPrimitive.int,
                contextMax = o["contextMax"]!!.jsonPrimitive.int,
                tokenIds = o["tokenIds"]!!.jsonArray.map { it.jsonPrimitive.int },
                residentMiB = mem?.get("residentMiB")?.jsonPrimitive?.double ?: 0.0,
                peakMiB = mem?.get("peakMiB")?.jsonPrimitive?.double ?: 0.0,
            )
        }
    }
}
