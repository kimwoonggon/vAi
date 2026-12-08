/*=============================================================================
  Written by   (contributor)
  Test         Fakes for the view-model tests: an in-memory VisionIo, a
               scripted text engine, a model store with a fake disk.
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.GenParams
import ai.vai.app.chat.GenStats
import ai.vai.app.chat.TextEngine
import ai.vai.app.chat.TextEngineProvider
import ai.vai.app.model.CancelCheck
import ai.vai.app.model.InstallState
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.ModelStore
import ai.vai.app.vision.OverlayLabel
import ai.vai.app.vision.RgbImage
import ai.vai.app.vision.VisionIo

class MemoryVisionIo(private val images: Map<String, RgbImage>) : VisionIo {
    val written = mutableMapOf<String, String>()
    val pngs = mutableMapOf<String, Triple<IntArray, Int, Int>>()
    val labels = mutableMapOf<String, List<OverlayLabel>>()

    override fun loadImage(path: String) = images[path] ?: throw IllegalArgumentException("no image $path")
    override fun listImages(folder: String) = images.keys.filter { it.startsWith("$folder/") }.sorted()
    override fun fileName(path: String) = path.substringAfterLast('/')
    override fun writeOverlayPng(path: String, argb: IntArray, width: Int, height: Int, labels: List<OverlayLabel>) {
        pngs[path] = Triple(argb, width, height)
        this.labels[path] = labels
    }
    override fun writeText(path: String, text: String) { written[path] = text }
    override fun join(dir: String, name: String) = "$dir/$name"
    override fun ensureDir(dir: String) {}

    companion object {
        fun gradient(w: Int, h: Int) = RgbImage(w, h, IntArray(w * h) { i ->
            val x = i % w; val y = i / w
            (0xFF shl 24) or ((x * 255 / w) shl 16) or ((y * 255 / h) shl 8) or 0x40
        })
    }
}

/** Replies with [reply] split into [pieces]; stops early when asked. */
class ScriptedProvider(
    var reply: String = "Paris is the capital.",
    var pieces: Int = 4,
    var failLoad: String? = null,
    var unavailable: String? = null,
) : TextEngineProvider {
    val loads = mutableListOf<Pair<String, Boolean>>()
    val engines = mutableListOf<ScriptedEngine>()
    @kotlin.concurrent.Volatile var stopRequested = false
    /** Called between pieces (tests use it to press stop mid-reply). */
    var betweenPieces: (Int) -> Unit = {}

    override fun unavailableReason(spec: ModelSpec) = unavailable

    /** The files on disk per model id (absent: not tracked, loadable). */
    val install = mutableMapOf<String, ai.vai.app.model.InstallState>()
    override fun installState(spec: ModelSpec) = install[spec.id]
    override fun load(spec: ModelSpec, fp16: Boolean, maxContext: Int, onProgress: (String) -> Unit): TextEngine {
        stopRequested = false
        onProgress("weights")
        failLoad?.let { throw IllegalStateException(it) }
        loads += spec.id to fp16
        return ScriptedEngine(this, spec, fp16).also { engines += it }
    }
    override fun requestStop() { stopRequested = true }
}

class ScriptedEngine(private val p: ScriptedProvider, override val spec: ModelSpec, override val fp16: Boolean) : TextEngine {
    override val loadMillis = 12.0
    val turns = mutableListOf<Triple<String, List<String>, GenParams>>()
    var resets = 0
    var closed = false

    override fun generate(text: String, imagePaths: List<String>, params: GenParams, onToken: (String) -> Unit): GenStats {
        p.stopRequested = false
        turns += Triple(text, imagePaths, params)
        val size = (p.reply.length + p.pieces - 1) / p.pieces
        val chunks = p.reply.chunked(size)
        var n = 0
        var reason = "eos"
        for ((i, c) in chunks.withIndex()) {
            if (n >= params.maxTokens) { reason = "max_tokens"; break }
            onToken(c); n++
            p.betweenPieces(i)
            if (p.stopRequested) { reason = "stopped"; break }
        }
        return GenStats(promptTokens = text.length, newTokens = n, prefillMs = 5.0, decodeMs = 10.0 * n, stopReason = reason,
            tokenIds = (0 until n).toList())
    }
    override fun reset() { resets++ }
    override fun close() { closed = true }
}

class FakeStore(private val failSha: Set<String> = emptySet()) : ModelStore {
    val bytes = mutableMapOf<String, Long>()
    val deleted = mutableListOf<String>()
    override fun state(spec: ModelSpec): InstallState {
        val b = bytes[spec.id] ?: 0
        val complete = if (spec.files.isEmpty()) spec.id in prepared else b == spec.downloadBytes
        return InstallState(b, complete, dir = "/models/${spec.id}")
    }
    /** Models made by their prepare step (no file list). */
    val prepared = mutableSetOf<String>()
    override fun dir(spec: ModelSpec) = "/models/${spec.id}"
    override fun download(spec: ModelSpec, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck) {
        if (spec.files.isEmpty()) {
            onProgress("prepare", 0, 0)
            prepared += spec.id
            bytes[spec.id] = 1L shl 30
            return
        }
        var done = bytes[spec.id] ?: 0
        val step = spec.downloadBytes / 4 + 1
        while (done < spec.downloadBytes) {
            if (cancel.cancelled()) throw IllegalStateException("cancelled")
            done = minOf(spec.downloadBytes, done + step)
            bytes[spec.id] = done
            onProgress(spec.files[0].name, done, spec.downloadBytes)
        }
        if (spec.id in failSha) throw IllegalStateException("SHA-256 mismatch")
    }
    override fun verify(spec: ModelSpec, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck) =
        if (spec.id in failSha) listOf(spec.files.firstOrNull()?.name ?: "model.safetensors") else emptyList()
    override fun delete(spec: ModelSpec) { bytes.remove(spec.id); deleted += spec.id }
    override fun freeBytes() = 100L shl 30
}
