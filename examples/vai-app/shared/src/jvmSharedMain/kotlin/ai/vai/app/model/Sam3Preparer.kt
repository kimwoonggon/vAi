/*=============================================================================
  Written by   (contributor)
  Models       SAM 3.1's install. Its official checkpoint (facebook/sam3.1,
               sam3.1_multiplex.pt, gated) is PyTorch and holds more than the
               image detector; the port's prepare-assets.py downloads it with
               the user's Hugging Face login and remaps the detector's tensors
               into model.safetensors (FP32) next to config, processor and
               tokenizer files and a convert.json with the result's SHA-256.
               That conversion needs Python with torch, safetensors and
               huggingface_hub, so it is a one-time setup step, not a download:

                 import   VAI_APP_SAM3_IMPORT (or -Dvai.sam3.import) names a
                          folder prepare-assets.py already made: its
                          model.safetensors is checked against its convert.json,
                          then the model's files are hard-linked in (copied when
                          a link cannot be made, e.g. another volume)
                 Android  no Python on the device: Prepare imports the folder
                          the app names (its external files/import/sam3, where
                          adb push or a file manager can put what the Mac's
                          prepare-assets.py made), checked the same way and
                          copied in (another volume: no link)
                 prepare  otherwise: VAI_APP_PYTHON (default python3) runs
                          <vAi>/models/experimental/sam3/prepare-assets.py
                          --variant sam3.1 --data <dir>/.prepare, its output
                          lines become progress, then the result moves in and
                          is checked the same way

               Weights are never bundled: they land in the app's models folder
               only on this machine, under the SAM License.
=============================================================================*/

package ai.vai.app.model

import ai.vai.app.engine.VaiNative
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

class Sam3Preparer(
    private val python: String = System.getenv("VAI_APP_PYTHON") ?: "python3",
    private val script: File? = null,   // null: defaultScript(), looked up when needed
    private val importFrom: File? = (System.getProperty("vai.sam3.import") ?: System.getenv("VAI_APP_SAM3_IMPORT"))
        ?.takeIf { it.isNotBlank() }?.let(::File),
    /** Android: a folder looked at when Prepare is pressed (no Python there; see the header). */
    private val importDir: (() -> File?)? = null,
) : Preparer {
    override fun state(dir: File): InstallState {
        val bytes = FILES.sumOf { File(dir, it).takeIf(File::isFile)?.length() ?: 0L }
        return InstallState(bytesPresent = bytes, complete = REQUIRED.all { File(dir, it).isFile }, dir = dir.path)
    }

    override fun prepare(dir: File, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck) {
        if (!dir.isDirectory && !dir.mkdirs()) throw IOException("cannot create $dir")
        val from = importFrom ?: importDir?.invoke()?.takeIf { File(it, "model.safetensors").isFile }
        if (from != null) {
            if (verify(from, onProgress, cancel).isNotEmpty()) {
                throw IOException("$from: model.safetensors SHA-256 is not its convert.json's (or files are missing)")
            }
            install(from, dir, move = false)
        } else if (importDir != null) {
            throw IOException(
                "No converted SAM 3.1 folder in ${importDir.invoke()}: this device cannot run prepare-assets.py " +
                    "(Python + torch). Put the folder it made on a computer there (adb push), then Prepare again.",
            )
        } else {
            val scratch = File(dir, ".prepare")
            try {
                runScript(scratch, onProgress, cancel)
                val out = File(scratch, "ckpts/sam3/facebook-sam3.1")
                val tok = File(scratch, "tokenizers/sam3/tokenizer.json")
                if (!File(out, "tokenizer.json").isFile && tok.isFile) Files.move(tok.toPath(), File(out, "tokenizer.json").toPath())
                install(out, dir, move = true)
            } finally {
                scratch.deleteRecursively()
            }
            if (verify(dir, onProgress, cancel).isNotEmpty()) {
                delete(dir)
                throw IOException("prepare-assets.py's model.safetensors does not match its convert.json SHA-256")
            }
        }
    }

    /** Missing required files, or model.safetensors against convert.json's SHA-256. */
    override fun verify(dir: File, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck): List<String> {
        val missing = REQUIRED.filter { !File(dir, it).isFile }
        if (missing.isNotEmpty()) return missing
        val want = runCatching {
            Json.parseToJsonElement(File(dir, "convert.json").readText()).jsonObject["model.safetensors_sha256"]!!.jsonPrimitive.content
        }.getOrNull() ?: return listOf("convert.json")
        val model = File(dir, "model.safetensors")
        val total = model.length()
        val got = FileModelStore.sha256(model, cancel) { done -> onProgress("model.safetensors", done, total) }
        if (cancel.cancelled()) throw DownloadCancelled()
        return if (got == want) emptyList() else listOf("model.safetensors")
    }

    /** The model's files only; the folder too when nothing else is left. */
    override fun delete(dir: File) {
        for (f in FILES) File(dir, f).delete()
        File(dir, ".prepare").deleteRecursively()
        dir.delete()
    }

    private fun install(from: File, to: File, move: Boolean) {
        for (name in FILES) {
            val src = File(from, name)
            if (!src.isFile) continue
            val dst = File(to, name).toPath()
            Files.deleteIfExists(dst)
            when {
                move -> Files.move(src.toPath(), dst, StandardCopyOption.REPLACE_EXISTING)
                else -> try {
                    Files.createLink(dst, src.toPath())
                } catch (e: Exception) {
                    Files.copy(src.toPath(), dst, StandardCopyOption.REPLACE_EXISTING)
                }
            }
        }
    }

    private fun runScript(scratch: File, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck) {
        val s = script ?: defaultScript() ?: throw IOException("prepare-assets.py not found: set VAI_APP_SAM3_IMPORT to a converted folder")
        if (!s.isFile) throw IOException("prepare-assets.py not found at $s")
        scratch.mkdirs()
        val proc = ProcessBuilder(python, s.path, "--variant", "sam3.1", "--data", scratch.path)
            .redirectErrorStream(true).start()
        val tail = ArrayDeque<String>()
        val reader = Thread {
            proc.inputStream.bufferedReader().forEachLine { line ->
                synchronized(tail) { tail.addLast(line); if (tail.size > 8) tail.removeFirst() }
                onProgress(line.take(120), 0, 0)
            }
        }.apply { isDaemon = true; start() }
        while (proc.isAlive) {
            if (cancel.cancelled()) {
                proc.destroyForcibly()
                throw DownloadCancelled()
            }
            Thread.sleep(100)
        }
        reader.join(2000)
        if (proc.exitValue() != 0) {
            val last = synchronized(tail) { tail.joinToString("\n") }
            throw IOException("prepare-assets.py exited ${proc.exitValue()} ($python; it needs torch, safetensors and huggingface_hub, and a login that accepted the SAM License):\n$last")
        }
    }

    companion object {
        val REQUIRED = listOf("model.safetensors", "tokenizer.json", "config.json", "convert.json")
        val FILES = REQUIRED + listOf(
            "LICENSE", "merges.txt", "processor_config.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.json",
        )

        /** <vAi>/models/experimental/sam3/prepare-assets.py of the tree the native library was built from. */
        fun defaultScript(): File? = runCatching {
            System.getProperty("vai.root")?.let { return File(it, "models/experimental/sam3/prepare-assets.py") }
            if (!VaiNative.available) return null
            val data = Json.parseToJsonElement(VaiNative.buildInfo()).jsonObject["vaiDataDir"]!!.jsonPrimitive.content
            File(File(data).parentFile, "models/experimental/sam3/prepare-assets.py")
        }.getOrNull()
    }
}
