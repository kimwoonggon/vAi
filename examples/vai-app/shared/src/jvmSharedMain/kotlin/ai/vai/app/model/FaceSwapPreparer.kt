/*=============================================================================
  Written by   (contributor)
  Models       The face swap's install. Its official checkpoints are a PyTorch
               zip (SimSwap's latest_net_G.pth), a pickled module
               (arcface_checkpoint.tar) and an ONNX graph inside insightface's
               antelopev2.zip; models/experimental/faceswap/convert-checkpoint.py
               turns them into three safetensors, bit for bit, so their SHA-256
               is fixed and pinned here. Like SAM 3.1 it is a setup step, not a
               download:
                 import   VAI_APP_FACESWAP_IMPORT (or -Dvai.faceswap.import), or
                          else <vAi>/data/ckpts/faceswap of the tree the native
                          library was built from: the folder convert-checkpoint.py
                          wrote. Each file is checked by its SHA-256, then
                          hard-linked in (copied across volumes)
                 Android  the app's external files/import/faceswap, where adb
                          push puts the same folder; checked and copied
               Licences: SimSwap CC BY-NC 4.0, insightface's models non-commercial
               research only. Weights are never bundled or uploaded.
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

/** An install made on this machine instead of a download (SAM 3.1, the face swap). */
interface Preparer {
    fun state(dir: File): InstallState
    fun prepare(dir: File, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck)
    fun verify(dir: File, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck): List<String>
    fun delete(dir: File)
}

class FaceSwapPreparer(
    private val importFrom: File? = (System.getProperty("vai.faceswap.import") ?: System.getenv("VAI_APP_FACESWAP_IMPORT"))
        ?.takeIf { it.isNotBlank() }?.let(::File),
    /** Android: the folder looked at when Prepare is pressed. */
    private val importDir: (() -> File?)? = null,
    /** Desktop: where convert-checkpoint.py writes in the vAi tree (null: none). */
    private val treeDefault: () -> File? = ::defaultTreeFolder,
) : Preparer {
    override fun state(dir: File): InstallState {
        var bytes = 0L
        var complete = true
        for (f in FILES) {
            val t = File(dir, f.name)
            if (t.isFile) bytes += t.length()
            if (!(t.isFile && t.length() == f.size)) complete = false
        }
        return InstallState(bytesPresent = bytes, complete = complete, dir = dir.path)
    }

    private fun source(): File? {
        importFrom?.let { return it }
        importDir?.let { return it.invoke() }
        return treeDefault()
    }

    override fun prepare(dir: File, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck) {
        val from = source()
        if (from == null || FILES.any { !File(from, it.name).isFile }) {
            throw IOException(
                "No converted face swap folder at ${from ?: "(none)"}: run models/experimental/faceswap/" +
                    "convert-checkpoint.py on a computer" +
                    (if (importDir != null) ", then put its data/ckpts/faceswap folder there (adb push), and Prepare again." else
                        " (or set VAI_APP_FACESWAP_IMPORT to the folder it wrote)."),
            )
        }
        val bad = verify(from, onProgress, cancel)
        if (bad.isNotEmpty()) throw IOException("$from: ${bad.joinToString()} do not match the pinned SHA-256 (convert-checkpoint.py output)")
        for (f in FILES) {
            if (cancel.cancelled()) throw DownloadCancelled()
            val src = File(from, f.name).toPath()
            val dst = File(dir, f.name).apply { parentFile.mkdirs() }.toPath()
            Files.deleteIfExists(dst)
            try {
                Files.createLink(dst, src)
            } catch (e: Exception) {
                Files.copy(src, dst, StandardCopyOption.REPLACE_EXISTING)
            }
        }
        val installed = verify(dir, onProgress, cancel)
        if (installed.isNotEmpty()) {
            delete(dir)
            throw IOException("the copied ${installed.joinToString()} do not match the pinned SHA-256")
        }
    }

    override fun verify(dir: File, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck): List<String> {
        val total = FILES.sumOf { it.size }
        var before = 0L
        val bad = mutableListOf<String>()
        for (f in FILES) {
            val file = File(dir, f.name)
            if (!file.isFile || file.length() != f.size) { bad += f.name; before += f.size; continue }
            val got = FileModelStore.sha256(file, cancel) { done -> onProgress(f.name, before + done, total) }
            if (cancel.cancelled()) throw DownloadCancelled()
            if (got != f.sha256) bad += f.name
            before += f.size
        }
        return bad
    }

    override fun delete(dir: File) {
        for (f in FILES) File(dir, f.name).delete()
        for (sub in listOf("insightface/scrfd", "insightface", "simswap/netarc", "simswap/generator", "simswap")) File(dir, sub).delete()
        dir.delete()
    }

    companion object {
        /** convert-checkpoint.py's output, relative to the model folder (faceswap.h's FaceSwapper root). */
        val FILES = listOf(
            ModelFile("insightface/scrfd/model.safetensors", 16_913_532L, "791da73f639f93a1f7e8661586785525adab7e77b6fc6233b1c909d8ddd1125b"),
            ModelFile("simswap/netarc/model.safetensors", 209_039_876L, "e4534328be53407fd966e3a0065f8157794210e7d9409accebaaff7024bc1028"),
            ModelFile("simswap/generator/model.safetensors", 220_229_612L, "81bc9258b404132fd92aea9933e63fbc2c5172cb902dfb42da3d5114284eaeee"),
        )

        /** <vAi>/data/ckpts/faceswap of the tree the native library was built from. */
        fun defaultTreeFolder(): File? = runCatching {
            System.getProperty("vai.root")?.let { return File(it, "data/ckpts/faceswap") }
            if (!VaiNative.available) return null
            val data = Json.parseToJsonElement(VaiNative.buildInfo()).jsonObject["vaiDataDir"]!!.jsonPrimitive.content
            File(data, "ckpts/faceswap")
        }.getOrNull()
    }
}
