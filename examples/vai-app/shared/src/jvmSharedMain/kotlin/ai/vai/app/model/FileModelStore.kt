/*=============================================================================
  Written by   (contributor)
  Models       ModelStore on a folder: <root>/<model id>/<file>. Downloads from
               Hugging Face at the catalog's pinned revision, anonymously (the
               app only lists public repos as downloadable), resumable (HTTP
               Range into <file>.part), and every file is checked by SHA-256
               against the catalog before it takes its final name; a mismatch
               deletes it. A cancel keeps the .part for the next try. Plain
               java.net / java.security, so Android can use it as it is.
               SAM 3.1 and the face swap (no file list) go through their
               Preparer instead (Sam3Preparer, FaceSwapPreparer).
               A spec with a converted file (Silero VAD) downloads its source
               (the official ONNX), makes the converted file from it on the
               device, checks that by its own SHA-256 and drops the source.
=============================================================================*/

package ai.vai.app.model

import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URI
import java.security.MessageDigest

class DownloadCancelled : IOException("cancelled")

class FileModelStore(
    private val root: File,
    /** SAM 3.1 has no file list: its prepare step makes the files (Sam3Preparer). */
    private val sam3: Sam3Preparer = Sam3Preparer(),
    private val faceswap: FaceSwapPreparer = FaceSwapPreparer(),
    private val urlFor: (ModelSpec, ModelFile) -> String = { s, f -> s.url(f) },
) : ModelStore {

    private fun prepared(spec: ModelSpec): Preparer? = when {
        spec.files.isNotEmpty() -> null
        spec.id == ModelCatalog.sam3.id -> sam3
        spec.id == ModelCatalog.faceswap.id -> faceswap
        else -> null
    }

    override fun dir(spec: ModelSpec) = File(root, spec.id).path

    private fun target(spec: ModelSpec, f: ModelFile) = File(File(root, spec.id), f.name)
    private fun part(spec: ModelSpec, f: ModelFile) = File(File(root, spec.id), f.name + ".part")

    /** The on-device conversion for a spec with a converted file: the downloads' folder in, the bytes out. */
    private fun converter(spec: ModelSpec): ((File) -> ByteArray)? = when (spec.id) {
        ModelCatalog.sileroVad.id -> { d -> ai.vai.app.asr.SileroOnnx.toSafetensors(File(d, spec.files[0].name).readBytes()) }
        ModelCatalog.qwen3asr_06b.id -> { d ->
            ai.vai.app.asr.QwenTokenizerJson.build(File(d, "vocab.json").readText(), File(d, "merges.txt").readText(),
                File(d, "tokenizer_config.json").readText()).encodeToByteArray()
        }
        else -> null
    }

    override fun state(spec: ModelSpec): InstallState {
        prepared(spec)?.let { return it.state(File(dir(spec))) }
        spec.converted?.let { c ->
            val t = target(spec, c)
            if (!spec.keepSources && t.isFile && t.length() == c.size) return InstallState(bytesPresent = c.size, complete = true, dir = dir(spec))
        }
        var bytes = 0L
        var complete = spec.files.isNotEmpty()
        for (f in spec.files) {
            val t = target(spec, f)
            val p = part(spec, f)
            when {
                t.isFile && t.length() == f.size -> bytes += f.size
                else -> {
                    complete = false
                    if (t.isFile) bytes += t.length()
                    if (p.isFile) bytes += p.length()
                }
            }
        }
        spec.converted?.let { c -> if (!(target(spec, c).isFile && target(spec, c).length() == c.size)) complete = false }
        return InstallState(bytesPresent = bytes, complete = complete, dir = dir(spec))
    }

    override fun download(spec: ModelSpec, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck) {
        prepared(spec)?.let { return it.prepare(File(dir(spec)), onProgress, cancel) }
        require(spec.files.isNotEmpty()) { "${spec.id} has nothing to download" }
        val dir = File(root, spec.id)
        if (!dir.isDirectory && !dir.mkdirs()) throw IOException("cannot create $dir")
        spec.converted?.let { c ->
            val t = target(spec, c)
            if (!spec.keepSources && t.isFile && t.length() == c.size && sha256(t, cancel) == c.sha256) {
                onProgress(c.name, spec.downloadBytes, spec.downloadBytes); return
            }
            t.delete()
        }
        val total = spec.downloadBytes
        var before = 0L
        for (f in spec.files) {
            val t = target(spec, f)
            if (t.isFile && t.length() == f.size) {
                // Present: still check it, a file of the right size can hold the wrong bytes.
                val got = sha256(t, cancel) { done -> onProgress(f.name, before + done, total) }
                if (got != f.sha256) {
                    t.delete()
                } else {
                    before += f.size
                    onProgress(f.name, before, total)
                    continue
                }
            }
            val p = part(spec, f)
            fetch(urlFor(spec, f), p, f.size, cancel) { done -> onProgress(f.name, before + done, total) }
            val got = sha256(p, cancel) { }
            if (got != f.sha256) {
                p.delete()
                throw IOException("${f.name}: SHA-256 $got is not the catalog's ${f.sha256}")
            }
            if (t.exists()) t.delete()
            if (!p.renameTo(t)) throw IOException("cannot rename $p")
            before += f.size
            onProgress(f.name, before, total)
        }
        spec.converted?.let { c -> convert(spec, c, dir, cancel) }
    }

    private fun convert(spec: ModelSpec, c: ModelFile, dir: File, cancel: CancelCheck) {
        val make = converter(spec) ?: throw IOException("${spec.id}: no converter for ${c.name}")
        if (cancel.cancelled()) throw DownloadCancelled()
        val p = part(spec, c)
        p.writeBytes(make(dir))
        val got = sha256(p, cancel)
        if (got != c.sha256) {
            p.delete()
            throw IOException("${c.name}: converted SHA-256 $got is not the catalog's ${c.sha256}")
        }
        val t = target(spec, c)
        if (t.exists()) t.delete()
        if (!p.renameTo(t)) throw IOException("cannot rename $p")
        if (!spec.keepSources) for (f in spec.files) target(spec, f).delete()   // the source is not needed any more
    }

    override fun verify(spec: ModelSpec, onProgress: (String, Long, Long) -> Unit, cancel: CancelCheck): List<String> {
        prepared(spec)?.let { return it.verify(File(dir(spec)), onProgress, cancel) }
        val bad = ArrayList<String>()
        spec.converted?.let { c ->
            val t = target(spec, c)
            if (!(t.isFile && t.length() == c.size && sha256(t, cancel) { done -> onProgress(c.name, done, c.size) } == c.sha256)) bad.add(c.name)
            if (!spec.keepSources) return bad
        }
        val total = spec.downloadBytes
        var before = 0L
        for (f in spec.files) {
            val t = target(spec, f)
            if (!t.isFile || t.length() != f.size) {
                bad.add(f.name)
            } else if (sha256(t, cancel) { done -> onProgress(f.name, before + done, total) } != f.sha256) {
                bad.add(f.name)
            }
            before += f.size
        }
        return bad
    }

    override fun delete(spec: ModelSpec) {
        prepared(spec)?.let { return it.delete(File(dir(spec))) }
        val dir = File(root, spec.id)
        // Only the catalog's files and their .part: never a whole folder the user may have pointed elsewhere.
        for (f in spec.files + listOfNotNull(spec.converted)) {
            target(spec, f).delete()
            part(spec, f).delete()
        }
        dir.delete()   // only when now empty
    }

    override fun freeBytes(): Long {
        var d: File? = root
        while (d != null && !d.exists()) d = d.parentFile
        return d?.usableSpace ?: -1L
    }

    private fun open(url: String, from: Long): HttpURLConnection {
        var current = url
        repeat(8) {
            val c = URI(current).toURL().openConnection() as HttpURLConnection
            c.instanceFollowRedirects = false
            c.connectTimeout = 20_000
            c.readTimeout = 60_000
            c.setRequestProperty("User-Agent", "vai-app/1.0")
            if (from > 0) c.setRequestProperty("Range", "bytes=$from-")
            val code = c.responseCode
            if (code in 300..399) {
                val loc = c.getHeaderField("Location") ?: throw IOException("redirect without Location from $current")
                current = URI(current).resolve(loc).toString()
                c.disconnect()
                return@repeat
            }
            if (code == 401 || code == 403) throw IOException("HTTP $code: $current needs an account that accepted its terms")
            if (code != 200 && code != 206) throw IOException("HTTP $code from $current")
            return c
        }
        throw IOException("too many redirects from $url")
    }

    private fun fetch(url: String, part: File, size: Long, cancel: CancelCheck, progress: (Long) -> Unit) {
        var have = if (part.isFile) part.length() else 0L
        if (have > size) { part.delete(); have = 0 }
        if (have == size) return
        val c = open(url, have)
        try {
            if (have > 0 && c.responseCode == 200) have = 0   // the server ignored Range: start over
            RandomAccessFile(part, "rw").use { out ->
                out.setLength(have)
                out.seek(have)
                c.inputStream.use { input ->
                    val buf = ByteArray(1 shl 16)
                    var lastReport = 0L
                    while (true) {
                        if (cancel.cancelled()) throw DownloadCancelled()
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        have += n
                        if (have - lastReport >= (4 shl 20) || have == size) {
                            progress(have)
                            lastReport = have
                        }
                    }
                }
            }
        } finally {
            c.disconnect()
        }
        if (have != size) throw IOException("${part.name}: got $have of $size bytes")
        progress(have)
    }

    companion object {
        fun sha256(file: File, cancel: CancelCheck = CancelCheck { false }, progress: (Long) -> Unit = {}): String {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buf = ByteArray(1 shl 20)
                var done = 0L
                var last = 0L
                while (true) {
                    if (cancel.cancelled()) throw DownloadCancelled()
                    val n = input.read(buf)
                    if (n < 0) break
                    digest.update(buf, 0, n)
                    done += n
                    if (done - last >= (64 shl 20)) { progress(done); last = done }
                }
                progress(done)
            }
            return digest.digest().joinToString("") { "%02x".format(it) }
        }
    }
}
