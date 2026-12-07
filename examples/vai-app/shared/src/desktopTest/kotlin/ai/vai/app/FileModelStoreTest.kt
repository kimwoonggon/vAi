/*=============================================================================
  Written by   (contributor)
  Test         The downloader against a local HTTP server (com.sun.net.
               httpserver): fresh download, a redirect (as Hugging Face sends
               to its CDN), resume with Range from a .part, SHA-256 mismatch
               rejected and removed, cancel keeping the .part, verify, delete.
=============================================================================*/

package ai.vai.app

import ai.vai.app.model.CancelCheck
import ai.vai.app.model.DownloadCancelled
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.Licence
import ai.vai.app.model.ModelFile
import ai.vai.app.model.ModelSpec
import ai.vai.app.model.Task
import com.sun.net.httpserver.HttpServer
import java.io.File
import java.io.IOException
import java.net.InetSocketAddress
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicInteger
import kotlin.random.Random
import kotlin.test.AfterTest
import kotlin.test.BeforeTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class FileModelStoreTest {
    private val weights = Random(1).nextBytes(3_000_000)
    private val tokenizer = "{\"model\": \"test\"}".toByteArray()
    private lateinit var server: HttpServer
    private lateinit var root: File
    private val rangeRequests = AtomicInteger()
    private var corrupt = false

    private fun sha(b: ByteArray) = MessageDigest.getInstance("SHA-256").digest(b).joinToString("") { "%02x".format(it) }

    private val spec get() = ModelSpec(
        id = "test-model", task = Task.LLM, displayName = "Test", repo = "local/test", revision = "0".repeat(40),
        files = listOf(ModelFile("model.safetensors", weights.size.toLong(), sha(weights)),
            ModelFile("tokenizer.json", tokenizer.size.toLong(), sha(tokenizer))),
        licence = Licence("MIT", "https://opensource.org/license/mit", true), vaiSource = "-", params = 1,
        kvBytesPerToken = 1, defaultContext = 16,
    )

    @BeforeTest
    fun start() {
        root = Files.createTempDirectory("vai-store").toFile()
        server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.createContext("/redirect/") { ex ->
            ex.responseHeaders.add("Location", "/files/" + ex.requestURI.path.substringAfter("/redirect/"))
            ex.sendResponseHeaders(302, -1); ex.close()
        }
        server.createContext("/files/") { ex ->
            val name = ex.requestURI.path.substringAfterLast('/')
            var body = if (name == "model.safetensors") weights else tokenizer
            if (corrupt) body = body.copyOf().also { it[it.size / 2] = (it[it.size / 2] + 1).toByte() }
            val range = ex.requestHeaders.getFirst("Range")
            if (range != null) {
                rangeRequests.incrementAndGet()
                val from = range.removePrefix("bytes=").substringBefore('-').toInt()
                val part = body.copyOfRange(from, body.size)
                ex.responseHeaders.add("Content-Range", "bytes $from-${body.size - 1}/${body.size}")
                ex.sendResponseHeaders(206, part.size.toLong()); ex.responseBody.write(part)
            } else {
                ex.sendResponseHeaders(200, body.size.toLong()); ex.responseBody.write(body)
            }
            ex.close()
        }
        server.start()
    }

    @AfterTest
    fun stop() {
        server.stop(0)
        root.deleteRecursively()
    }

    private fun store() = FileModelStore(root) { _, f -> "http://127.0.0.1:${server.address.port}/redirect/${f.name}" }

    @Test
    fun downloadsFollowsRedirectAndVerifies() {
        val s = store()
        assertFalse(s.state(spec).complete)
        var last = 0L
        s.download(spec, { _, done, total -> assertTrue(done <= total); last = done }, CancelCheck { false })
        assertEquals(spec.downloadBytes, last)
        assertTrue(s.state(spec).complete)
        assertContentEquals(weights, File(root, "test-model/model.safetensors").readBytes())
        assertEquals(emptyList(), s.verify(spec, { _, _, _ -> }, CancelCheck { false }))
    }

    @Test
    fun resumesFromAPartialFile() {
        val dir = File(root, "test-model").apply { mkdirs() }
        File(dir, "model.safetensors.part").writeBytes(weights.copyOfRange(0, 1_000_000))
        store().download(spec, { _, _, _ -> }, CancelCheck { false })
        assertEquals(1, rangeRequests.get(), "the weights resumed with a Range request")
        assertContentEquals(weights, File(dir, "model.safetensors").readBytes())
        assertFalse(File(dir, "model.safetensors.part").exists())
    }

    @Test
    fun rejectsWrongBytes() {
        corrupt = true
        val e = assertFailsWith<IOException> { store().download(spec, { _, _, _ -> }, CancelCheck { false }) }
        assertTrue(e.message!!.contains("SHA-256"))
        assertFalse(File(root, "test-model/model.safetensors").exists())
        assertFalse(File(root, "test-model/model.safetensors.part").exists(), "a bad download is not kept")
    }

    @Test
    fun cancelKeepsThePartAndVerifyFindsTampering() {
        val s = store()
        var calls = 0
        assertFailsWith<DownloadCancelled> { s.download(spec, { _, _, _ -> }, CancelCheck { ++calls > 3 }) }
        val part = File(root, "test-model/model.safetensors.part")
        assertTrue(part.exists() && part.length() in 1 until weights.size)
        assertTrue(s.state(spec).bytesPresent > 0)
        s.download(spec, { _, _, _ -> }, CancelCheck { false })
        assertTrue(s.state(spec).complete)
        // tamper with one byte: same size, so "complete", but verify catches it
        val f = File(root, "test-model/model.safetensors")
        val b = f.readBytes(); b[10] = (b[10] + 1).toByte(); f.writeBytes(b)
        assertTrue(s.state(spec).complete)
        assertEquals(listOf("model.safetensors"), s.verify(spec, { _, _, _ -> }, CancelCheck { false }))
        // a re-download replaces the tampered file
        s.download(spec, { _, _, _ -> }, CancelCheck { false })
        assertContentEquals(weights, f.readBytes())
    }

    @Test
    fun deleteRemovesOnlyTheCatalogsFiles() {
        val s = store()
        s.download(spec, { _, _, _ -> }, CancelCheck { false })
        val other = File(root, "test-model/notes.txt").apply { writeText("mine") }
        s.delete(spec)
        assertFalse(File(root, "test-model/model.safetensors").exists())
        assertTrue(other.exists(), "files the catalog does not list are left alone")
        assertEquals(0, s.state(spec).bytesPresent)
    }
}
