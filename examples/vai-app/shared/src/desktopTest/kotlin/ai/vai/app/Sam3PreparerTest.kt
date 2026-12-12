/*=============================================================================
  Written by   (contributor)
  Test         Sam3Preparer: SAM 3.1's install without a file list.
                 import    a folder prepare-assets.py already made: its
                           model.safetensors checked against its convert.json
                           (SHA-256) before anything is linked in
                 prepare   runs prepare-assets.py (here a stand-in shell script
                           through /bin/sh, same arguments) into a scratch
                           folder, then moves the result in
                 delete    only the files it knows; the folder only when empty
               FileModelStore routes the sam3 entry to it.
=============================================================================*/

package ai.vai.app

import ai.vai.app.model.CancelCheck
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.Sam3Preparer
import java.io.File
import java.io.IOException
import java.nio.file.Files
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class Sam3PreparerTest {
    private val never = CancelCheck { false }
    private fun tmp(): File = Files.createTempDirectory("vai-sam3-prep").toFile()

    /** A converted folder in miniature: a fake model.safetensors and its convert.json. */
    private fun converted(dir: File, sha: String? = null): File {
        dir.mkdirs()
        val model = File(dir, "model.safetensors").apply { writeBytes(ByteArray(4096) { (it * 7).toByte() }) }
        File(dir, "tokenizer.json").writeText("{}")
        File(dir, "config.json").writeText("{}")
        File(dir, "LICENSE").writeText("SAM License")
        File(dir, "notes.txt").writeText("not one of the model's files")
        val digest = sha ?: FileModelStore.sha256(model)
        File(dir, "convert.json").writeText("""{"source": "sam3.1_multiplex.pt", "model.safetensors_sha256": "$digest"}""")
        return dir
    }

    @Test
    fun importChecksThenLinksTheModelFiles() {
        val src = converted(File(tmp(), "facebook-sam3.1"))
        val dst = File(tmp(), "sam3")
        val p = Sam3Preparer(importFrom = src)
        assertFalse(p.state(dst).complete)
        val seen = mutableListOf<String>()
        p.prepare(dst, { f, _, _ -> seen += f }, never)
        val s = p.state(dst)
        assertTrue(s.complete)
        assertTrue(s.bytesPresent >= 4096)
        assertTrue(File(dst, "LICENSE").isFile)
        assertFalse(File(dst, "notes.txt").exists(), "only the model's files")
        assertTrue("model.safetensors" in seen)
        assertEquals(emptyList(), p.verify(dst, { _, _, _ -> }, never))
        // The source stays: the app's copy is a link (or a copy), never a move.
        assertTrue(File(src, "model.safetensors").isFile)
    }

    @Test
    fun importRefusesAFolderWhoseHashDoesNotMatch() {
        val src = converted(File(tmp(), "bad"), sha = "0".repeat(64))
        val dst = File(tmp(), "sam3")
        val e = assertFailsWith<IOException> { Sam3Preparer(importFrom = src).prepare(dst, { _, _, _ -> }, never) }
        assertTrue("SHA-256" in e.message!!)
        assertFalse(File(dst, "model.safetensors").exists())
    }

    @Test
    fun prepareRunsTheScriptAndMovesItsOutput() {
        val work = tmp()
        // Stands in for prepare-assets.py: same arguments, same output layout.
        val script = File(work, "prepare-assets.sh").apply {
            writeText(
                """
                [ "${'$'}1" = "--variant" ] && [ "${'$'}2" = "sam3.1" ] && [ "${'$'}3" = "--data" ] || exit 3
                out="${'$'}4/ckpts/sam3/facebook-sam3.1"; mkdir -p "${'$'}out" "${'$'}4/tokenizers/sam3"
                printf 'weights' > "${'$'}out/model.safetensors"
                echo '{}' > "${'$'}out/config.json"
                echo '{}' > "${'$'}4/tokenizers/sam3/tokenizer.json"
                sha=${'$'}(shasum -a 256 "${'$'}out/model.safetensors" | cut -d' ' -f1)
                echo "{\"model.safetensors_sha256\": \"${'$'}sha\"}" > "${'$'}out/convert.json"
                echo "converted"
                """.trimIndent(),
            )
        }
        val dst = File(work, "models/sam3")
        val lines = mutableListOf<String>()
        Sam3Preparer(python = "/bin/sh", script = script, importFrom = null).prepare(dst, { f, _, _ -> lines += f }, never)
        assertTrue(Sam3Preparer(importFrom = null).state(dst).complete)
        assertTrue(File(dst, "tokenizer.json").isFile, "the tokenizer comes from tokenizers/sam3")
        assertFalse(File(dst, ".prepare").exists(), "the scratch folder is gone")
        assertTrue(lines.any { "converted" in it })
    }

    @Test
    fun aFailingScriptIsReported() {
        val work = tmp()
        val script = File(work, "fail.sh").apply { writeText("echo 'needs torch' ; exit 2") }
        val e = assertFailsWith<IOException> {
            Sam3Preparer(python = "/bin/sh", script = script, importFrom = null).prepare(File(work, "sam3"), { _, _, _ -> }, never)
        }
        assertTrue("needs torch" in e.message!!, e.message)
    }

    @Test
    fun deleteRemovesOnlyTheModelFiles() {
        val dst = File(tmp(), "sam3")
        Sam3Preparer(importFrom = converted(File(tmp(), "c"))).prepare(dst, { _, _, _ -> }, never)
        File(dst, "mine.txt").writeText("user's")
        Sam3Preparer(importFrom = null).delete(dst)
        assertFalse(File(dst, "model.safetensors").exists())
        assertTrue(File(dst, "mine.txt").isFile)
    }

    @Test
    fun theStoreRoutesSam3ToThePreparer() {
        val root = tmp()
        val store = FileModelStore(root, sam3 = Sam3Preparer(importFrom = converted(File(tmp(), "c"))))
        val sam = ModelCatalog.sam3
        assertFalse(store.state(sam).complete)
        store.download(sam, { _, _, _ -> }, never)
        assertTrue(store.state(sam).complete)
        assertEquals(emptyList(), store.verify(sam, { _, _, _ -> }, never))
        store.delete(sam)
        assertFalse(File(root, "sam3").exists())
    }
}
