/*=============================================================================
  Written by   (contributor)
  Test         The on-device Qwen3-ASR tokenizer.json: from the repo's
               vocab.json, merges.txt and tokenizer_config.json (folder in
               -Pvai.qwenFiles) it has the same content as the one
               transformers saved for the port (-Pvai.qwenTokenizerRef), and
               the catalog's size and SHA-256. Skipped without them.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.QwenTokenizerJson
import ai.vai.app.model.ModelCatalog
import kotlinx.serialization.json.Json
import java.io.File
import java.security.MessageDigest
import kotlin.test.Test
import kotlin.test.assertEquals

class QwenTokenizerJsonTest {
    @Test
    fun sameContentAsTransformersSaves() {
        val dir = System.getProperty("vai.qwenFiles")?.let(::File) ?: return println("-Pvai.qwenFiles not set: skipped")
        val out = QwenTokenizerJson.build(File(dir, "vocab.json").readText(), File(dir, "merges.txt").readText(),
            File(dir, "tokenizer_config.json").readText())
        val bytes = out.encodeToByteArray()
        val sha = MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }
        println("tokenizer.json ${bytes.size} bytes, sha256 $sha")
        System.getProperty("vai.qwenTokenizerRef")?.let { ref ->
            assertEquals(Json.parseToJsonElement(File(ref).readText()), Json.parseToJsonElement(out))
        }
        // A model folder for the real-engine test (AsrNativeTest) gets the app's own file.
        System.getProperty("vai.qwenDir")?.let { File(it, "tokenizer.json").writeBytes(bytes) }
        val c = ModelCatalog.qwen3asr_06b.converted!!
        assertEquals(c.size to c.sha256, bytes.size.toLong() to sha)
    }
}
