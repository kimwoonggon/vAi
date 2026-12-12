/*=============================================================================
  Written by   (contributor)
  ASR          Qwen3-ASR's tokenizer.json, made on the device from the files
               the official repo ships (vocab.json, merges.txt and
               tokenizer_config.json's added tokens): the same content that
               transformers' AutoTokenizer saves (the port's model page), so
               the engine reads the tokenizer the parity checks used. The
               normalizer, pre-tokenizer and decoder are Qwen2's byte-level
               BPE ones, written out here as that file has them.
=============================================================================*/

package ai.vai.app.asr

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonArray
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put

object QwenTokenizerJson {
    private const val SPLIT = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"

    fun build(vocabJson: String, mergesTxt: String, tokenizerConfigJson: String): String {
        val vocab = Json.parseToJsonElement(vocabJson).jsonObject
        val merges = buildJsonArray {
            for (line in mergesTxt.split('\n')) {
                val l = line.removeSuffix("\r")
                if (l.isEmpty() || l.startsWith("#version")) continue
                val parts = l.split(' ')
                require(parts.size == 2) { "merges.txt: bad line '$l'" }
                add(buildJsonArray { add(JsonPrimitive(parts[0])); add(JsonPrimitive(parts[1])) })
            }
        }
        val added = Json.parseToJsonElement(tokenizerConfigJson).jsonObject["added_tokens_decoder"]?.jsonObject
            ?: error("tokenizer_config.json has no added_tokens_decoder")
        val addedTokens = buildJsonArray {
            for ((id, v) in added.entries.sortedBy { it.key.toInt() }) {
                val t = v.jsonObject
                fun flag(k: String): JsonElement = t[k] ?: JsonPrimitive(false)
                add(buildJsonObject {
                    put("id", id.toInt())
                    put("content", t["content"]!!.jsonPrimitive)
                    put("single_word", flag("single_word")); put("lstrip", flag("lstrip")); put("rstrip", flag("rstrip"))
                    put("normalized", flag("normalized")); put("special", flag("special"))
                })
            }
        }
        val root = buildJsonObject {
            put("version", "1.0")
            put("truncation", JsonNull)
            put("padding", JsonNull)
            put("added_tokens", addedTokens)
            put("normalizer", buildJsonObject { put("type", "NFC") })
            put("pre_tokenizer", buildJsonObject {
                put("type", "Sequence")
                put("pretokenizers", buildJsonArray {
                    add(buildJsonObject {
                        put("type", "Split")
                        put("pattern", buildJsonObject { put("Regex", SPLIT) })
                        put("behavior", "Isolated"); put("invert", false)
                    })
                    add(buildJsonObject { put("type", "ByteLevel"); put("add_prefix_space", false); put("trim_offsets", true); put("use_regex", false) })
                })
            })
            put("post_processor", buildJsonObject {
                put("type", "TemplateProcessing")
                put("single", buildJsonArray { add(seq("A", 0)) })
                put("pair", buildJsonArray { add(seq("A", 0)); add(seq("B", 1)) })
                put("special_tokens", JsonObject(emptyMap()))
            })
            put("decoder", buildJsonObject { put("type", "ByteLevel"); put("add_prefix_space", true); put("trim_offsets", true); put("use_regex", true) })
            put("model", buildJsonObject {
                put("type", "BPE"); put("dropout", JsonNull); put("unk_token", JsonNull)
                put("continuing_subword_prefix", ""); put("end_of_word_suffix", "")
                put("fuse_unk", false); put("byte_fallback", false); put("ignore_merges", false)
                put("vocab", vocab)
                put("merges", merges)
            })
        }
        return Json.encodeToString(JsonObject.serializer(), root)
    }

    private fun seq(id: String, typeId: Int) = buildJsonObject { put("Sequence", buildJsonObject { put("id", id); put("type_id", typeId) }) }

}
