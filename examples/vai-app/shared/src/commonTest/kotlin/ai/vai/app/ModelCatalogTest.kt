/*=============================================================================
  Written by   (contributor)
  Test         The catalog: pinned revisions and hashes look right, every tab
               has a model, licences are filled in, and the FP16 memory budget
               against a 12 GB phone (and the 4.5 GB conservative safe line) is what the phone plan says.
=============================================================================*/

package ai.vai.app

import ai.vai.app.model.MemoryBudget
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.Task
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ModelCatalogTest {
    private val hex40 = Regex("[0-9a-f]{40}")
    private val hex64 = Regex("[0-9a-f]{64}")

    @Test
    fun downloadableModelsArePinned() {
        assertTrue(hex40.matches(ModelCatalog.sam3.revision), "sam3 revision")   // prepare-assets.py's pin
        for (m in ModelCatalog.all.filter { it.files.isNotEmpty() }) {
            assertTrue(hex40.matches(m.revision), "${m.id} revision ${m.revision}")
            val names = m.files.map { it.name } + listOfNotNull(m.converted?.name)
            assertTrue(names.any { it.endsWith(".safetensors") }, "${m.id} has no weights")
            // A tokenizer.json, or (Qwen3-ASR) the BPE vocab and merges it is built from; a VAD has none.
            if (m.task != Task.ASR || m.id == ModelCatalog.qwen3asr_06b.id)
                assertTrue("tokenizer.json" in names || ("vocab.json" in names && "merges.txt" in names), "${m.id} has no tokenizer")
            for (f in m.files + listOfNotNull(m.converted)) {
                assertTrue(hex64.matches(f.sha256), "${m.id}/${f.name} sha ${f.sha256}")
                assertTrue(f.size > 0)
            }
            // Hugging Face at the revision, or a raw GitHub URL at the same pinned commit.
            val url = m.url(m.files[0])
            assertTrue(url.startsWith("https://huggingface.co/${m.repo}/resolve/${m.revision}/") ||
                url.startsWith("https://raw.githubusercontent.com/${m.repo}/${m.revision}/"), url)
        }
    }

    @Test
    fun idsAreUniqueAndEveryTabHasAModel() {
        assertEquals(ModelCatalog.all.size, ModelCatalog.all.map { it.id }.toSet().size)
        for (t in Task.entries) assertTrue(ModelCatalog.forTask(t).isNotEmpty(), "no model for $t")
        assertTrue(ModelCatalog.forTask(Task.VLM).all { it.acceptsImages && it.maxImagesPerTurn >= 1 })
        assertTrue(ModelCatalog.forTask(Task.LLM).none { it.acceptsImages })
    }

    @Test
    fun licencesAreListedAndGatedOriginalsNoted() {
        for (m in ModelCatalog.all) {
            assertTrue(m.licence.name.isNotBlank() && m.licence.url.startsWith("https://"), m.id)
            // The face swap is the one exception: non-commercial (SimSwap CC BY-NC, insightface research
            // only), an internal demo asked for as such, and marked so on its card.
            if (m.id == ModelCatalog.faceswap.id) continue
            assertTrue(m.licence.acceptedByTeam, "${m.id}: licence not accepted by the team rules")
        }
        val fs = ModelCatalog.faceswap
        assertTrue(!fs.licence.acceptedByTeam && "non-commercial" in fs.licence.name && "internal demo" in fs.licence.note)
        assertTrue(fs.files.isEmpty() && fs.installStep!!.contains("convert-checkpoint.py"))
        assertEquals("google/gemma-3-1b-it", ModelCatalog.gemma3_1b.gatedOriginal)
        assertEquals("meta-llama/Llama-3.2-1B-Instruct", ModelCatalog.llama3_1b.gatedOriginal)
        assertEquals(null, ModelCatalog.qwen3vl_2b.gatedOriginal)
        assertEquals("Apache-2.0", ModelCatalog.qwen3vl_2b.licence.name)
        // Vision is SAM 3.1, gated, installed by the port's prepare step (conversion), not a file list.
        val sam = ModelCatalog.sam3
        assertEquals("SAM 3.1", sam.displayName)
        assertEquals("facebook/sam3.1", sam.gatedOriginal)
        assertTrue(sam.licence.name.startsWith("SAM License") && "gated" in sam.licence.name)
        assertTrue(sam.files.isEmpty() && sam.installStep!!.contains("prepare-assets.py"))
        assertTrue(sam.installable && sam.pendingReason == null)
        assertTrue(ModelCatalog.all.all { it.installable })
    }

    @Test
    fun fp16BudgetsAgainstA12GbPhone() {
        val phoneHalf = 6L shl 30   // an app should stay well under half of 12 GB
        for (m in ModelCatalog.all) assertTrue(MemoryBudget.total(m, true) < phoneHalf, "${m.id}: ${MemoryBudget.total(m, true)}")
        // Under the 4.5 GB conservative line:
        val safe = ModelCatalog.all.filter { MemoryBudget.fitsPhone(it) }.map { it.id }.toSet()
        assertEquals(setOf("gemma3-1b", "llama3-1b", "smolvlm2-500m", "smolvlm2-256m", "lfm2vl-450m", "sam3", "faceswap", "qwen3asr-0.6b", "silero-vad"), safe)
        // Qwen3-VL 2B is over it in FP16 (about 4.9 GiB with its 4096 context for four images),
        // so the phone defaults to SmolVLM2 500M there.
        assertTrue(MemoryBudget.total(ModelCatalog.qwen3vl_2b, true) in (4_900L shl 20)..(5_100L shl 20))
        assertEquals("smolvlm2-500m", ModelCatalog.forTask(Task.VLM).first().id)
        // FP32 doubles the weights: never the phone's default.
        assertTrue(MemoryBudget.weights(ModelCatalog.gemma3_1b, false) == 2 * MemoryBudget.weights(ModelCatalog.gemma3_1b, true))
    }
}
