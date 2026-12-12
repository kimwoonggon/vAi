/*=============================================================================
  Written by   (contributor)
  Test         The app's downloader against Hugging Face itself (-Pvai.download=
               true, tools/run_all.sh --download): the smallest catalog model
               (LFM2.5-VL 450M, ~0.9 GB) into the model store at its pinned
               revision, SHA-256 checked, through the same ModelsViewModel the
               Models tab uses. Present files are re-hashed, not re-fetched.
=============================================================================*/

package ai.vai.app

import ai.vai.app.desktop.DesktopPaths
import ai.vai.app.model.FileModelStore
import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.ModelsViewModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.junit.Assume.assumeTrue
import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class RealDownloadTest {
    @Test
    fun smallestModelFromHuggingFace() {
        assumeTrue("real download off (-Pvai.download=true)", System.getProperty("vai.download") == "true")
        val spec = ModelCatalog.lfm2vl_450m
        val store = FileModelStore(DesktopPaths.models)
        val before = store.state(spec).bytesPresent
        val t0 = System.nanoTime()
        var updates = 0
        runBlocking {
            val vm = ModelsViewModel(store, this, Dispatchers.IO)
            vm.download(spec)!!.also {
                while (it.isActive) { if (vm.transfers[spec.id] != null) updates++; kotlinx.coroutines.delay(200) }
            }.join()
            assertNull(vm.errors[spec.id], "download error")
            assertEquals(true, vm.states[spec.id]?.verified)
        }
        val s = store.state(spec)
        assertTrue(s.complete)
        val seconds = (System.nanoTime() - t0) / 1e9
        File(TestEnv.resultDir, "smoke").mkdirs()
        File(TestEnv.resultDir, "smoke/download-${spec.id}.json").writeText(buildJsonObject {
            put("model", spec.id); put("repo", spec.repo); put("revision", spec.revision)
            put("bytes", spec.downloadBytes); put("alreadyPresentBytes", before); put("seconds", seconds)
            put("progressUpdatesSeen", updates); put("sha256Verified", true)
        }.toString())
    }
}
