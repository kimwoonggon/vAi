/*=============================================================================
  Written by   (contributor)
  Test         The Face swap tab on the real models (libvai_app: SCRFD-10G and
               SimSwap 224, FP16): the install (FaceSwapPreparer imports
               convert-checkpoint.py's folder, checking the pinned SHA-256),
               then the tab's own path: a reference from src.png, team.jpg's
               nine faces, the swap, against faceswap-reference.py's result
               for the same photos (the conformance golden e2e-team, PSNR over
               the pixels the reference changed, the same 40 dB limit as
               verify.h's END TO END). Needs -Pvai.faceswapDir=<vAi>/data/
               ckpts/faceswap (with samples/ and the golden under
               data/verify/conformance/faceswap); skipped otherwise.
=============================================================================*/

package ai.vai.app

import ai.vai.app.engine.VaiNative
import ai.vai.app.faceswap.FaceSwapViewModel
import ai.vai.app.faceswap.JvmFaceSwapIo
import ai.vai.app.faceswap.NativeFaceSwapBackend
import ai.vai.app.model.CancelCheck
import ai.vai.app.model.FaceSwapPreparer
import ai.vai.app.model.MemoryPrefs
import ai.vai.app.vision.DesktopVisionIo
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import java.io.File
import kotlin.math.abs
import kotlin.math.log10
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class FaceSwapNativeTest {
    @Test
    fun realModelsThroughTheTab() {
        val root = System.getProperty("vai.faceswapDir")?.let(::File) ?: return println("-Pvai.faceswapDir not set: skipped")
        assertTrue(VaiNative.available, VaiNative.loadError ?: "")
        val samples = File(root, "samples")
        val golden = File(root, "../../verify/conformance/faceswap/e2e-team/swapped.png").toPath().normalize().toFile()
        assertTrue(golden.isFile, "no golden at $golden (conformance.py reference)")

        // The install: an import of the converted folder, every file checked.
        val models = File(TestEnv.resultDir, "faceswap/models").apply { deleteRecursively(); mkdirs() }
        val prep = FaceSwapPreparer(importFrom = root)
        assertTrue(!prep.state(models).complete)
        prep.prepare(models, { _, _, _ -> }, CancelCheck { false })
        assertTrue(prep.state(models).complete)
        assertEquals(emptyList(), prep.verify(models, { _, _, _ -> }, CancelCheck { false }))

        val ui = TestEnv.uiScope("faceswap-ui")
        val engine = TestEnv.workerDispatcher("faceswap-engine")
        val files = TestEnv.workerDispatcher("faceswap-files")
        val refs = File(TestEnv.resultDir, "faceswap/refs").apply { deleteRecursively() }
        val backend = NativeFaceSwapBackend(models.path)
        assertNull(backend.unavailableReason)
        val io = JvmFaceSwapIo(DesktopVisionIo())
        val prefs = MemoryPrefs().apply { put(FaceSwapViewModel.KEY_CONSENT, "1"); put(FaceSwapViewModel.KEY_AUTO, "0") }
        val vm = runBlocking(ui.coroutineContext) { FaceSwapViewModel(backend, io, ui, engine, files, refs.path, prefs) }
        suspend fun idle() { delay(50); while (withContext(ui.coroutineContext) { vm.busy }) delay(20) }
        try {
            runBlocking {
                withTimeout(300_000) {
                    withContext(ui.coroutineContext) { vm.addReferences(listOf(File(samples, "src.png").path)) }
                    idle()
                    withContext(ui.coroutineContext) {
                        assertNull(vm.error)
                        val ref = vm.references.single()
                        val norm = ref.identity.latent.sumOf { (it * it).toDouble() }
                        assertTrue(abs(norm - 1.0) < 1e-3, "identity L2 norm^2 $norm")
                        vm.openPhoto(File(samples, "team.jpg").path)
                    }
                    idle()
                    withContext(ui.coroutineContext) {
                        assertNull(vm.error)
                        assertEquals(9, vm.faces.size, "team.jpg's nine faces")
                        assertEquals(9, vm.enabled.size)
                        vm.swap()
                    }
                    idle()
                    val result = withContext(ui.coroutineContext) { assertNull(vm.error); assertNotNull(vm.result) }
                    val stats = withContext(ui.coroutineContext) { vm.stats!! }
                    assertEquals(9, stats.swapped)

                    // Against faceswap-reference.py on the same photos.
                    val ref = DesktopVisionIo().loadImage(golden.path)
                    val target = DesktopVisionIo().loadImage(File(samples, "team.jpg").path)
                    assertEquals(ref.width, result.width); assertEquals(ref.height, result.height)
                    var se = 0.0; var n = 0L
                    for (i in ref.argb.indices) {
                        val r = ref.argb[i]; val t = target.argb[i]; val o = result.argb[i]
                        val moved = (0..2).any { c -> abs(((r shr (8 * c)) and 255) - ((t shr (8 * c)) and 255)) > 3 }
                        if (!moved) continue
                        for (c in 0..2) { val d = ((o shr (8 * c)) and 255) - ((r shr (8 * c)) and 255); se += d * d }
                        n++
                    }
                    val psnr = 10 * log10(255.0 * 255.0 / (se / (3.0 * n)))
                    println("face swap (FP16, desktop): identity ${vm.references.single().let { backend.lastIdentityMs.toInt() }} ms, " +
                        "detect ${vm.detectMs?.toInt()} ms, align ${stats.alignMs.toInt()} ms, generator ${stats.generatorMs.toInt()} ms, " +
                        "paste ${stats.pasteMs.toInt()} ms, swap ${stats.totalMs.toInt()} ms; PSNR $psnr dB over $n px")
                    assertTrue(n > 40_000 && psnr >= 40.0, "PSNR $psnr dB over $n px (limit 40 dB)")
                    io.writePng(File(TestEnv.resultDir, "faceswap/team-swapped.png").path, result)

                    // A new start reads the reference back without netArc.
                    val again = withContext(ui.coroutineContext) { FaceSwapViewModel(backend, io, ui, engine, files, refs.path, prefs) }
                    delay(500)
                    withContext(ui.coroutineContext) { assertEquals(1, again.references.size) }
                    withContext(ui.coroutineContext) { assertTrue(vm.releaseModel()) }
                }
            }
        } finally {
            backend.close()
        }
    }
}
