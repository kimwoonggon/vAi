/*=============================================================================
  Written by   (contributor)
  Test         The Face swap tab's view-model on a fake backend: nothing runs
               before consent; references keep their identity on disk and come
               back at the next start; photos without a face are skipped; the
               photo's faces are found once, small ones left off, toggled by a
               tap; a swap sends the selected reference's identity and only the
               faces that are on; removing a reference can be undone; auto-run
               swaps on select; a result can be cleared and brought back.
=============================================================================*/

package ai.vai.app

import ai.vai.app.faceswap.FaceSwapViewModel
import ai.vai.app.model.MemoryPrefs
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.launch
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertSame
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class FaceSwapViewModelTest {
    // Photos told apart by width: two references, one without a face, a group photo of three
    // faces (one too small to swap) and one with no face.
    private val inputs = mapOf(
        "/in/alice.png" to MemoryVisionIo.gradient(300, 200),
        "/in/bob.png" to MemoryVisionIo.gradient(310, 200),
        "/in/empty.png" to MemoryVisionIo.gradient(320, 200),
        "/in/group.png" to MemoryVisionIo.gradient(800, 600),
        "/in/nobody.png" to MemoryVisionIo.gradient(640, 480),
    )
    private val group = listOf(fakeFace(100f, 100f, 120f), fakeFace(400f, 120f, 100f), fakeFace(700f, 500f, 30f))

    private fun backend() = FakeFaceSwapBackend(facesByWidth = mapOf(800 to group), faceless = setOf(320))

    private var ids = 0
    private fun TestScope.vm(b: FakeFaceSwapBackend, io: MemoryFaceSwapIo, prefs: MemoryPrefs = MemoryPrefs()): FaceSwapViewModel {
        val d = StandardTestDispatcher(testScheduler)
        return FaceSwapViewModel(b, io, this, d, d, "/refs", prefs, clock = { 1000L + ids }, newId = { "r${ids++}" })
    }

    private fun MemoryPrefs.consented() = apply { put(FaceSwapViewModel.KEY_CONSENT, "1"); put(FaceSwapViewModel.KEY_AUTO, "0") }

    @Test
    fun nothingRunsBeforeConsent() = runTest {
        val b = backend()
        val v = vm(b, MemoryFaceSwapIo(inputs))
        advanceUntilIdle()
        assertFalse(v.consented)
        assertNull(v.addReferences(listOf("/in/alice.png")))
        assertNull(v.openPhoto("/in/group.png"))
        assertEquals("consent", v.blocker)
        assertEquals(0, b.loads)
        v.acceptConsent()
        assertTrue(v.consented)
        assertEquals("noReference", v.blocker)
    }

    @Test
    fun referencesKeepTheirIdentityAndComeBack() = runTest {
        val b = backend()
        val io = MemoryFaceSwapIo(inputs)
        val prefs = MemoryPrefs().consented()
        val v = vm(b, io, prefs)
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png", "/in/empty.png", "/in/bob.png"))
        advanceUntilIdle()
        assertEquals(listOf("alice", "bob"), v.references.map { it.name })
        assertEquals("refsSkipped", v.notice?.kind)
        assertEquals("1", v.notice?.arg)
        assertEquals(1, b.loads, "loaded once, on demand")
        assertEquals(3, b.identities)
        assertEquals("r1", v.selectedId, "the last added is selected")
        assertEquals(310f, v.selected!!.identity.latent[0])

        // A new start reads them back (identity included) without running netArc again.
        val b2 = backend()
        val again = vm(b2, io, prefs)
        advanceUntilIdle()
        assertEquals(listOf("alice", "bob"), again.references.map { it.name })
        assertEquals("r1", again.selectedId)
        assertContentEquals(v.references[0].identity.latent, again.references[0].identity.latent)
        assertContentEquals(v.references[1].identity.face.kps, again.references[1].identity.face.kps)
        assertEquals(0, b2.identities)
        assertEquals(0, b2.loads)
    }

    @Test
    fun swapUsesTheSelectedIdentityAndTheFacesThatAreOn() = runTest {
        val b = backend()
        val v = vm(b, MemoryFaceSwapIo(inputs), MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png", "/in/bob.png")); advanceUntilIdle()
        v.openPhoto("/in/group.png"); advanceUntilIdle()
        assertEquals(3, v.faces.size)
        assertEquals(setOf(0, 1), v.enabled, "the 12 px-eyed face is left off")
        assertEquals(1, b.detects)

        v.toggleFace(2)
        assertEquals("faceSmall", v.notice?.kind)
        assertEquals(setOf(0, 1), v.enabled)
        v.toggleFace(1)
        assertEquals(setOf(0), v.enabled)

        v.select("r0")
        assertTrue(v.canSwap)
        v.swap(); advanceUntilIdle()
        val (latent, faces) = b.swaps.single()
        assertEquals(300f, latent[0], "alice's identity")
        assertEquals(listOf(group[0]), faces)
        assertNotNull(v.result)
        assertEquals("alice", v.resultRef)
        assertEquals(1, v.stats!!.swapped)
        assertEquals(1, b.detects, "the swap does not detect again")
    }

    @Test
    fun aPhotoWithoutFacesSaysSo() = runTest {
        val v = vm(backend(), MemoryFaceSwapIo(inputs), MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png")); advanceUntilIdle()
        v.openPhoto("/in/nobody.png"); advanceUntilIdle()
        assertEquals("noFaces", v.blocker)
        assertEquals("noFaces", v.notice?.kind)
        assertFalse(v.canSwap)
        assertNull(v.swap())
    }

    @Test
    fun autoRunSwapsWhenAReferenceIsSelected() = runTest {
        val b = backend()
        val prefs = MemoryPrefs().consented()
        val v = vm(b, MemoryFaceSwapIo(inputs), prefs)
        advanceUntilIdle()
        v.changeAutoRun(true)
        v.addReferences(listOf("/in/alice.png", "/in/bob.png")); advanceUntilIdle()
        v.openPhoto("/in/group.png"); advanceUntilIdle()
        assertEquals(1, b.swaps.size, "opening the photo swapped with the selected reference (bob)")
        assertEquals(310f, b.swaps[0].first[0])
        v.select("r0"); advanceUntilIdle()
        assertEquals(2, b.swaps.size)
        assertEquals(300f, b.swaps[1].first[0])
        assertEquals("1", prefs.get(FaceSwapViewModel.KEY_AUTO))
    }

    @Test
    fun removingAReferenceCanBeUndone() = runTest {
        val io = MemoryFaceSwapIo(inputs)
        val v = vm(backend(), io, MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png", "/in/bob.png")); advanceUntilIdle()
        v.removeReference("r0"); advanceUntilIdle()
        assertEquals(listOf("bob"), v.references.map { it.name })
        assertNull(io.readText("/refs/r0/ref.json"))
        assertNotNull(io.readText("/refs/.trash/r0/ref.json"))
        assertEquals("refRemoved", v.notice?.kind)
        v.notice!!.undo!!.invoke(); advanceUntilIdle()
        assertEquals(listOf("alice", "bob"), v.references.map { it.name })
        assertNotNull(io.readText("/refs/r0/ref.json"))

        // Removed for good: the trash is emptied at the next start.
        v.removeReference("r1"); advanceUntilIdle()
        val again = vm(backend(), io, MemoryPrefs().consented())
        advanceUntilIdle()
        assertEquals(listOf("alice"), again.references.map { it.name })
        assertNull(io.readText("/refs/.trash/r1/ref.json"))
    }

    @Test
    fun aResultCanBeClearedAndBroughtBackAndSaved() = runTest {
        val io = MemoryFaceSwapIo(inputs)
        val v = vm(backend(), io, MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png")); advanceUntilIdle()
        v.openPhoto("/in/group.png"); advanceUntilIdle()
        v.swap(); advanceUntilIdle()
        val r = v.result!!
        v.clearResult()
        assertNull(v.result)
        v.notice!!.undo!!.invoke()
        assertEquals(r, v.result)
        var saved: String? = null
        launch { saved = v.saveResult("/out") }
        advanceUntilIdle()
        assertEquals(r, io.written[saved!!])
        assertTrue(saved!!.startsWith("/out/vai-faceswap-"))
    }

    @Test
    fun undoAndRedoStepThroughResults() = runTest {
        val b = backend()
        val v = vm(b, MemoryFaceSwapIo(inputs), MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png", "/in/bob.png")); advanceUntilIdle()
        v.openPhoto("/in/group.png"); advanceUntilIdle()
        assertFalse(v.canUndo, "nothing to undo before a swap")
        v.select("r0"); v.swap(); advanceUntilIdle()
        val alice = v.result!!
        v.select("r1"); v.swap(); advanceUntilIdle()
        val bob = v.result!!
        assertEquals("bob", v.resultRef)

        v.undo()
        assertEquals(alice, v.result); assertEquals("alice", v.resultRef)
        v.undo()
        assertNull(v.result, "back to the photo before the first swap")
        assertFalse(v.canUndo)
        assertTrue(v.canRedo)
        v.redo(); v.redo()
        assertEquals(bob, v.result); assertEquals("bob", v.resultRef)
        assertFalse(v.canRedo)

        // A new swap after an undo drops what could be redone.
        v.undo(); v.swap(); advanceUntilIdle()
        assertFalse(v.canRedo)
        // Clear is one step too.
        v.clearResult()
        assertNull(v.result)
        v.undo()
        assertNotNull(v.result)

        // The same reference on the same faces again is the same picture: no new step.
        // Other faces are a new picture: a new step.
        while (v.canUndo) v.undo()
        v.select("r0"); v.swap(); advanceUntilIdle()
        v.swap(); advanceUntilIdle(); v.swap(); advanceUntilIdle()
        v.undo()
        assertNull(v.result, "three swaps of alice on the same faces are one step")
        v.redo()
        v.toggleFace(0); v.swap(); advanceUntilIdle()
        v.undo()
        assertNotNull(v.result, "alice on fewer faces is a step of its own")

        // At most HISTORY steps back.
        repeat(FaceSwapViewModel.HISTORY + 3) { i -> v.select(if (i % 2 == 0) "r1" else "r0"); v.swap(); advanceUntilIdle() }
        var steps = 0
        while (v.canUndo) { v.undo(); steps++ }
        assertEquals(FaceSwapViewModel.HISTORY, steps)

        // A new photo starts a new history.
        v.openPhoto("/in/group.png"); advanceUntilIdle()
        assertFalse(v.canUndo); assertFalse(v.canRedo)
    }

    @Test
    fun closingThePhotoCanBeUndone() = runTest {
        val v = vm(backend(), MemoryFaceSwapIo(inputs), MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png")); advanceUntilIdle()
        v.openPhoto("/in/group.png"); advanceUntilIdle()
        v.toggleFace(1)
        v.swap(); advanceUntilIdle()
        val r = v.result!!
        v.closePhoto()
        assertNull(v.photo); assertNull(v.result); assertTrue(v.faces.isEmpty())
        assertEquals("noPhoto", v.blocker)
        assertFalse(v.canUndo)
        assertEquals("photoClosed", v.notice?.kind)
        v.notice!!.undo!!.invoke()
        assertNotNull(v.photo)
        assertEquals(r, v.result)
        assertEquals(3, v.faces.size)
        assertEquals(setOf(0), v.enabled, "the faces as they were set")
        assertTrue(v.canUndo, "and its history")
    }

    @Test
    fun failuresShowAndLeaveTheTabUsable() = runTest {
        val b = backend()
        val v = vm(b, MemoryFaceSwapIo(inputs), MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png")); advanceUntilIdle()
        v.openPhoto("/in/group.png"); advanceUntilIdle()
        b.failSwap = "GPU lost"
        v.swap(); advanceUntilIdle()
        assertEquals("GPU lost", v.error)
        assertFalse(v.busy)
        b.failSwap = null
        v.swap(); advanceUntilIdle()
        assertNull(v.error)
        assertNotNull(v.result)
    }

    @Test
    fun notInstalledIsTheReason() = runTest {
        val v = vm(FakeFaceSwapBackend(unavailableReason = "not installed"), MemoryFaceSwapIo(inputs), MemoryPrefs().consented())
        advanceUntilIdle()
        assertEquals("notInstalled", v.blocker)
        assertNull(v.loadModel())
        v.addReferences(listOf("/in/alice.png")); advanceUntilIdle()
        assertEquals("not installed", v.error)
        assertTrue(v.references.isEmpty())
    }

    @Test
    fun swappingRolesTradesThePhotoAndTheReferenceAndBack() = runTest {
        // alice's photo shows one face when it is the photo; group.png three.
        val b = FakeFaceSwapBackend(facesByWidth = mapOf(800 to group, 300 to listOf(fakeFace(90f, 40f, 120f))))
        val io = MemoryFaceSwapIo(inputs)
        val v = vm(b, io, MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png")); advanceUntilIdle()
        val alice = v.selected!!
        assertEquals("/refs/${alice.id}/original.png", alice.original)
        assertEquals(300, io.loadImage(alice.original).width, "the original is kept at full size")
        v.openPhoto("/in/group.png"); advanceUntilIdle()

        v.swapRoles(); advanceUntilIdle()
        assertEquals(alice.original, v.photoPath, "alice's photo is the photo now")
        val groupRef = v.selected!!
        assertEquals("group", groupRef.name, "group.png's face is the identity now")
        assertNotNull(v.result, "swapped at once")
        assertEquals(1, v.faces.size)
        assertEquals(800f, b.swaps.last().first[0], "with group.png's identity")

        // Again: back, without a third reference.
        v.swapRoles(); advanceUntilIdle()
        assertEquals(alice.id, v.selectedId)
        assertEquals(groupRef.original, v.photoPath)
        assertEquals(group.size, v.faces.size)
        assertEquals(300f, b.swaps.last().first[0], "with alice's identity")
        assertEquals(2, v.references.size)

        // The original survives a restart (ref.json says it is there).
        val again = vm(b, io, MemoryPrefs().consented())
        advanceUntilIdle()
        assertEquals(alice.original, again.references.first { it.id == alice.id }.original)
    }

    @Test
    fun swappingRolesNeedsAFaceToBeTheIdentity() = runTest {
        val v = vm(backend(), MemoryFaceSwapIo(inputs + ("/in/wide.png" to MemoryVisionIo.gradient(320, 200))), MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png")); advanceUntilIdle()
        v.openPhoto("/in/empty.png"); advanceUntilIdle()   // 320 wide: no identity in it
        v.swapRoles(); advanceUntilIdle()
        assertEquals("swapNoFace", v.notice?.kind)
        assertEquals("/in/empty.png", v.photoPath, "nothing traded")
        assertEquals(1, v.references.size)
    }

    @Test
    fun everySwapStartsFromTheOriginalPhotoNotTheLastResult() = runTest {
        val b = backend()
        val v = vm(b, MemoryFaceSwapIo(inputs), MemoryPrefs().consented())
        advanceUntilIdle()
        v.addReferences(listOf("/in/alice.png", "/in/bob.png")); advanceUntilIdle()
        v.openPhoto("/in/group.png"); advanceUntilIdle()
        val original = v.photo!!
        v.select("r0"); v.swap(); advanceUntilIdle()
        val first = v.result!!
        v.select("r1"); v.swap(); advanceUntilIdle()
        // bob's swap gets the photo as it was opened, not alice's result.
        assertEquals(2, b.swapInputs.size)
        assertTrue(b.swapInputs.all { it === original })
        assertTrue(b.swapInputs.none { it === first })
        assertSame(original, v.photo, "the original is never replaced by a result")
    }
}
