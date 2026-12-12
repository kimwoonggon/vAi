/*=============================================================================
  Written by   (contributor)
  Test         The Models tab's view-model: download with progress to a
               verified state, cancel, SHA-256 mismatch, delete only after
               confirmation, SAM 3.1 through its prepare step; the two
               dropdowns' choice is remembered, VLAs are listed, not offered.
=============================================================================*/

package ai.vai.app

import ai.vai.app.model.ModelCatalog
import ai.vai.app.model.MemoryPrefs
import ai.vai.app.model.ModelsViewModel
import ai.vai.app.model.Task
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class ModelsViewModelTest {
    private val gemma = ModelCatalog.gemma3_1b

    @Test
    fun downloadEndsVerified() = runTest {
        val store = FakeStore()
        val vm = ModelsViewModel(store, this, StandardTestDispatcher(testScheduler))
        vm.refresh(); advanceUntilIdle()
        assertFalse(vm.states.getValue(gemma.id).complete)
        vm.download(gemma); advanceUntilIdle()
        val s = vm.states.getValue(gemma.id)
        assertTrue(s.complete)
        assertEquals(true, s.verified)
        assertFalse(vm.isBusy(gemma))
        assertNull(vm.errors[gemma.id])
    }

    @Test
    fun cancelStopsAndKeepsThePartial() = runTest {
        val store = FakeStore()
        val vm = ModelsViewModel(store, this, StandardTestDispatcher(testScheduler))
        vm.download(gemma)
        vm.cancel(gemma)
        advanceUntilIdle()
        assertTrue(vm.errors.getValue(gemma.id).contains("cancelled"))
        assertFalse(vm.states.getValue(gemma.id).complete)
    }

    @Test
    fun mismatchIsReported() = runTest {
        val store = FakeStore(failSha = setOf(gemma.id))
        val vm = ModelsViewModel(store, this, StandardTestDispatcher(testScheduler))
        vm.download(gemma); advanceUntilIdle()
        assertTrue(vm.errors.getValue(gemma.id).contains("SHA-256"))
        vm.verify(gemma); advanceUntilIdle()
        assertEquals(false, vm.states.getValue(gemma.id).verified)
    }

    @Test
    fun deleteNeedsConfirmation() = runTest {
        val store = FakeStore()
        store.bytes[gemma.id] = gemma.downloadBytes
        val vm = ModelsViewModel(store, this, StandardTestDispatcher(testScheduler))
        vm.askDelete(gemma)
        assertEquals(gemma, vm.pendingDelete)
        vm.dismissDelete(); advanceUntilIdle()
        assertTrue(store.deleted.isEmpty())
        vm.askDelete(gemma)
        vm.confirmDelete(); advanceUntilIdle()
        assertEquals(listOf(gemma.id), store.deleted)
        assertEquals(0, vm.states.getValue(gemma.id).bytesPresent)
        assertNull(vm.pendingDelete)
    }

    @Test
    fun deleteUnloadsFirstFreesThePartialToo() = runTest {
        val store = FakeStore()
        store.bytes[gemma.id] = gemma.downloadBytes / 3   // a partial download
        val vm = ModelsViewModel(store, this, StandardTestDispatcher(testScheduler))
        vm.refresh(); advanceUntilIdle()
        assertEquals(gemma.downloadBytes / 3, vm.usedBytes)
        val order = mutableListOf<String>()
        vm.beforeDelete = { spec -> order += "unload ${spec.id}"; assertTrue(store.deleted.isEmpty()); true }
        vm.askDelete(gemma)
        vm.confirmDelete(); advanceUntilIdle()
        assertEquals(listOf("unload ${gemma.id}"), order)
        assertEquals(listOf(gemma.id), store.deleted)
        assertEquals(gemma.downloadBytes / 3, vm.freed[gemma.id])
        assertFalse(vm.states.getValue(gemma.id).complete)
        assertEquals(0, vm.usedBytes)
        // a new download clears the "freed" note
        vm.download(gemma); advanceUntilIdle()
        assertNull(vm.freed[gemma.id])
    }

    @Test
    fun deleteIsRefusedWhileTheModelIsInUse() = runTest {
        val store = FakeStore()
        store.bytes[gemma.id] = gemma.downloadBytes
        val vm = ModelsViewModel(store, this, StandardTestDispatcher(testScheduler))
        vm.beforeDelete = { false }
        vm.askDelete(gemma)
        vm.confirmDelete(); advanceUntilIdle()
        assertTrue(store.deleted.isEmpty())
        assertTrue(vm.errors.getValue(gemma.id).contains("in use"))
    }

    @Test
    fun sam3InstallsThroughItsPrepareStep() = runTest {
        val store = FakeStore()
        val sam = ModelCatalog.sam3
        val vm = ModelsViewModel(store, this, StandardTestDispatcher(testScheduler))
        vm.refresh(); advanceUntilIdle()
        assertFalse(vm.states.getValue(sam.id).complete)
        assertTrue(vm.download(sam) != null)
        advanceUntilIdle()
        assertTrue(vm.states.getValue(sam.id).complete)
        assertNull(vm.errors[sam.id])
        assertTrue(vm.verify(sam) != null)
        advanceUntilIdle()
        assertEquals(true, vm.states.getValue(sam.id).verified)
    }

    @Test
    fun selectionIsRememberedAndVlasAreNotOffered() = runTest {
        val prefs = MemoryPrefs()
        val vm = ModelsViewModel(FakeStore(), this, StandardTestDispatcher(testScheduler), prefs = prefs)
        assertEquals(Task.VISION, vm.category)
        assertEquals(ModelCatalog.sam3.id, vm.selectedId)
        vm.selectCategory(Task.LLM)
        assertEquals(ModelCatalog.forTask(Task.LLM).first().id, vm.selectedId)
        vm.selectModel(ModelCatalog.llama3_1b.id)
        vm.selectCategory(Task.VLA)
        assertTrue(vm.inCategory.size == 3 && vm.inCategory.all { it.pendingReason != null && it.files.isEmpty() })
        assertNull(vm.download(vm.selected!!), "a VLA to come is not downloadable")
        vm.selectModel(ModelCatalog.llama3_1b.id)   // switches the category too
        assertEquals(Task.LLM, vm.category)

        val again = ModelsViewModel(FakeStore(), this, StandardTestDispatcher(testScheduler), prefs = prefs)
        assertEquals(Task.LLM, again.category)
        assertEquals(ModelCatalog.llama3_1b.id, again.selectedId)
        assertFalse(ModelCatalog.all.any { it.task == Task.VLA }, "VLAs are never in the installable list")
    }
}
