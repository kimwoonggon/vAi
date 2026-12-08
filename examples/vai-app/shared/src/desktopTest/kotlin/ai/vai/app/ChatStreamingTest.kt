/*=============================================================================
  Written by   (contributor)
  Test         Streaming on a real engine thread: tokens reach the reply while
               it is still being generated (JVM threads, so desktopTest).
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.ChatViewModel
import ai.vai.app.model.Task
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class ChatStreamingTest {
    @Test
    fun tokensShowWhileStreaming() = runTest {
        // A real engine thread: the reply is held after its second piece until the UI side saw it.
        val gate = java.util.concurrent.CountDownLatch(1)
        val p = ScriptedProvider(reply = "abcdefgh", pieces = 4)
        p.betweenPieces = { i -> if (i == 1) gate.await(10, java.util.concurrent.TimeUnit.SECONDS) }
        val worker = java.util.concurrent.Executors.newSingleThreadExecutor().asCoroutineDispatcher()
        val vm = ChatViewModel(Task.LLM, p, this, worker)
        vm.load().join()
        vm.input = "hi"
        vm.send()
        val deadline = System.currentTimeMillis() + 10_000
        while ((vm.messages.size < 2 || vm.messages[1].text.length < 4) && System.currentTimeMillis() < deadline) {
            testScheduler.advanceUntilIdle(); Thread.sleep(2)
        }
        assertEquals("abcd", vm.messages[1].text, "the first two pieces show before the reply ends")
        assertTrue(vm.messages[1].streaming)
        assertTrue(vm.generating)
        gate.countDown()
        while (vm.generating && System.currentTimeMillis() < deadline) { testScheduler.advanceUntilIdle(); Thread.sleep(2) }
        assertEquals("abcdefgh", vm.messages[1].text)
        assertFalse(vm.messages[1].streaming)
        worker.close()
    }
}
