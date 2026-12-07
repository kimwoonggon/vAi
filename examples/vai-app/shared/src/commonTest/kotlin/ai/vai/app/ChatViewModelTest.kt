/*=============================================================================
  Written by   (contributor)
  Test         The LLM / VLM view-model with a scripted engine: lazy load on
               the first message, streaming into the reply, stop, history and
               new chat, sampling parameters through, model and precision
               switches unloading, images only where the model takes them.
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.ChatViewModel
import ai.vai.app.chat.EngineState
import ai.vai.app.chat.GenParams
import ai.vai.app.chat.Role
import ai.vai.app.model.Task
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.StandardTestDispatcher
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runTest
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFalse
import kotlin.test.assertIs
import kotlin.test.assertNull
import kotlin.test.assertTrue

@OptIn(ExperimentalCoroutinesApi::class)
class ChatViewModelTest {
    private fun TestScope.vm(task: Task = Task.LLM, provider: ScriptedProvider = ScriptedProvider()) =
        ChatViewModel(task, provider, this, StandardTestDispatcher(testScheduler))

    @Test
    fun firstMessageLoadsThenStreamsTheReply() = runTest {
        val p = ScriptedProvider(reply = "Paris is the capital of France.", pieces = 5)
        val vm = vm(provider = p)
        assertEquals(EngineState.NotLoaded, vm.engineState)
        val seen = mutableListOf<String>()
        p.betweenPieces = { seen += "x" }
        vm.input = "  Capital of France?  "
        vm.send(); advanceUntilIdle()
        assertEquals(listOf("gemma3-1b" to true), p.loads)
        assertIs<EngineState.Ready>(vm.engineState)
        assertEquals(2, vm.messages.size)
        assertEquals(Role.User, vm.messages[0].role)
        assertEquals("Capital of France?", vm.messages[0].text)
        val reply = vm.messages[1]
        assertEquals("Paris is the capital of France.", reply.text)
        assertFalse(reply.streaming)
        assertEquals("eos", reply.stats!!.stopReason)
        assertEquals(5, seen.size)
        assertEquals("", vm.input)
        assertFalse(vm.generating)
    }

    @Test
    fun stopEndsTheReplyEarly() = runTest {
        val p = ScriptedProvider(reply = "one two three four five six", pieces = 6)
        val vm = vm(provider = p)
        p.betweenPieces = { i -> if (i == 1) vm.stop() }
        vm.input = "count"
        vm.send(); advanceUntilIdle()
        val r = vm.messages[1]
        assertEquals("stopped", r.stats!!.stopReason)
        assertEquals(2, r.stats!!.newTokens)
        assertFalse(vm.generating)
    }

    @Test
    fun historyStaysUntilNewChatWhichResetsTheCache() = runTest {
        val p = ScriptedProvider()
        val vm = vm(provider = p)
        vm.input = "a"; vm.send(); advanceUntilIdle()
        vm.input = "b"; vm.send(); advanceUntilIdle()
        assertEquals(4, vm.messages.size)
        val engine = p.engines.single()
        assertEquals(listOf("a", "b"), engine.turns.map { it.first }, "a turn sends only its own text (the cache holds the rest)")
        vm.newChat(); advanceUntilIdle()
        assertTrue(vm.messages.isEmpty())
        assertEquals(1, engine.resets)
        assertEquals(1, p.loads.size, "a new chat keeps the model loaded")
    }

    @Test
    fun samplingParametersReachTheEngine() = runTest {
        val p = ScriptedProvider(reply = "1234567890", pieces = 10)
        val vm = vm(provider = p)
        vm.params = GenParams(temperature = 0f, topK = 7, maxTokens = 3)
        vm.input = "x"; vm.send(); advanceUntilIdle()
        assertEquals(GenParams(0f, 7, 3), p.engines.single().turns.single().third)
        assertEquals("max_tokens", vm.messages[1].stats!!.stopReason)
        assertEquals("123", vm.messages[1].text)
    }

    @Test
    fun switchingModelOrPrecisionUnloads() = runTest {
        val p = ScriptedProvider()
        val vm = vm(provider = p)
        vm.input = "a"; vm.send(); advanceUntilIdle()
        vm.select("llama3-1b"); advanceUntilIdle()
        assertTrue(p.engines[0].closed)
        assertEquals(EngineState.NotLoaded, vm.engineState)
        assertTrue(vm.messages.isEmpty())
        vm.changeFp16(false)
        vm.input = "b"; vm.send(); advanceUntilIdle()
        assertEquals(listOf("gemma3-1b" to true, "llama3-1b" to false), p.loads)
        assertEquals(EngineState.Ready(12.0, false), vm.engineState)
    }

    @Test
    fun imagesOnlyForVlmAndUpToTheLimit() = runTest {
        val llm = vm(Task.LLM)
        assertEquals(0, llm.attach(listOf("/a.png")))
        assertTrue(llm.attachments.isEmpty())

        val p = ScriptedProvider()
        val vlm = vm(Task.VLM, p)
        assertEquals("smolvlm2-500m", vlm.selectedId, "SmolVLM2 500M is the VLM default")
        vlm.select("qwen3vl-2b")
        assertEquals(4, vlm.selected.maxImagesPerTurn)
        assertEquals(3, vlm.attach(listOf("/1.png", "/2.png", "/3.png")))
        assertTrue(vlm.canAttachMore)
        assertEquals(1, vlm.attach(listOf("/4.png", "/5.png")), "only up to the limit; the rest are left out")
        assertEquals("attach_limit", vlm.notice)
        assertFalse(vlm.canAttachMore)
        vlm.removeAttachment(1)
        assertEquals(listOf("/1.png", "/3.png", "/4.png"), vlm.attachments.toList())
        assertNull(vlm.notice)
        vlm.input = "what is this?"
        vlm.send(); advanceUntilIdle()
        assertEquals(listOf("/1.png", "/3.png", "/4.png"), p.engines.single().turns.single().second, "sent in order")
        assertEquals(listOf("/1.png", "/3.png", "/4.png"), vlm.messages[0].images)
        assertTrue(vlm.attachments.isEmpty())
        vlm.select("lfm2vl-450m")
        vlm.attach(listOf("/x.png", "/y.png"))
        assertEquals(listOf("/x.png", "/y.png"), vlm.attachments.toList())
        // images alone are a turn
        vlm.send(); advanceUntilIdle()
        assertEquals(2, vlm.messages.size)
        // switching to a model with a lower limit trims the attachments
        vlm.attach(listOf("/a.png", "/b.png", "/c.png", "/d.png"))
        vlm.select("smolvlm2-256m")
        assertEquals(4, vlm.attachments.size)
    }

    @Test
    fun replyCarriesTimeToFirstTokenAndSpeed() = runTest {
        val p = ScriptedProvider(reply = "abcdef", pieces = 6)
        val vm = vm(provider = p)
        vm.input = "x"; vm.send(); advanceUntilIdle()
        val s = vm.messages[1].stats!!
        assertTrue(s.firstTokenMs >= 0.0)
        assertEquals(5 * 1000.0 / 60.0, s.decodeTokensPerSecond, 1e-9)
    }

    @Test
    fun stopPressedBeforeTheEngineStartsStillStops() = runTest {
        val p = ScriptedProvider(reply = "one two three four", pieces = 4)
        val vm = vm(provider = p)
        vm.input = "count"
        vm.send()
        vm.stop()   // before the worker ran: the engine clears the native flag when it starts
        advanceUntilIdle()
        assertEquals("stopped", vm.messages[1].stats!!.stopReason)
        assertEquals(1, vm.messages[1].stats!!.newTokens)
    }

    @Test
    fun loadFailureShowsOnTheReplyAndState() = runTest {
        val p = ScriptedProvider(failLoad = "no weights")
        val vm = vm(provider = p)
        vm.input = "hi"; vm.send(); advanceUntilIdle()
        assertEquals(EngineState.Failed("no weights"), vm.engineState)
        assertEquals("no weights", vm.messages[1].error)
        assertFalse(vm.generating)
    }

    @Test
    fun nothingToSendSendsNothing() = runTest {
        val vm = vm()
        vm.input = "   "
        assertNull(vm.send())
        assertTrue(vm.messages.isEmpty())
    }
}
