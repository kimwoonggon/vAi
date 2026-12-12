/*=============================================================================
  Written by   (contributor)
  Test         The JNI's statistics JSON parses into GenStats (no native code).
=============================================================================*/

package ai.vai.app

import ai.vai.app.engine.NativeTextEngine
import kotlin.test.Test
import kotlin.test.assertEquals

class NativeStatsTest {
    @Test
    fun parses() {
        val s = NativeTextEngine.parseStats(
            """{"kind":"gemma3-1b","promptTokens":21,"newTokens":7,"contextUsed":28,"contextMax":4096,"prefillMs":4474.3,""" +
                """"decodeMs":868.7,"stopReason":"eos","tokenIds":[1,2,3,4,5,6,7],"memory":{"residentMiB":2100.5,"peakMiB":2300.0}}""")
        assertEquals(21, s.promptTokens)
        assertEquals(7, s.newTokens)
        assertEquals("eos", s.stopReason)
        assertEquals(listOf(1, 2, 3, 4, 5, 6, 7), s.tokenIds)
        assertEquals(2300.0, s.peakMiB)
        assertEquals(6 * 1000.0 / 868.7, s.decodeTokensPerSecond, 1e-9)
    }
}
