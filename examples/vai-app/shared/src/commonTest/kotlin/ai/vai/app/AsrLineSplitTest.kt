/*=============================================================================
  Written by   (contributor)
  Test         A transcript line's stable / tentative split (for incremental
               streaming): unknown keeps the whole line tentative.
=============================================================================*/

package ai.vai.app

import ai.vai.app.asr.AsrLine
import kotlin.test.Test
import kotlin.test.assertEquals

class AsrLineSplitTest {
    @Test
    fun split() {
        val l = AsrLine(0, 0.0, 1.0, "안녕하세요 반갑", final = false)
        assertEquals("", l.stableText); assertEquals("안녕하세요 반갑", l.tentativeText)
        val s = l.copy(stableChars = 6)
        assertEquals("안녕하세요 ", s.stableText); assertEquals("반갑", s.tentativeText)
        assertEquals("안녕하세요 반갑", s.copy(stableChars = 99).stableText)
    }
}
