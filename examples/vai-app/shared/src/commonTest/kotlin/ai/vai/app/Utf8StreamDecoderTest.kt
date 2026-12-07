/*=============================================================================
  Written by   (contributor)
  Test         Token bytes -> whole characters, split anywhere.
=============================================================================*/

package ai.vai.app

import ai.vai.app.chat.Utf8StreamDecoder
import kotlin.test.Test
import kotlin.test.assertEquals

class Utf8StreamDecoderTest {
    private val text = "Hi 서울 😊 é!"

    @Test
    fun everySplitPointGivesTheSameText() {
        val bytes = text.encodeToByteArray()
        for (cut in 0..bytes.size) {
            val d = Utf8StreamDecoder()
            val out = d.feed(bytes.copyOfRange(0, cut)) + d.feed(bytes.copyOfRange(cut, bytes.size)) + d.flush()
            assertEquals(text, out, "split at $cut")
        }
    }

    @Test
    fun byteByByteHoldsBackPartialCharacters() {
        val d = Utf8StreamDecoder()
        val pieces = text.encodeToByteArray().map { d.feed(byteArrayOf(it)) }
        assertEquals(text, pieces.joinToString("") + d.flush())
        // the first byte of '서' (3 bytes) alone gives nothing yet
        val e = Utf8StreamDecoder()
        assertEquals("", e.feed("서".encodeToByteArray().copyOfRange(0, 1)))
        assertEquals("서", e.feed("서".encodeToByteArray().copyOfRange(1, 3)))
    }

    @Test
    fun invalidTailIsReplacedOnFlush() {
        val d = Utf8StreamDecoder()
        assertEquals("a", d.feed(byteArrayOf('a'.code.toByte(), 0xE0.toByte())))
        assertEquals("�", d.flush())
    }
}
