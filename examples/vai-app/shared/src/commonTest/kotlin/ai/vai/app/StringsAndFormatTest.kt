/*=============================================================================
  Written by   (contributor)
  Test         Korean and English tables hold the same keys and placeholders;
               lookups fall back to English, then to the key. Number formats.
=============================================================================*/

package ai.vai.app

import ai.vai.app.i18n.Lang
import ai.vai.app.i18n.Strings
import ai.vai.app.ui.fixed
import ai.vai.app.ui.fmt2
import ai.vai.app.ui.mib
import kotlin.test.Test
import kotlin.test.assertEquals

class StringsAndFormatTest {
    private val placeholder = Regex("\\{\\d+}")

    @Test
    fun bothLanguagesHaveTheSameKeys() {
        assertEquals(emptySet(), Strings.en.keys - Strings.ko.keys, "missing in Korean")
        assertEquals(emptySet(), Strings.ko.keys - Strings.en.keys, "missing in English")
    }

    @Test
    fun placeholdersMatch() {
        for ((k, en) in Strings.en) {
            val ko = Strings.ko.getValue(k)
            assertEquals(placeholder.findAll(en).map { it.value }.toSet(), placeholder.findAll(ko).map { it.value }.toSet(), k)
        }
    }

    @Test
    fun koreanIsTheDefaultAndFallsBack() {
        assertEquals("비전", Strings.get(Lang.KO, "tab.vision"))
        assertEquals("Vision", Strings.get(Lang.EN, "tab.vision"))
        assertEquals("no.such.key", Strings.get(Lang.KO, "no.such.key"))
        assertEquals("신뢰도 ≥ 0.50", Strings.get(Lang.KO, "vision.confidence", "0.50"))
        assertEquals("이미지 3장 중 1장", Strings.get(Lang.KO, "vision.batch.progress", 1, 3))
    }

    @Test
    fun numberFormats() {
        assertEquals("0.50", fmt2(0.5f))
        assertEquals("0.00", fmt2(-0.001f))
        assertEquals("-1.25", fixed(-1.25, 2))
        assertEquals("3", fixed(2.6, 0))
        assertEquals("12.0", fixed(11.96, 1))
        assertEquals("1.9 GiB", mib(1999811208L))
        assertEquals("512 MiB", mib(512L shl 20))
        assertEquals("?", mib(-1))
    }
}
