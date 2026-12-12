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
import ai.vai.app.ui.duration
import ai.vai.app.ui.visionTimingLine
import ai.vai.app.ui.chatTimingLine
import ai.vai.app.vision.VisionTimings
import ai.vai.app.chat.GenStats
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

    @Test
    fun durationsReadAsMillisecondsThenSeconds() {
        assertEquals("0 ms", duration(0.0))
        assertEquals("85 ms", duration(85.2))
        assertEquals("0.40 s", duration(404.0))
        assertEquals("1.00 s", duration(999.9))
        assertEquals("14.4 s", duration(14_420.0))
    }

    @Test
    fun visionCaptionShowsOnlyTheStagesThatRan() {
        val all = VisionTimings(loadMs = 5_100.0, imageMs = 14_400.0, promptMs = 40.0, totalMs = 19_560.0)
        assertEquals("모델 로드 5.1 s · 이미지 인코딩 14.4 s · 프롬프트 40 ms · 총 19.6 s", visionTimingLine(Lang.KO, all))
        assertEquals("prompt 0.12 s · total 0.13 s", visionTimingLine(Lang.EN, VisionTimings(promptMs = 120.0, totalMs = 130.0)))
        assertEquals("클릭 85 ms · 총 90 ms", visionTimingLine(Lang.KO, VisionTimings(clickMs = 85.0, totalMs = 90.0)))
    }

    @Test
    fun chatCaptionHasFirstTokenSpeedTokensAndTotal() {
        val s = GenStats(newTokens = 37, decodeMs = 360.0, firstTokenMs = 1_098.0, totalMs = 1_480.0, stopReason = "eos")
        assertEquals("first token 1.1 s · 100.0 tok/s · 37 tokens · total 1.5 s · ${Strings.get(Lang.EN, "chat.stop.eos")}",
            chatTimingLine(Lang.EN, s))
        assertEquals("첫 토큰 1.1 s · 100.0 tok/s · 토큰 37개 · 총 1.5 s · ${Strings.get(Lang.KO, "chat.stop.eos")}",
            chatTimingLine(Lang.KO, s))
        // A one-token answer ("Paris") has no decode rate: no "0.0 tok/s".
        val one = GenStats(newTokens = 1, decodeMs = 0.0, firstTokenMs = 330.0, totalMs = 380.0, stopReason = "eos")
        assertEquals("첫 토큰 0.33 s · 토큰 1개 · 총 0.38 s · ${Strings.get(Lang.KO, "chat.stop.eos")}", chatTimingLine(Lang.KO, one))
    }
}
