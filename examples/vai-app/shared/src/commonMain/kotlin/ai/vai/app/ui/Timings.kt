/*=============================================================================
  Written by   (contributor)
  UI           The small timing captions under a result: the Vision tab's
               stages (load, image encode, prompt or click, total) and the
               chat tabs' answer (first token, decode speed, tokens, total).
               Pure functions of the numbers and the language, so they are
               tested without a UI.
=============================================================================*/

package ai.vai.app.ui

import ai.vai.app.chat.GenStats
import ai.vai.app.i18n.Lang
import ai.vai.app.i18n.Strings
import ai.vai.app.vision.VisionTimings

/** A duration as people read it: "85 ms" below a tenth of a second, else seconds ("0.40 s", "14.4 s"). */
fun duration(ms: Double): String = when {
    ms < 100 -> fixed(ms, 0) + " ms"
    ms < 1000 -> fixed(ms / 1000, 2) + " s"
    else -> fixed(ms / 1000, 1) + " s"
}

/** "모델 로드 5.1 s · 이미지 인코딩 14.4 s · 프롬프트 40 ms · 총 19.5 s": only the stages that ran. */
fun visionTimingLine(lang: Lang, t: VisionTimings): String {
    val parts = ArrayList<String>()
    t.loadMs?.let { parts += Strings.get(lang, "time.load", duration(it)) }
    t.imageMs?.let { parts += Strings.get(lang, "time.image", duration(it)) }
    t.promptMs?.let { parts += Strings.get(lang, "time.prompt", duration(it)) }
    t.clickMs?.let { parts += Strings.get(lang, "time.click", duration(it)) }
    parts += Strings.get(lang, "time.total", duration(t.totalMs))
    return parts.joinToString(" · ")
}

/** "첫 토큰 1.10 s · 98.4 tok/s · 토큰 36개 · 총 1.5 s · 턴 종료" under an answer (LLM and VLM). */
fun chatTimingLine(lang: Lang, s: GenStats): String = listOf(
    Strings.get(lang, "time.ttft", duration(s.firstTokenMs)),
    fixed(s.decodeTokensPerSecond, 1) + " tok/s",
    Strings.get(lang, "time.tokens", s.newTokens),
    Strings.get(lang, "time.total", duration(s.totalMs)),
    Strings.get(lang, "chat.stop.${s.stopReason}"),
).joinToString(" · ")
