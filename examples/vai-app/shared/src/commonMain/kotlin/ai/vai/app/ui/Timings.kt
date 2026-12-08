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
fun chatTimingLine(lang: Lang, s: GenStats): String = listOfNotNull(
    Strings.get(lang, "time.ttft", duration(s.firstTokenMs)),
    // One token has no decode rate: leave it out rather than show "0.0 tok/s".
    if (s.newTokens > 1 && s.decodeTokensPerSecond > 0) fixed(s.decodeTokensPerSecond, 1) + " tok/s" else null,
    Strings.get(lang, "time.tokens", s.newTokens),
    Strings.get(lang, "time.total", duration(s.totalMs)),
    Strings.get(lang, "chat.stop.${s.stopReason}"),
).joinToString(" · ")

/** "오디오 3.2 s · 인코더 120 ms · 첫 토큰 0.30 s · 25.0 tok/s · RTF 0.12" under a transcript line. */
fun asrTimingLine(lang: Lang, s: ai.vai.app.asr.AsrStats): String = listOfNotNull(
    Strings.get(lang, "time.audio", duration(s.audioMs)),
    if (s.encoderMs > 0) Strings.get(lang, "time.encoder", duration(s.encoderMs)) else null,
    Strings.get(lang, "time.ttft", duration(s.firstTokenMs)),
    // A streamed final may decode only a token or two after its prefill: no rate from that.
    if (s.newTokens > 2 && s.decodeMs >= 20 && s.tokensPerSecond > 0) fixed(s.tokensPerSecond, 1) + " tok/s" else null,
    "RTF " + fixed(s.rtf, 2),
    if (s.cancelled) Strings.get(lang, "chat.stop.stopped") else null,
).joinToString(" · ")

/** A position in a recording: "0:03.2", "1:05.0". */
fun clockTime(seconds: Double): String {
    val tenths = (seconds * 10).toLong().coerceAtLeast(0)
    val m = tenths / 600
    val s = (tenths % 600) / 10
    return "$m:${s.toString().padStart(2, '0')}.${tenths % 10}"
}
