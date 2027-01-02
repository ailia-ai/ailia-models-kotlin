package jp.axinc.ailia_kotlin

import java.util.concurrent.CancellationException

// Pass adjacent date/time fields together so OpenJTalk can distinguish e.g. 4月1日 from 1日間.
private const val NUMBER = "[0-9０-９]+(?:[.,，．][0-9０-９]+)*"
private const val UNIT = "年間|年度|年|か月|ヶ月|月|日間|日|週間|週|時間|時|分間|分|秒|万円|億円|円|歳|才|人|名|本|枚|個|匹|" +
    "頭|冊|台|回|階|件|番目|番|倍|度|キロメートル|キロ|メートル|パーセント|%|％|十|百|千|万|億|兆"
// These spellings select spans. Only the phrase's full-context labels supply their pronunciation.
private val selectedWords = setOf("流行", "遡る", "年月", "目指して", "指して", "最期", "謀反", "織田信長")
private val selectedExpressions = Regex(
    selectedWords.sortedByDescending { it.length }.joinToString("|") { Regex.escape(it) } +
        "|(?<![a-zA-Z0-9０-９])(?:第|午前|午後)?$NUMBER(?:(?:$UNIT)$NUMBER)*(?:$UNIT)?(?![a-zA-Z0-9０-９])"
)

private fun Char.isJapaneseText() = this in 'ぁ'..'ヿ' || this in '㐀'..'鿿' || this in 'ｦ'..'ﾟ' || this == '々'

private inline fun <T> tryReading(block: () -> T): T? = try {
    block()
} catch (cancel: CancellationException) {
    throw cancel
} catch (error: InterruptedException) {
    throw error
} catch (_: Exception) {
    null
}

private data class Label(val phone: String, val proper: Boolean, val afterPause: Boolean)

// In HTS labels the centre phone is between '-' and '+'. /C: describes the current word.
private fun parseContext(context: String): List<Label>? {
    val labels = mutableListOf<Label>()
    var afterPause = false
    for (line in context.lineSequence()) {
        if (line.isBlank()) continue
        val phone = line.substringAfter('-', "").substringBefore('+', "")
        if (phone == "sil" || phone == "pau") {
            afterPause = true
            continue
        }
        val pos = line.substringAfter("/C:", "").substringBefore('_', "")
        if (phone.isEmpty() || pos.isEmpty()) return null
        labels += Label(if (phone == "I" || phone == "U") phone.lowercase() else phone, pos == "18", afterPause)
        afterPause = false
    }
    return labels.ifEmpty { null }
}

/**
 * Full-context labels have no source offsets. Match text prefixes against the phrase's phones
 * in both directions. Prefix readings locate boundaries only and never supply replacement text.
 */
private class PhraseContext(
    private val text: String,
    private val labels: List<Label>,
    private val fullContext: (String) -> String,
) {
    private val phones = labels.map { it.phone }
    private val prefixes = mutableMapOf<Int, List<String>>()
    private val cuts by lazy { (0..text.length).filter { text.getOrNull(it)?.isLowSurrogate() != true } }

    private fun prefix(end: Int): List<String> = prefixes.getOrPut(end) {
        tryReading { parseContext(fullContext(text.substring(0, end))) }.orEmpty().map { it.phone }
    }

    // A trailing punctuation mark can change the reading of the last word. Keep that phrase reading.
    private fun phoneOffset(end: Int): Int? {
        if ((0 until end).none { text[it].isLetterOrDigit() }) return 0
        if ((end until text.length).none { text[it].isLetterOrDigit() }) return phones.size
        val part = prefix(end)
        return part.size.takeIf { it in 1 until phones.size && part == phones.subList(0, it) }
    }

    private fun textOffset(count: Int): Int? {
        if (count == 0) return 0
        if (count == phones.size) return text.length
        val target = phones.subList(0, count)
        var low = 1
        var high = cuts.lastIndex - 1
        while (low <= high) {
            val mid = (low + high) ushr 1
            val end = cuts[mid]
            val part = prefix(end)
            // 東 in 東京 can already have as many phones as the full word.
            if (part == target) return end
            if (part.size > count && part.subList(0, count) == target) high = mid - 1
            else low = mid + 1
        }
        return null
    }

    fun convert(): String {
        val selected = BooleanArray(labels.size) { labels[it].proper }
        val boundaries = mutableMapOf<Int, Int>()
        for (match in selectedExpressions.findAll(text)) {
            val start = match.range.first
            val end = match.range.last + 1
            val first = phoneOffset(start) ?: continue
            val after = phoneOffset(end) ?: continue
            if (after <= first) continue
            selected.fill(true, first, after)
            boundaries[first] = start
            boundaries[after] = end
        }

        val result = StringBuilder()
        var consumed = 0
        var index = 0
        while (index < labels.size) {
            if (!selected[index]) {
                index++
                continue
            }
            val first = index++
            while (index < labels.size && selected[index] && !labels[index].afterPause &&
                index !in boundaries) index++
            var start = boundaries[first] ?: textOffset(first) ?: continue
            var end = boundaries[index] ?: textOffset(index) ?: continue
            while (start < end && !text[start].isLetterOrDigit()) start++
            while (start < end && !text[end - 1].isLetterOrDigit() && text[end - 1] !in "%％") end--
            if (start < consumed || end <= start) continue
            val source = text.substring(start, end)
            if (!source.all { it.isJapaneseText() } && !selectedExpressions.matches(source)) continue
            val kana = openJtalkHiragana(phones.subList(first, index).joinToString(" ")) ?: continue
            if (kana.length * 2 < source.count { it.isLetterOrDigit() }) continue
            result.append(text, consumed, start).append(kana)
            consumed = end
        }
        return result.append(text, consumed, text.length).toString()
    }
}

internal fun qwenHiraganaReading(text: String, fullContext: (String) -> String): String {
    if (text.none { it.isJapaneseText() } && text.any { it.isLetter() }) return text
    val labels = tryReading { parseContext(fullContext(text)) } ?: return text
    return PhraseContext(text, labels, fullContext).convert()
}

private val mora = buildMap<String, String> {
    fun row(consonant: String, kana: String) {
        "aiueo".toList().zip(kana.split(' ')).forEach { (vowel, reading) ->
            if (reading.isNotEmpty()) put(consonant + vowel, reading)
        }
    }
    row("", "あ い う え お")
    row("k", "か き く け こ")
    row("g", "が ぎ ぐ げ ご")
    row("s", "さ すぃ す せ そ")
    row("z", "ざ ずぃ ず ぜ ぞ")
    row("t", "た てぃ とぅ て と")
    row("d", "だ でぃ どぅ で ど")
    row("n", "な に ぬ ね の")
    row("h", "は ひ ふ へ ほ")
    row("b", "ば び ぶ べ ぼ")
    row("p", "ぱ ぴ ぷ ぺ ぽ")
    row("m", "ま み む め も")
    row("r", "ら り る れ ろ")
    row("y", "や  ゆ いぇ よ")
    row("w", "わ うぃ  うぇ うぉ")
    row("f", "ふぁ ふぃ ふ ふぇ ふぉ")
    row("v", "ゔぁ ゔぃ ゔ ゔぇ ゔぉ")
    row("ts", "つぁ つぃ つ つぇ つぉ")
    for ((prefix, base) in mapOf("ky" to "き", "gy" to "ぎ", "sh" to "し", "j" to "じ",
        "ch" to "ち", "ny" to "に", "hy" to "ひ", "by" to "び", "py" to "ぴ",
        "my" to "み", "ry" to "り", "ty" to "て", "dy" to "で")) {
        row(prefix, "${base}ゃ $base ${base}ゅ ${base}ぇ ${base}ょ")
    }
    put("kwa", "くぁ")
    put("gwa", "ぐぁ")
}

/** Restore the pronunciation, including devoiced vowels (I/U), rather than the original spelling. */
internal fun openJtalkHiragana(phones: String): String? {
    val out = StringBuilder()
    var consonant = ""
    for (phone in phones.split(' ')) {
        if (phone.isEmpty()) continue
        val vowel = phone.lowercase()
        if (vowel.length == 1 && vowel[0] in "aiueo") {
            out.append(mora[consonant + vowel] ?: return null)
            consonant = ""
            continue
        }
        if (consonant.isNotEmpty()) return null
        when (phone) {
            "N" -> out.append('ん')
            "cl" -> out.append('っ')
            ",", "pau" -> out.append('、')
            ".", "?", "!", "sil" -> Unit
            else -> consonant = phone
        }
    }
    if (consonant.isNotEmpty()) return null
    return out.toString().trim('、').ifEmpty { null }
}
