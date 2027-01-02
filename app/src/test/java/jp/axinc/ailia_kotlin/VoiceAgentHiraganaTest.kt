package jp.axinc.ailia_kotlin

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CancellationException

class VoiceAgentHiraganaTest {
    private fun labels(phones: String, pos: String = "18"): String =
        phones.split(" ").joinToString("\n") { "a^b-$it+c=d/A:0+1+2/B:xx-xx_xx/C:${pos}_xx+xx/D:13+xx_xx" }

    @Test fun pushesAtPunctuationAndRetainsIncompleteNumbers() {
        val deltas = listOf("明智", "光秀は、", "1,", "980円。気温は3.", "5度！続き", "です").iterator()
        val phrases = qwenPhrases { if (deltas.hasNext()) deltas.next() else null }.iterator()
        assertEquals("明智光秀は、", phrases.next())
        assertEquals("1,980円。", phrases.next())
        assertEquals("気温は3.5度！", phrases.next())
        assertEquals("続きです", phrases.next())
        assertFalse(phrases.hasNext())
    }

    @Test fun punctuationWaitsForNoMoreTextAndEnglishKeepsSpaces() {
        var calls = 0
        val phrases = qwenPhrases {
            when (++calls) {
                1 -> "Hello, world! "
                2 -> "「本当！？」\n続き"
                else -> null
            }
        }.iterator()
        assertEquals("Hello,", phrases.next())
        assertEquals(" world!", phrases.next())
        assertEquals(1, calls)
        assertEquals(" 「本当！？」", phrases.next())
        assertEquals("\n続き", phrases.next())
        assertFalse(phrases.hasNext())
    }

    @Test fun onlyProperNounsAreReplacedAndSourcePunctuationSurvives() {
        val tokyo = labels("t o o ky o o")
        fun context(text: String) = when (text) {
            "東" -> labels("h i g a sh i", "02")
            "東京" -> tokyo
            "東京駅", "東京駅。" -> labels("sil", "xx") + "\n" + tokyo + "\n" + labels("e k i", "15") + "\n" + labels("sil", "xx")
            else -> ""
        }
        assertEquals("とおきょお駅。", qwenHiraganaReading("東京駅。", ::context))
        assertEquals("とおきょお駅", qwenHiraganaReading("東京駅", ::context))
        assertEquals("「とおきょお」！", qwenHiraganaReading("「東京」！", { tokyo }))
        assertEquals("東京", qwenHiraganaReading("東京", { labels("t o o ky o o", "02") }))
    }

    @Test fun unreliableOrMismatchedContextLeavesTheTextIntact() {
        val text = "東京駅"
        for (bad in listOf("", "bad context", labels("unknown"), labels("a"))) {
            assertEquals(text, qwenHiraganaReading(text, { bad }))
        }
        assertEquals(text, qwenHiraganaReading(text, { error("Unavailable") }))
        val result = qwenHiraganaReading(text, {
            if (it == text) labels("t o o ky o o") + "\n" + labels("e k i", "15")
            else labels("s a k a n a")
        })
        assertEquals(text, result)
        assertThrows(CancellationException::class.java) {
            qwenHiraganaReading(text, { throw CancellationException() })
        }
    }

    @Test fun selectedSpellingsUseThePhraseReadingRegardlessOfPartOfSpeech() {
        assertEquals("としつき", qwenHiraganaReading("年月") { labels("t o sh i ts U k i", "02") })
        assertEquals("りゅうこお", qwenHiraganaReading("流行") { labels("ry u u k o o", "03") })
        assertEquals("むほん", qwenHiraganaReading("謀反") { labels("m u h o N", "02") })
        assertEquals("ぼおほん。", qwenHiraganaReading("謀反。") {
            assertEquals("謀反。", it)
            labels("b o o h o N", "03")
        })
        assertEquals("流行", qwenHiraganaReading("流行") { "" })
        assertEquals("むほん", qwenHiraganaReading("謀反") { labels("m u h o N", "18") })
    }

    @Test fun selectedWordsAndProperNounsUseTheSameContextWithoutChangingOtherWords() {
        assertEquals("とおきょおはりゅうこおの中心", qwenHiraganaReading("東京は流行の中心") { prefix ->
            buildList {
                if (prefix == "東") add(labels("h i g a sh i", "02"))
                if (prefix.length >= 2) add(labels("t o o ky o o"))
                if (prefix.length >= 3) add(labels("w a", "24"))
                if (prefix.length == 4) add(labels("n a g a r e", "20"))
                if (prefix.length >= 5) add(labels("ry u u k o o", "03"))
                if (prefix.length >= 6) add(labels("n o", "23"))
                if (prefix.length == 7) add(labels("n a k a", "02"))
                if (prefix.length == 8) add(labels("ch u u sh i N", "02"))
            }.joinToString("\n")
        })
    }

    @Test fun partialWordWithDifferentPrefixPhonesIsNotReplaced() {
        assertEquals("流行る", qwenHiraganaReading("流行る") {
            if (it == "流行る") labels("h a y a r u", "20") else labels("ry u u k o o", "03")
        })
    }

    @Test fun englishAndIdentifiersPassThrough() {
        for (text in listOf("Hello, world!", "It was 1930.", "Gemma 4", "In 3.5 years", "1930 was a year.")) {
            assertEquals(text, qwenHiraganaReading(text) { throw AssertionError() })
        }
        val text = "これはQwen3です。"
        assertEquals(text, qwenHiraganaReading(text) { labels("k o r e w a k u e N s a N d e s U", "02") })
    }

    @Test fun numberSelectionPreservesUnitsAndSeparatorsAcrossDeltaBoundaries() {
        val entries = mapOf("４月１日" to "sh i g a ts u ts u i t a ch i",
            "午前8時" to "g o z e N h a ch i j i", "1,980円" to "s e N ky u u hy a k U h a ch i j u u e N",
            "25.5度" to "n i j u u g o o t e N g o d o", "3キロメートル" to "s a N k i r o m e e t o r u")
        val text = entries.keys.joinToString("、")
        for (size in 1..text.length) {
            val parts = text.chunked(size).iterator()
            val result = qwenPhrases { if (parts.hasNext()) parts.next() else null }.joinToString("") { phrase ->
                qwenHiraganaReading(phrase) { labels(entries.getValue(it.trimEnd('、')), "05") }
            }
            assertEquals("size=$size", "しがつついたち、ごぜんはちじ、せんきゅうひゃくはちじゅうえん、にじゅうごおてんごど、さんきろめえとる", result)
        }
    }

    @Test fun failedReadingsPreserveTheOriginalNumber() {
        val original = "1930年"
        for (phones in listOf("", ".", "a", "unknown")) {
            assertEquals(original, qwenHiraganaReading(original) { labels(phones, "05") })
        }
    }

    @Test fun pronunciationsFromOpenJtalk() {
        assertEquals("いっしょにがっこおえいこお", openJtalkHiragana("i cl sh o n i g a cl k o o e i k o o ."))
        assertEquals("ふぁいる、てぃっしゅ", openJtalkHiragana("f a i r u , t i cl sh U ."))
        assertNull(openJtalkHiragana("k a unknown o"))
        assertNull(openJtalkHiragana("s a k"))
    }
}
