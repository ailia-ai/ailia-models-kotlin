package jp.axinc.ailia_kotlin

import org.junit.Assert.assertEquals
import org.junit.Test

class VoiceAgentTextLanguageTest {
    @Test
    fun englishSentencesUseEnglish() {
        assertEquals("en", voiceAgentTextLanguage("Hello, I am Gemma 4."))
        assertEquals("en", voiceAgentTextLanguage("It is 2 o'clock!"))
    }

    @Test
    fun japaneseOrMixedSentencesUseJapanese() {
        assertEquals("ja", voiceAgentTextLanguage("こんにちは。"))
        assertEquals("ja", voiceAgentTextLanguage("私はGoogle DeepMindによって開発された、"))
        assertEquals("ja", voiceAgentTextLanguage("大規模言語モデルのGemma 4です。"))
        assertEquals("ja", voiceAgentTextLanguage("２です。"))
        assertEquals("ja", voiceAgentTextLanguage("ＯＫです"))
    }

    @Test
    fun textWithoutLettersUsesJapanese() {
        assertEquals("ja", voiceAgentTextLanguage("1 + 1 = 2"))
        assertEquals("ja", voiceAgentTextLanguage(""))
    }
}
