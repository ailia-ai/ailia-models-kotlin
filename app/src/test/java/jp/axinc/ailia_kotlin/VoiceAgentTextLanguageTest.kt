package jp.axinc.ailia_kotlin

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Locale

class VoiceAgentTextLanguageTest {
    @Test
    fun uiUsesOnlyThePrimaryLanguageRegardlessOfRegion() {
        assertEquals(Locale.JAPANESE, voiceAgentUiLocale(Locale.JAPAN))
        assertEquals(Locale.JAPANESE, voiceAgentUiLocale(Locale.forLanguageTag("ja-US")))
        assertEquals(Locale.ENGLISH, voiceAgentUiLocale(Locale.forLanguageTag("en-JP")))
        assertEquals(Locale.ENGLISH, voiceAgentUiLocale(Locale.FRANCE))
        assertEquals(Locale.ENGLISH, voiceAgentUiLocale(null))
    }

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

    @Test
    fun `E4B speech output is available only on Neuron`() {
        assertTrue(AiliaVoiceAgentSample.isSpeechOutputSupported(LLMModelType.GEMMA_4_E2B, neuron = false))
        assertFalse(AiliaVoiceAgentSample.isSpeechOutputSupported(LLMModelType.GEMMA_4_E4B, neuron = false))
        assertTrue(AiliaVoiceAgentSample.isSpeechOutputSupported(LLMModelType.GEMMA_4_E4B, neuron = true))
    }

    @Test
    fun `SenseVoice Small is the default speech model only when the NPU is kept for Gemma`() {
        assertEquals(SpeechModelType.SENSEVOICE_SMALL, AiliaVoiceAgentSample.defaultSpeechModel(llmOnlyNpu = true))
        assertEquals(SpeechModelType.WHISPER_MEDIUM, AiliaVoiceAgentSample.defaultSpeechModel(llmOnlyNpu = false))
        assertTrue(SpeechModelType.SENSEVOICE_SMALL in AiliaVoiceAgentSample.SPEECH_MODELS)
    }

    @Test
    fun `Google and DeepMind are read in katakana in Japanese sentences`() {
        assertEquals("私はグーグルディープマインドによって開発されました。",
            voiceAgentSpeechReading("私はGoogle DeepMindによって開発されました。", "ja"))
        assertEquals("グーグルの検索です。", voiceAgentSpeechReading("googleの検索です。", "ja"))
        // English sentences keep the words for the English G2P.
        assertEquals("I was made by Google DeepMind.", voiceAgentSpeechReading("I was made by Google DeepMind.", "en"))
    }
}
