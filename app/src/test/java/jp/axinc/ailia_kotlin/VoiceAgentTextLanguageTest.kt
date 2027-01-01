package jp.axinc.ailia_kotlin

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Locale

class VoiceAgentTextLanguageTest {
    @Test
    fun recognitionDefaultUsesOnlyThePrimaryLanguageRegardlessOfRegion() {
        assertEquals(Locale.JAPANESE, voiceAgentRecognitionLocale(Locale.JAPAN))
        assertEquals(Locale.JAPANESE, voiceAgentRecognitionLocale(Locale.forLanguageTag("ja-US")))
        assertEquals(Locale.ENGLISH, voiceAgentRecognitionLocale(Locale.forLanguageTag("en-JP")))
        assertEquals(Locale.ENGLISH, voiceAgentRecognitionLocale(Locale.FRANCE))
        assertEquals(Locale.ENGLISH, voiceAgentRecognitionLocale(null))
    }

    @Test fun gemmaUsesKatakanaWithOrWithoutSpaces() {
        for (name in listOf("Gemma", "Gemma 4", "Gemma4", "Gemma 4です。")) {
            assertEquals(name.replace("Gemma", "ジェマ"), voiceAgentSpeechReading(name, voiceAgentTextLanguage(name)))
        }
        assertEquals("私はジェマ 4です。", voiceAgentSpeechReading("私はGemma 4です。", "ja"))
        assertEquals("I am Gemma 4.", voiceAgentSpeechReading("I am Gemma 4.", "en"))
    }

    @Test fun voiceModelFollowsTheSelectedBackend() {
        val gpt = AiliaVoiceAgentSample.SynthesisModel.GPT_SOVITS
        assertEquals(VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_SMALL, gpt.modelType(false))
        assertEquals(VoiceModelType.GPT_SOVITS_V2_PRO, gpt.modelType(true))
        for (npu in listOf(false, true)) {
            assertEquals(VoiceModelType.QWEN3_TTS_STREAMING, AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS.modelType(npu))
        }
    }

    @Test fun qwenReadsNamesAcrossDeltasWithoutWaitingForPunctuation() {
        val parts = listOf("私はGe", "mma", " 4です。Goo", "gle", "とDeep", "Mind", "、D").iterator()
        val stream = VoiceAgentQwenText { if (parts.hasNext()) parts.next() else null }
        assertEquals("ja", stream.readingLanguage)
        assertEquals("私は", stream.read())
        assertEquals("ジェマ", stream.read())
        assertEquals(" 4です。グーグルとディープマインド、D", generateSequence(stream::read).joinToString(""))
    }

    @Test fun qwenKeepsEnglishDeltasAndDoesNotReadPastEndOfStream() {
        val parts = listOf("Hello", ", Ge", "mma 4!").iterator()
        var ended = false
        val stream = VoiceAgentQwenText {
            check(!ended)
            if (parts.hasNext()) parts.next() else null.also { ended = true }
        }
        assertEquals("en", stream.readingLanguage)
        assertEquals("Hello, Gemma 4!", generateSequence(stream::read).joinToString(""))
        assertTrue(ended)
    }

    @Test fun qwenExplicitLanguageOverridesNameReadingsAcrossDeltas() {
        fun read(language: AiliaVoiceAgentSample.QwenLanguage, first: String): String {
            val parts = listOf(first, "Goo", "gle", " DeepMind").iterator()
            val stream = VoiceAgentQwenText(language) { if (parts.hasNext()) parts.next() else null }
            return generateSequence(stream::read).joinToString("")
        }
        assertEquals("Hello グーグル ディープマインド",
            read(AiliaVoiceAgentSample.QwenLanguage.JA, "Hello "))
        assertEquals("こんにちはGoogle DeepMind", read(AiliaVoiceAgentSample.QwenLanguage.EN, "こんにちは"))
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
    fun sm8735DefaultsToE4b() {
        assertEquals(LLMModelType.GEMMA_4_E4B, AiliaVoiceAgentSample.defaultLlmModel("sm8735"))
        for (soc in listOf("sm7635", "sm8475", "mt6991", "sm8735p", null)) {
            assertEquals(LLMModelType.GEMMA_4_E2B, AiliaVoiceAgentSample.defaultLlmModel(soc))
        }
    }

    @Test
    fun `E4B speech output is on by default on mt6991 and sm8735`() {
        assertTrue(AiliaVoiceAgentSample.isSpeechOutputDefault(LLMModelType.GEMMA_4_E4B, "sm8735"))
        assertTrue(AiliaVoiceAgentSample.isSpeechOutputDefault(LLMModelType.GEMMA_4_E2B, "sm7635"))
        assertTrue(AiliaVoiceAgentSample.isSpeechOutputDefault(LLMModelType.GEMMA_4_E2B, null))
        assertTrue(AiliaVoiceAgentSample.isSpeechOutputDefault(LLMModelType.GEMMA_4_E4B, "mt6991"))
        assertFalse(AiliaVoiceAgentSample.isSpeechOutputDefault(LLMModelType.GEMMA_4_E4B, "mt8391"))
        assertFalse(AiliaVoiceAgentSample.isSpeechOutputDefault(LLMModelType.GEMMA_4_E4B, "sm7635"))
        assertFalse(AiliaVoiceAgentSample.isSpeechOutputDefault(LLMModelType.GEMMA_4_E4B, null))
    }

    @Test
    fun voiceAgentDefaultsToTurboAndGptSoVitsOnCpuAndNpu() {
        for (npu in listOf(false, true)) {
            val config = AiliaVoiceAgentSample.Config(
                speechEnvId = 0, speechNpu = npu, llmBackend = LLMBackend.CPU,
                voiceEnvId = 0, voiceNpu = npu, llmModelType = LLMModelType.GEMMA_4_E2B,
                qnnGraphSwitching = false,
            )
            assertEquals(SpeechModelType.WHISPER_LARGE_V3_TURBO, config.speechModelType)
            assertEquals(AiliaVoiceAgentSample.SynthesisModel.GPT_SOVITS, config.synthesisModel)
            val expected = if (npu) QuantizationMode.NONE else QuantizationMode.INT8
            assertEquals(expected, config.speechQuantization)
            assertEquals(expected, config.voiceQuantization)
        }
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
