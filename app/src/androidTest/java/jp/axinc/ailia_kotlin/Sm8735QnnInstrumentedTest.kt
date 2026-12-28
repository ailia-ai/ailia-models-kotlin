package jp.axinc.ailia_kotlin

import android.os.Build
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class Sm8735QnnInstrumentedTest {
    @Test
    fun detectsVoiceAndGemmaPackages() {
        assumeTrue(Build.VERSION.SDK_INT >= 31 && Build.SOC_MODEL.equals("sm8735", ignoreCase = true))
        assertEquals("sm8735", QnnSupport.socName)
        assertEquals("sm8735", VoiceNpuModel.socName)
        for (type in listOf(LLMModelType.GEMMA_4_E2B, LLMModelType.GEMMA_4_E4B)) {
            assertTrue(LlmNpu.isAvailable(type))
            assertTrue(LlmNpu.isQnn(LLMBackend.NPU))
        }
        for (type in listOf(VoiceModelType.GPT_SOVITS_V2_PRO, VoiceModelType.QWEN3_TTS, VoiceModelType.QWEN3_TTS_STREAMING)) {
            assertEquals("QNN sm8735", VoiceNpuModel.of(type)?.label)
        }
    }
}
