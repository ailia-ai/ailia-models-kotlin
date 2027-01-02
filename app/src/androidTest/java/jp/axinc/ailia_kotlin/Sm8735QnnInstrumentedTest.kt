package jp.axinc.ailia_kotlin

import android.os.Build
import android.widget.CompoundButton
import android.widget.Spinner
import androidx.test.core.app.ActivityScenario
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Before
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class Sm8735QnnInstrumentedTest {
    @Before
    fun requireSm8735() {
        assumeTrue(Build.VERSION.SDK_INT >= 31 && Build.SOC_MODEL.equals("sm8735", ignoreCase = true))
    }

    @Test
    fun voiceAgentSelectsQnnForWhisper() {
        assertEquals("sm8735", QnnSupport.speechSocName)
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity {
                it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT)
            }
            instrumentation.waitForIdleSync()
            scenario.onActivity {
                assertEquals(SpeechModelType.WHISPER_LARGE_V3_TURBO.displayName,
                    it.findViewById<Spinner>(R.id.voiceAgentSpeechModel).selectedItem)
                assertEquals("QNN (NPU) sm8735", it.findViewById<Spinner>(R.id.voiceAgentSpeechBackend).selectedItem)
                assertEquals(LLMModelType.GEMMA_4_E2B.displayName, it.findViewById<Spinner>(R.id.voiceAgentLlmModel).selectedItem)
                assertEquals("GPTSoVits v2 pro", it.findViewById<Spinner>(R.id.voiceAgentVoiceModel).selectedItem)
                assertEquals("QNN (NPU) sm8735", it.findViewById<Spinner>(R.id.voiceAgentVoiceBackend).selectedItem)
                assertTrue(it.findViewById<CompoundButton>(R.id.voiceAgentSpeechOutput).isChecked)
                val mtp = it.findViewById<CompoundButton>(R.id.voiceAgentMtp)
                assertTrue(mtp.isEnabled)
                assertTrue(mtp.isChecked)
                mtp.performClick()
                assertFalse(mtp.isChecked)
                val toggle = it.findViewById<CompoundButton>(R.id.voiceAgentGraphSwitching)
                assertTrue(toggle.isEnabled)
                assertFalse(toggle.isChecked)
                toggle.performClick()
                assertTrue(toggle.isChecked)
                toggle.performClick()
                assertFalse(toggle.isChecked)
            }
            // E4B keeps its MTP default, and switching back restores the E2B selection.
            for (model in listOf(LLMModelType.GEMMA_4_E4B, LLMModelType.GEMMA_4_E2B)) {
                scenario.onActivity {
                    it.findViewById<Spinner>(R.id.voiceAgentLlmModel)
                        .setSelection(LLMModelType.GEMMA_4_MODELS.indexOf(model))
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity {
                    assertEquals(model == LLMModelType.GEMMA_4_E4B,
                        it.findViewById<CompoundButton>(R.id.voiceAgentMtp).isChecked)
                }
            }
            val models = listOf(SpeechModelType.WHISPER_MEDIUM, SpeechModelType.WHISPER_LARGE_V3,
                SpeechModelType.WHISPER_LARGE_V3_TURBO)
            for (model in models) {
                scenario.onActivity {
                    val index = AiliaVoiceAgentSample.SPEECH_MODELS.indexOf(model)
                    assertTrue(index >= 0)
                    it.findViewById<Spinner>(R.id.voiceAgentSpeechModel).setSelection(index)
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity {
                    val backend = it.findViewById<Spinner>(R.id.voiceAgentSpeechBackend)
                    assertTrue(backend.isShown && backend.isEnabled)
                    assertEquals("QNN (NPU) sm8735", backend.selectedItem)
                }
            }
        }
    }

    @Test
    fun detectsVoiceAndGemmaPackages() {
        assertEquals("sm8735", QnnSupport.socName)
        assertEquals("sm8735", VoiceNpuModel.socName)
        for (type in listOf(LLMModelType.GEMMA_4_E2B, LLMModelType.GEMMA_4_E4B)) {
            assertFalse(QnnSupport.defaultVoiceAgentQnnGraphSwitching(type))
            assertTrue(LlmNpu.isAvailable(type))
            assertTrue(LlmNpu.isQnn(LLMBackend.NPU))
        }
        for (type in listOf(VoiceModelType.GPT_SOVITS_V2_PRO, VoiceModelType.QWEN3_TTS, VoiceModelType.QWEN3_TTS_STREAMING)) {
            assertEquals("QNN sm8735", VoiceNpuModel.of(type)?.label)
        }
    }
}
