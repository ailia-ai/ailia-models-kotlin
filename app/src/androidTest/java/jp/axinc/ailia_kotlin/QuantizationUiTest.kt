package jp.axinc.ailia_kotlin

import android.widget.RadioGroup
import android.widget.Spinner
import androidx.appcompat.widget.SwitchCompat
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class QuantizationUiTest {
    private fun ActivityScenario<MainActivity>.select(id: Int, position: Int) {
        onActivity { it.findViewById<Spinner>(id).setSelection(position) }
        InstrumentationRegistry.getInstrumentation().waitForIdleSync()
    }

    private fun ActivityScenario<MainActivity>.switchVoiceModel(model: VoiceModelType) {
        onActivity {
            it.onSupportNavigateUp()
            it.selectModel(MainActivity.AlgorithmType.TEXT_TO_SPEECH, model.displayName)
        }
        InstrumentationRegistry.getInstrumentation().waitForIdleSync()
    }

    @Test fun standaloneSelectorsFollowModelAndBackend() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity {
                it.selectModel(MainActivity.AlgorithmType.SPEECH_TO_TEXT, SpeechModelType.WHISPER_MEDIUM.displayName)
            }
            InstrumentationRegistry.getInstrumentation().waitForIdleSync()
            scenario.onActivity {
                val mode = it.findViewById<Spinner>(R.id.speechQuantizationSpinner)
                assertTrue(mode.isShown)
                assertEquals(QuantizationMode.NONE, mode.quantizationMode)
            }
            scenario.select(R.id.speechQuantizationSpinner, QuantizationMode.INT8.ordinal)
            scenario.onActivity {
                assertTrue(it.findViewById<Spinner>(R.id.speechEnvSpinner).selectedItem.toString().endsWith("(id:0)"))
                assertFalse(it.findViewById<SwitchCompat>(R.id.speechGraphSwitchingSwitch).isEnabled)
            }
            scenario.switchVoiceModel(VoiceModelType.GPT_SOVITS_V1)
            scenario.onActivity {
                assertFalse(it.findViewById<Spinner>(R.id.voiceQuantizationSpinner).isShown)
            }
            scenario.switchVoiceModel(VoiceModelType.GPT_SOVITS_V2_PRO)
            scenario.select(R.id.voiceQuantizationSpinner, QuantizationMode.INT8.ordinal)
            scenario.onActivity {
                val mode = it.findViewById<Spinner>(R.id.voiceQuantizationSpinner)
                assertTrue(mode.isShown)
                assertEquals(QuantizationMode.INT8, mode.quantizationMode)
                val backend = it.findViewById<Spinner>(R.id.voiceEnvSpinner)
                assertTrue(backend.selectedItem.toString().endsWith("(id:0)"))
                if (VoiceNpuModel.of(VoiceModelType.GPT_SOVITS_V2_PRO) != null) {
                    backend.setSelection(backend.count - 1)
                }
            }
            InstrumentationRegistry.getInstrumentation().waitForIdleSync()
            scenario.onActivity {
                if (VoiceNpuModel.of(VoiceModelType.GPT_SOVITS_V2_PRO) != null) {
                    assertEquals(QuantizationMode.NONE, it.findViewById<Spinner>(R.id.voiceQuantizationSpinner).quantizationMode)
                }
            }
            scenario.switchVoiceModel(VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_TINY)
            scenario.select(R.id.voiceQuantizationSpinner, QuantizationMode.INT8.ordinal)
            scenario.switchVoiceModel(VoiceModelType.GPT_SOVITS_V1)
            scenario.onActivity {
                val mode = it.findViewById<Spinner>(R.id.voiceQuantizationSpinner)
                assertFalse(mode.isShown)
                assertEquals(QuantizationMode.NONE, mode.quantizationMode)
            }
        }
    }

    @Test fun agentDefaultsToInt8ForCpuAudioOnly() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
            InstrumentationRegistry.getInstrumentation().waitForIdleSync()
            scenario.onActivity {
                val useNpu = !QnnSupport.voiceAgentLlmOnlyNpu()
                val speechNpu = useNpu && SpeechNpuModel.of(SpeechModelType.WHISPER_LARGE_V3_TURBO) != null
                val voiceNpu = useNpu && VoiceNpuModel.of(VoiceModelType.GPT_SOVITS_V2_PRO) != null
                fun checkBackend(id: Int, mode: Int, npu: Boolean) {
                    assertEquals(npu, it.findViewById<Spinner>(id).selectedItem.toString().contains("(NPU)"))
                    assertEquals(if (npu) QuantizationMode.NONE else QuantizationMode.INT8,
                        it.findViewById<Spinner>(mode).quantizationMode)
                }
                checkBackend(R.id.voiceAgentSpeechBackend, R.id.voiceAgentSpeechQuantization, speechNpu)
                checkBackend(R.id.voiceAgentVoiceBackend, R.id.voiceAgentVoiceQuantization, voiceNpu)
            }
        }
    }

    @Test fun agentModesAreIndependentAndSurviveSynthesisLanguageChange() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
            InstrumentationRegistry.getInstrumentation().waitForIdleSync()
            scenario.onActivity {
                it.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput).isChecked = false
                val voice = it.findViewById<Spinner>(R.id.voiceAgentVoiceQuantization)
                assertFalse(voice.isEnabled)
                val model = it.findViewById<Spinner>(R.id.voiceAgentVoiceModel)
                assertFalse(model.isEnabled)
                assertEquals(AiliaVoiceAgentSample.defaultSynthesisModel().displayName, model.selectedItem)
                it.findViewById<RadioGroup>(R.id.voiceAgentInputMode).check(R.id.voiceAgentTestInput)
                assertTrue(voice.isEnabled)
                assertTrue(model.isEnabled)
            }
            scenario.select(R.id.voiceAgentVoiceModel, AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS.ordinal)
            scenario.select(R.id.voiceAgentVoiceQuantization, QuantizationMode.NONE.ordinal)
            scenario.select(R.id.voiceAgentSpeechQuantization, QuantizationMode.INT8.ordinal)
            scenario.onActivity {
                assertEquals(QuantizationMode.NONE, it.findViewById<Spinner>(R.id.voiceAgentVoiceQuantization).quantizationMode)
            }
            scenario.select(R.id.voiceAgentVoiceQuantization, QuantizationMode.INT8.ordinal)
            scenario.select(R.id.voiceAgentQwenLanguage, AiliaVoiceAgentSample.QwenLanguage.JA.ordinal)
            scenario.select(R.id.voiceAgentQwenLanguage, AiliaVoiceAgentSample.QwenLanguage.EN.ordinal)
            scenario.onActivity {
                assertEquals(AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS.displayName,
                    it.findViewById<Spinner>(R.id.voiceAgentVoiceModel).selectedItem)
                for (id in listOf(R.id.voiceAgentVoiceQuantization, R.id.voiceAgentSpeechQuantization)) {
                    assertEquals("INT8 (CPU)", it.findViewById<Spinner>(id).selectedItem)
                }
                for (id in listOf(R.id.voiceAgentVoiceBackend, R.id.voiceAgentSpeechBackend)) {
                    assertFalse(it.findViewById<Spinner>(id).selectedItem.toString().contains("(NPU)"))
                }
            }
            VoiceNpuModel.of(VoiceModelType.QWEN3_TTS_STREAMING)?.let { npu ->
                scenario.onActivity {
                    val backend = it.findViewById<Spinner>(R.id.voiceAgentVoiceBackend)
                    assertTrue(backend.getItemAtPosition(backend.count - 1).toString().contains("${npu.backend} (NPU)"))
                    backend.setSelection(backend.count - 1)
                }
                InstrumentationRegistry.getInstrumentation().waitForIdleSync()
                scenario.onActivity {
                    assertEquals(QuantizationMode.NONE, it.findViewById<Spinner>(R.id.voiceAgentVoiceQuantization).quantizationMode)
                    assertEquals(QuantizationMode.INT8, it.findViewById<Spinner>(R.id.voiceAgentSpeechQuantization).quantizationMode)
                }
            }
        }
    }
}
