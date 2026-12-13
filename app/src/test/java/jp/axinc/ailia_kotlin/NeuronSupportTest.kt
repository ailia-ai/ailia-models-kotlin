package jp.axinc.ailia_kotlin

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class NeuronSupportTest {
    @Test
    fun `mt6991 uses the ailia Speech 1_7_0 Neuron packages`() {
        assertEquals("whisper-tiny-mt6991-int16.neuron",
            NeuronSupport.speechNeuronFileName("mt6991", SpeechModelType.WHISPER_TINY))
        assertEquals("whisper-medium-mt6991-int16.neuron",
            NeuronSupport.speechNeuronFileName("mt6991", SpeechModelType.WHISPER_MEDIUM))
        assertEquals("whisper-large-v3-turbo-mt6991-int16.neuron",
            NeuronSupport.speechNeuronFileName("mt6991", SpeechModelType.WHISPER_LARGE_V3_TURBO))
    }

    @Test
    fun `other SoCs and non Whisper models have no Neuron package`() {
        assertNull(NeuronSupport.speechNeuronFileName("mt8371", SpeechModelType.WHISPER_TINY))
        assertNull(NeuronSupport.speechNeuronFileName("sm8475", SpeechModelType.WHISPER_TINY))
        assertNull(NeuronSupport.speechNeuronFileName(null, SpeechModelType.WHISPER_TINY))
        assertNull(NeuronSupport.speechNeuronFileName("mt6991", SpeechModelType.SENSEVOICE_SMALL))
    }

    @Test
    fun `Neuron packages are downloaded from the neuron_adapter directory`() {
        assertEquals(
            "https://storage.googleapis.com/ailia-models/whisper/neuron_adapter/v1.7.0/whisper-base-mt6991-int16.neuron",
            ModelDownloader.npuSpeechModelSpec("whisper-base-mt6991-int16.neuron").url,
        )
        assertEquals(
            "https://storage.googleapis.com/ailia-models/whisper/qnn/v1.6.0/whisper-small-sm7635-int16.qnn",
            ModelDownloader.npuSpeechModelSpec("whisper-small-sm7635-int16.qnn").url,
        )
    }

    @Test
    fun `mt6991 uses the ailia LLM 1_6_0 Neuron packages for Gemma 4`() {
        assertEquals("gemma4-e2b-mt6991-int16-mtp.neuron",
            NeuronSupport.llmNeuronFileName("mt6991", LLMModelType.GEMMA_4_E2B))
        assertEquals("gemma4-e4b-mt6991-int16-mtp-assistant.neuron",
            NeuronSupport.llmNeuronFileName("mt6991", LLMModelType.GEMMA_4_E4B, QnnSupport.QnnLlmFile.MTP_ASSISTANT))
        assertEquals("gemma4-e2b-mt6991-int16-mmproj.neuron",
            NeuronSupport.llmNeuronFileName("mt6991", LLMModelType.GEMMA_4_E2B, QnnSupport.QnnLlmFile.MMPROJ))
        assertNull(NeuronSupport.llmNeuronFileName("mt6991", LLMModelType.GEMMA_2_2B))
        assertNull(NeuronSupport.llmNeuronFileName("mt8371", LLMModelType.GEMMA_4_E4B))
        assertNull(NeuronSupport.llmNeuronFileName(null, LLMModelType.GEMMA_4_E2B))
    }

    @Test
    fun `LLM Neuron packages are downloaded from the neuron_adapter directory`() {
        assertEquals(
            "https://storage.googleapis.com/ailia-models/gemma/neuron_adapter/v1.6.0/gemma4-e2b-mt6991-int16-mtp.neuron",
            ModelDownloader.npuLLMModelSpec("gemma4-e2b-mt6991-int16-mtp.neuron").url,
        )
        assertEquals(
            "https://storage.googleapis.com/ailia-models/gemma/qnn/v1.5.1/gemma4-e2b-sm8475-fp16-mtp.qnn",
            ModelDownloader.npuLLMModelSpec("gemma4-e2b-sm8475-fp16-mtp.qnn").url,
        )
    }

    @Test
    fun `GPT-SoVITS V2-Pro uses the NPU packages on sm7635 and mt6991`() {
        val qnn = VoiceNpuModel.of("sm7635", VoiceModelType.GPT_SOVITS_V2_PRO)
        assertEquals(listOf("t2s_fsdec_sm7635_int16.qnn", "t2s_sdec_sm7635_int16.qnn", "vits_sm7635_int16.qnn"),
            qnn?.fileNames)
        assertEquals("QNN sm7635", qnn?.label)
        assertEquals(true, qnn?.isQnn)
        val neuron = VoiceNpuModel.of("mt6991", VoiceModelType.GPT_SOVITS_V2_PRO)
        assertEquals(listOf("t2s_fsdec_mt6991_int16.neuron", "t2s_sdec_mt6991_int16.neuron", "vits_mt6991_int16.neuron"),
            neuron?.fileNames)
        assertEquals("Neuron mt6991", neuron?.label)
        assertEquals(false, neuron?.isQnn)
        assertNull(VoiceNpuModel.of("sm7635", VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_BASE))
        assertNull(VoiceNpuModel.of("sm8475", VoiceModelType.GPT_SOVITS_V2_PRO))
        assertNull(VoiceNpuModel.of(null, VoiceModelType.GPT_SOVITS_V2_PRO))
    }

    @Test
    fun voiceGeVitsFileNames() {
        val neuron = VoiceNpuModel.of("mt6991", VoiceModelType.GPT_SOVITS_V2_PRO)
        assertEquals("vits_ge_mt6991_int16.neuron", neuron?.vitsGeFileName)
        assertEquals(listOf("t2s_fsdec_mt6991_int16.neuron", "t2s_sdec_mt6991_int16.neuron", "vits_ge_mt6991_int16.neuron"),
            neuron?.fileNames(vitsGe = true))
        assertEquals("vits_ge_sm7635_int16.qnn", VoiceNpuModel.of("sm7635", VoiceModelType.GPT_SOVITS_V2_PRO)?.vitsGeFileName)
    }

    @Test
    fun `GPT-SoVITS NPU packages are downloaded next to the V2-Pro ONNX models`() {
        val qnn = ModelDownloader.npuVoiceModelSpec("t2s_fsdec_sm7635_int16.qnn")
        assertEquals("https://storage.googleapis.com/ailia-models/gpt-sovits-v2-pro/qnn/v1.7.0/t2s_fsdec_sm7635_int16.qnn", qnn.url)
        assertEquals("gpt-sovits-v2-pro/t2s_fsdec_sm7635_int16.qnn", qnn.fileName)
        assertEquals(
            "https://storage.googleapis.com/ailia-models/gpt-sovits-v2-pro/neuron_adapter/v1.7.0/t2s_fsdec_mt6991_int16.neuron",
            ModelDownloader.npuVoiceModelSpec("t2s_fsdec_mt6991_int16.neuron").url,
        )
    }
}
