package jp.axinc.ailia_kotlin

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class QnnSupportTest {
    @Test fun onnxLabelsOnlyIncludeSelectableAccelerators() {
        val cpuAndGpu = listOf("CPU", "CPU-OpenBlas", "VulkanDNN", "QNN-GPU_QTI_AISW")
        assertNull(onnxNpuLabel(emptyList(), fp16Supported = true))
        assertNull(onnxNpuLabel(cpuAndGpu, fp16Supported = true))
        val htp = cpuAndGpu + "QNN-HTP_QTI_AISW"
        assertEquals("QNN", onnxNpuLabel(htp, QnnSupport.isFp16SupportedSoc("sm8475")))
        assertNull(onnxNpuLabel(htp, QnnSupport.isFp16SupportedSoc("sm8735")))
        assertNull(onnxNpuLabel(htp, QnnSupport.isFp16SupportedSoc("sm7635")))
        assertEquals("Neuron", onnxNpuLabel(cpuAndGpu + "MediaTek-Neuron", fp16Supported = false))
    }

    @Test
    fun `FP16 non capable SoC disables the ailia SDK QNN environment`() {
        assertFalse(QnnSupport.isFp16SupportedSoc("sm7635"))
    }

    @Test
    fun `FP16 capable SoC keeps the QNN environment selectable`() {
        assertTrue(QnnSupport.isFp16SupportedSoc("sm8475"))
        assertTrue(QnnSupport.isFp16SupportedSoc("sm8550"))
        assertTrue(QnnSupport.isFp16SupportedSoc("sm8650"))
        assertTrue(QnnSupport.isFp16SupportedSoc("sm8750"))
    }

    @Test
    fun `FP16 support does not follow the Hexagon version`() {
        // v73でもsm8550は対応、sm7635 / sm8635 は非対応。v69でもsm7475は非対応。
        assertTrue(QnnSupport.isFp16SupportedSoc("sm8550"))
        assertFalse(QnnSupport.isFp16SupportedSoc("sm8635"))
        assertFalse(QnnSupport.isFp16SupportedSoc("sm8735"))
        assertTrue(QnnSupport.isFp16SupportedSoc("sm8475"))
        assertFalse(QnnSupport.isFp16SupportedSoc("sm7475"))
    }

    @Test
    fun `unknown or missing SoC keeps the previous behaviour`() {
        assertTrue(QnnSupport.isFp16SupportedSoc(null))
        assertTrue(QnnSupport.isFp16SupportedSoc("sm9999"))
    }

    @Test
    fun `converted models are named after the SoC`() {
        assertEquals(
            "gemma4-e2b-sm8475-fp16-mtp.qnn",
            QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_4_E2B, format = QnnSupport.QnnModelFormat.V1_5_1),
        )
        assertEquals(
            "gemma4-e2b-sm7635-int16-mmproj.qnn",
            QnnSupport.llmQnnFileName("sm7635", LLMModelType.GEMMA_4_E2B, QnnSupport.QnnLlmFile.MMPROJ, format = QnnSupport.QnnModelFormat.V1_5_1),
        )
        assertEquals(
            "gemma4-e2b-sm8475-fp16-mmproj.qnn",
            QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_4_E2B, QnnSupport.QnnLlmFile.MMPROJ, format = QnnSupport.QnnModelFormat.V1_5_1),
        )
    }

    @Test
    fun `MTP assistants match the SoC and precision of the target model`() {
        assertEquals(
            "gemma4-e2b-sm8475-fp16-mtp-assistant.qnn",
            QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_4_E2B, QnnSupport.QnnLlmFile.MTP_ASSISTANT, format = QnnSupport.QnnModelFormat.V1_5_1),
        )
        assertEquals(
            "gemma4-e4b-sm7635-int16-mtp-assistant.qnn",
            QnnSupport.llmQnnFileName("sm7635", LLMModelType.GEMMA_4_E4B, QnnSupport.QnnLlmFile.MTP_ASSISTANT, format = QnnSupport.QnnModelFormat.V1_5_1),
        )
    }

    @Test
    fun `v1_6_0 format is saved under a versioned name and downloaded from v1_6_0`() {
        val format = QnnSupport.QnnModelFormat.V1_6_0
        val model = QnnSupport.llmQnnFileName("sm7635", LLMModelType.GEMMA_4_E4B, format = format)
        assertEquals("gemma4-e4b-sm7635-int16-mtp-v1.6.0.qnn", model)
        assertEquals(
            "https://storage.googleapis.com/ailia-models/gemma/qnn/v1.6.0/gemma4-e4b-sm7635-int16-mtp.qnn",
            ModelDownloader.npuLLMModelSpec(model!!).url,
        )
        val assistant = QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_4_E2B, QnnSupport.QnnLlmFile.MTP_ASSISTANT, format)
        assertEquals("gemma4-e2b-sm8475-fp16-mtp-assistant-v1.6.0.qnn", assistant)
        assertEquals(
            "https://storage.googleapis.com/ailia-models/gemma/qnn/v1.6.0/gemma4-e2b-sm8475-fp16-mtp-assistant.qnn",
            ModelDownloader.npuLLMModelSpec(assistant!!).url,
        )
        assertEquals(
            "https://storage.googleapis.com/ailia-models/gemma/qnn/v1.5.1/gemma4-e4b-sm7635-int16-mtp.qnn",
            ModelDownloader.npuLLMModelSpec("gemma4-e4b-sm7635-int16-mtp.qnn").url,
        )
    }

    @Test
    fun `v1_5_0 format uses the previous target model without an MTP assistant`() {
        val format = QnnSupport.QnnModelFormat.V1_5_0
        assertEquals(
            "gemma4-e2b-sm8475.qnn",
            QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_4_E2B, format = format),
        )
        assertEquals(
            "gemma4-e2b-sm8475-mmproj.qnn",
            QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_4_E2B, QnnSupport.QnnLlmFile.MMPROJ, format),
        )
        assertNull(
            QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_4_E2B, QnnSupport.QnnLlmFile.MTP_ASSISTANT, format),
        )
    }

    @Test
    fun `sm8735 offers only the published Gemma 4 v1_6_0 packages`() {
        val files = mapOf(
            QnnSupport.QnnLlmFile.MODEL to "mtp",
            QnnSupport.QnnLlmFile.MTP_ASSISTANT to "mtp-assistant",
            QnnSupport.QnnLlmFile.MMPROJ to "mmproj",
        )
        for ((type, size) in mapOf(LLMModelType.GEMMA_4_E2B to "e2b", LLMModelType.GEMMA_4_E4B to "e4b")) {
            for ((file, suffix) in files) {
                val name = QnnSupport.llmQnnFileName("sm8735", type, file, QnnSupport.QnnModelFormat.V1_6_0)
                val stem = "gemma4-$size-sm8735-int16-$suffix"
                assertEquals("$stem-v1.6.0.qnn", name)
                assertEquals("https://storage.googleapis.com/ailia-models/gemma/qnn/v1.6.0/$stem.qnn",
                    ModelDownloader.npuLLMModelSpec(requireNotNull(name)).url)
                assertNull(QnnSupport.llmQnnFileName("sm8735", type, file, QnnSupport.QnnModelFormat.V1_5_0))
                assertNull(QnnSupport.llmQnnFileName("sm8735", type, file, QnnSupport.QnnModelFormat.V1_5_1))
            }
        }
    }

    @Test
    fun `Gemma 4 E4B v1_5_1 runs on sm7635 but not sm8475`() {
        assertEquals(
            "gemma4-e4b-sm7635-int16-mtp.qnn",
            QnnSupport.llmQnnFileName("sm7635", LLMModelType.GEMMA_4_E4B, format = QnnSupport.QnnModelFormat.V1_5_1),
        )
        assertEquals(
            "gemma4-e4b-sm7635-int16-mmproj.qnn",
            QnnSupport.llmQnnFileName("sm7635", LLMModelType.GEMMA_4_E4B, QnnSupport.QnnLlmFile.MMPROJ, format = QnnSupport.QnnModelFormat.V1_5_1),
        )
        // Hexagon v69はContext Binaryの2GB制約のためE4BをQNNで使わない
        assertNull(QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_4_E4B, format = QnnSupport.QnnModelFormat.V1_5_1))
    }

    @Test
    fun `models without a converted file are not offered on QNN`() {
        // Gemma 2は変換済みモデルがない
        assertNull(QnnSupport.llmQnnFileName("sm8475", LLMModelType.GEMMA_2_2B, format = QnnSupport.QnnModelFormat.V1_5_1))
        // モデルを公開していないSoC
        assertNull(QnnSupport.llmQnnFileName("sm8650", LLMModelType.GEMMA_4_E2B, format = QnnSupport.QnnModelFormat.V1_5_1))
        assertNull(QnnSupport.llmQnnFileName(null, LLMModelType.GEMMA_4_E2B))
    }

    @Test
    fun `LLM graph switching defaults on only for image and audio screens on sm8475`() {
        // VLM / ALM
        assertTrue(QnnSupport.defaultLlmQnnGraphSwitching("sm8475", mediaInput = true))
        assertFalse(QnnSupport.defaultLlmQnnGraphSwitching("sm7635", mediaInput = true))
        assertFalse(QnnSupport.defaultLlmQnnGraphSwitching(null, mediaInput = true))
        // LLM / Tool Useは文字だけなのでグラフを常駐させる
        assertFalse(QnnSupport.defaultLlmQnnGraphSwitching("sm8475", mediaInput = false))
        assertFalse(QnnSupport.defaultLlmQnnGraphSwitching("sm7635", mediaInput = false))
    }

    @Test
    fun `Voice Agent keeps the NPU for Gemma only on sm8475`() {
        assertTrue(QnnSupport.voiceAgentLlmOnlyNpu("sm8475"))
        assertFalse(QnnSupport.voiceAgentLlmOnlyNpu("sm7635"))
        assertFalse(QnnSupport.voiceAgentLlmOnlyNpu("mt6991"))
        assertFalse(QnnSupport.voiceAgentLlmOnlyNpu(null))
    }

    @Test
    fun `Voice Agent drops the photo tool only for Gemma on the sm8475 NPU`() {
        assertFalse(QnnSupport.voiceAgentPhotoSupported("sm8475", LLMBackend.NPU))
        assertTrue(QnnSupport.voiceAgentPhotoSupported("sm8475", LLMBackend.CPU))
        assertTrue(QnnSupport.voiceAgentPhotoSupported("sm7635", LLMBackend.NPU))
        assertTrue(QnnSupport.voiceAgentPhotoSupported("mt6991", LLMBackend.NPU))
        assertTrue(QnnSupport.voiceAgentPhotoSupported(null, LLMBackend.NPU))
    }

    @Test
    fun voiceAgentGraphSwitchingDefaultsOffOnlyOnSm8735() {
        assertFalse(QnnSupport.defaultVoiceAgentQnnGraphSwitching("sm8735"))
        for (soc in listOf("sm7635", "sm8475", "sm8735p", null)) {
            assertTrue(QnnSupport.defaultVoiceAgentQnnGraphSwitching(soc))
        }
    }

    @Test
    fun `sm8735 uses the published INT16 Whisper packages`() {
        val models = mapOf(
            SpeechModelType.WHISPER_TINY to "tiny",
            SpeechModelType.WHISPER_BASE to "base",
            SpeechModelType.WHISPER_SMALL to "small",
            SpeechModelType.WHISPER_MEDIUM to "medium",
            SpeechModelType.WHISPER_LARGE_V3 to "large-v3",
            SpeechModelType.WHISPER_LARGE_V3_TURBO to "large-v3-turbo",
        )
        for ((type, size) in models) {
            val name = requireNotNull(QnnSupport.speechQnnFileName("sm8735", type))
            assertEquals("https://storage.googleapis.com/ailia-models/whisper/qnn/v1.6.0/whisper-$size-sm8735-int16.qnn",
                ModelDownloader.npuSpeechModelSpec(name).url)
        }
        assertNull(QnnSupport.speechQnnFileName("sm8735", SpeechModelType.SENSEVOICE_SMALL))
    }

    @Test
    fun `Whisper Small, Medium, Large V3 and Large V3 Turbo run on QNN`() {
        assertEquals(
            "whisper-small-sm7635-int16.qnn",
            QnnSupport.speechQnnFileName("sm7635", SpeechModelType.WHISPER_SMALL),
        )
        assertEquals(
            "whisper-large-v3-sc8380xp-int16.qnn",
            QnnSupport.speechQnnFileName("sc8380xp", SpeechModelType.WHISPER_LARGE_V3),
        )
        assertEquals(
            "whisper-large-v3-sm8475-int16.qnn",
            QnnSupport.speechQnnFileName("sm8475", SpeechModelType.WHISPER_LARGE_V3),
        )
        assertTrue(QnnSupport.defaultSpeechQnnGraphSwitching("sm8475", SpeechModelType.WHISPER_LARGE_V3))
        assertFalse(QnnSupport.defaultSpeechQnnGraphSwitching("sm7635", SpeechModelType.WHISPER_LARGE_V3))
        assertFalse(QnnSupport.defaultSpeechQnnGraphSwitching("sm8475", SpeechModelType.WHISPER_LARGE_V3_TURBO))
        assertFalse(QnnSupport.defaultSpeechQnnGraphSwitching(null, SpeechModelType.WHISPER_LARGE_V3))
        assertNull(QnnSupport.speechQnnFileName("qcs6490", SpeechModelType.WHISPER_LARGE_V3))
        assertNull(QnnSupport.speechQnnFileName("sm7635", SpeechModelType.WHISPER_TINY))
        assertEquals(
            "whisper-large-v3-turbo-sm7635-int16.qnn",
            QnnSupport.speechQnnFileName("sm7635", SpeechModelType.WHISPER_LARGE_V3_TURBO),
        )
        assertEquals(
            "whisper-medium-sm7635-int16.qnn",
            QnnSupport.speechQnnFileName("sm7635", SpeechModelType.WHISPER_MEDIUM),
        )
        assertEquals(
            "whisper-medium-sm8475-int16.qnn",
            QnnSupport.speechQnnFileName("sm8475", SpeechModelType.WHISPER_MEDIUM),
        )
        assertEquals(
            "whisper-large-v3-turbo-qcs6490-int16.qnn",
            QnnSupport.speechQnnFileName("qcs6490", SpeechModelType.WHISPER_LARGE_V3_TURBO),
        )
        assertNull(QnnSupport.speechQnnFileName("sm8650", SpeechModelType.WHISPER_LARGE_V3_TURBO))
        assertNull(QnnSupport.speechQnnFileName("sm7635", SpeechModelType.SENSEVOICE_SMALL))
        assertNull(QnnSupport.speechQnnFileName(null, SpeechModelType.WHISPER_LARGE_V3_TURBO))
    }

    @Test
    fun npuEnvironmentNamesCoverQnnAndNeuron() {
        assertTrue(QnnSupport.isQnnEnvironmentName("QNN-HTP_QTI_AISW"))
        assertFalse(QnnSupport.isNeuronEnvironmentName("QNN-HTP_QTI_AISW"))
        assertTrue(QnnSupport.isNeuronEnvironmentName("MediaTek-Neuron"))
        assertFalse(QnnSupport.isQnnEnvironmentName("MediaTek-Neuron"))
        assertTrue(QnnSupport.isNpuEnvironmentName("QNN-HTP_QTI_AISW"))
        assertTrue(QnnSupport.isNpuEnvironmentName("MediaTek-Neuron"))
        assertFalse(QnnSupport.isNpuEnvironmentName("CPU-OpenBlas"))
        assertFalse(QnnSupport.isNpuEnvironmentName("VulkanDNN-Mali-G925-Immortalis MC12 (FP32)"))
    }
}
