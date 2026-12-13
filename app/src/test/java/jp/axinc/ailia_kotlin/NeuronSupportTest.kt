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
}
