package jp.axinc.ailia_kotlin

import android.os.Bundle
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import axip.ailia.Ailia
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

/** Run on a device with cached models using -e quantizationBenchmark true. */
@RunWith(AndroidJUnit4::class)
class QuantizationBenchmarkTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private val directory = ModelDownloader.modelDirectory(context)
    private val modes = QuantizationMode.values().toList().let {
        if (InstrumentationRegistry.getArguments().getString("int8First") == "true") it.reversed() else it
    }

    @Before fun setup() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("quantizationBenchmark") == "true")
        System.loadLibrary("ailia")
        Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
    }

    private fun audio(id: Int) = AudioUtil().loadRawAudio(context.resources.openRawResource(id))

    // Exclude download, model initialization, reference analysis and one warm-up.
    // Report the audio duration too, since synthesis can produce different lengths.
    private fun measure(model: String, mode: QuantizationMode, run: () -> Double) {
        repeat(4) { index ->
            val start = System.nanoTime()
            val audioMs = run()
            val elapsedMs = (System.nanoTime() - start) / 1_000_000.0
            check(audioMs > 0)
            instrumentation.sendStatus(2, Bundle().apply {
                putString("benchmark", "$model $mode $index $elapsedMs $audioMs")
            })
        }
    }

    @Test fun whisperTiny() = recognize(SpeechModelType.WHISPER_TINY)
    @Test fun whisperMedium() = recognize(SpeechModelType.WHISPER_MEDIUM)

    private fun recognize(type: SpeechModelType) {
        val wav = audio(R.raw.demo)
        val speech = AiliaSpeechSample(directory)
        check(speech.downloadModel(type))
        speech.language = "auto"
        for (mode in modes) {
            try {
                speech.quantizationMode = mode
                check(speech.initializeSpeech(QuantizationMode.CPU_ENV_ID))
                measure(type.name, mode) {
                    check(speech.process(wav.audioData, wav.channels, wav.sampleRate).isNotEmpty())
                    wav.audioData.size * 1000.0 / wav.channels / wav.sampleRate
                }
            } finally {
                speech.releaseSpeech()
            }
        }
    }

    @Test fun v2Pro() = synthesize(VoiceModelType.GPT_SOVITS_V2_PRO)
    @Test fun distillTiny() = synthesize(VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_TINY)

    private fun synthesize(type: VoiceModelType) {
        val ref = audio(R.raw.reference_audio_girl)
        val voice = AiliaVoiceSample(directory).apply {
            modelType = type
            chineseBertEnabled = false
            g2pwEnabled = false
            vitsGe = type == VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_TINY
        }
        fun setReference() {
            check(voice.setReferenceAudio(ref.audioData, ref.channels, ref.sampleRate,
                "水をマレーシアから買わなくてはならない。", "ja"))
        }
        val referenceData = if (voice.vitsGe) {
            // Match Voice Agent's split model and reuse the same reference for both modes.
            voice.v2ProGraphs = AiliaVoiceSample.V2ProGraphs.REFERENCE_EXPORT
            try {
                check(voice.initializeVoice(QuantizationMode.CPU_ENV_ID))
                setReference()
                voice.getReferenceData()
            } finally {
                voice.releaseVoice()
            }
        } else null
        for (mode in modes) {
            try {
                voice.quantizationMode = mode
                if (referenceData != null) voice.v2ProGraphs = AiliaVoiceSample.V2ProGraphs.REFERENCE_DATA
                check(voice.initializeVoice(QuantizationMode.CPU_ENV_ID))
                if (referenceData != null) voice.setReferenceData(referenceData) else setReference()
                measure(type.name, mode) {
                    check(voice.synthesizeText("こんにちは。今日はいい天気ですね。", "ja", autoPlay = false) >= 0)
                    checkNotNull(voice.lastAudioData).size * 1000.0 / voice.lastAudioChannels / voice.lastAudioSampleRate
                }
            } finally {
                voice.releaseVoice()
            }
        }
    }
}
