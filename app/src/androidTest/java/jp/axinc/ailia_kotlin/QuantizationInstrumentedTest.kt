package jp.axinc.ailia_kotlin

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import axip.ailia.Ailia
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class QuantizationInstrumentedTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Before fun setup() {
        System.loadLibrary("ailia")
        Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
    }

    @Test fun whisperTinyTranscribesWithAndWithoutQuantization() {
        val speech = AiliaSpeechSample(ModelDownloader.modelDirectory(context))
        val wav = AudioUtil().loadRawAudio(context.resources.openRawResource(R.raw.demo))
        try {
            assertTrue(speech.downloadModel(SpeechModelType.WHISPER_TINY))
            speech.language = "auto"
            for (mode in QuantizationMode.values()) {
                speech.quantizationMode = mode
                assertTrue("Whisper Tiny $mode", speech.initializeSpeech(0))
                val lines = speech.process(wav.audioData, wav.channels, wav.sampleRate)
                assertTrue("Whisper Tiny $mode", lines.any { it.isNotBlank() })
            }
        } finally {
            speech.releaseSpeech()
        }
    }

    @Test fun v2ProSynthesizesWithAndWithoutQuantization() {
        val voice = AiliaVoiceSample(ModelDownloader.modelDirectory(context)).apply {
            modelType = VoiceModelType.GPT_SOVITS_V2_PRO
            chineseBertEnabled = false
            g2pwEnabled = false
        }
        val ref = AudioUtil().loadRawAudio(context.resources.openRawResource(R.raw.reference_audio_girl))
        try {
            for (mode in QuantizationMode.values()) {
                voice.quantizationMode = mode
                assertTrue("V2-Pro $mode", voice.initializeVoice(0))
                assertTrue(voice.setReferenceAudio(ref.audioData, ref.channels, ref.sampleRate,
                    "水をマレーシアから買わなくてはならない。", "ja"))
                assertTrue(voice.synthesizeText("こんにちは。", "ja", autoPlay = false) >= 0)
                val pcm = checkNotNull(voice.lastAudioData)
                assertTrue("V2-Pro $mode", pcm.all { it.isFinite() } && pcm.any { it > 0.001f })
            }
        } finally {
            voice.releaseVoice()
        }
    }

    /** Exercise the agent's reference export, resident decoder, recognition and reply without microphone or playback. */
    @Test fun voiceAgentInt8RoundTrip() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("voiceAgentNative") == "true")
        val models = VoiceAgentModels(context)
        val config = AiliaVoiceAgentSample.Config(
            speechEnvId = 0, speechNpu = false, llmBackend = LLMBackend.NPU, voiceEnvId = 0,
            speechModelType = args.getString("voiceAgentSpeechModel")?.let { SpeechModelType.valueOf(it) }
                ?: SpeechModelType.SENSEVOICE_SMALL,
            speechQuantization = QuantizationMode.INT8, voiceQuantization = QuantizationMode.INT8,
        )
        try {
            models.prepare(config, {}) { _, _, _ -> }
            val query = models.synthesize("一足す一はいくつですか。") {}
            models.startListening({})
            models.pushSpeech(query.audioData, query.channels, query.sampleRate)
            val input = models.finishRecognition {}
            assertTrue(input, input.isNotBlank())
            val reply = models.generateResponse(input, {}, {}, { error("Unexpected camera request") }, {}) {}
            assertTrue(reply, reply.contains("2") || reply.contains("二"))
            val output = models.synthesize(reply) {}
            assertTrue(output.audioData.any { it > 0.001f })
        } finally {
            models.release()
        }
    }
}
