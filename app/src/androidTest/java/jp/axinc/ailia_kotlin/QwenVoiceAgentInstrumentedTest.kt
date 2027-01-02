package jp.axinc.ailia_kotlin

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import axip.ailia.Ailia
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.util.concurrent.CancellationException

@RunWith(AndroidJUnit4::class)
class QwenVoiceAgentInstrumentedTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext
    private val args = InstrumentationRegistry.getArguments()

    @Before fun setup() {
        assumeTrue(args.getString("qwenVoiceAgent") == "true")
        System.loadLibrary("ailia")
        Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
    }

    @Test fun npuStreaming() = exerciseStream(npu = true)
    @Test fun int8Streaming() = exerciseStream(npu = false)

    @Test fun hiraganaStreaming() {
        val voice = AiliaVoiceSample(ModelDownloader.modelDirectory(context)).apply {
            modelType = VoiceModelType.QWEN3_TTS_STREAMING
            npuModel = checkNotNull(VoiceNpuModel.of(modelType))
            qwenHiraganaEnabled = true
        }
        try {
            assertTrue(voice.initializeVoice(0))
            val ref = AudioUtil().loadRawAudio(context.resources.openRawResource(R.raw.reference_audio_girl))
            assertTrue(voice.setReferenceAudio(ref.audioData, ref.channels, ref.sampleRate,
                "水をマレーシアから買わなくてはならない。", "ja"))
            // Neither 明智光秀 nor 東京 is in the list of selected words.
            val text = "徳川家康と豊臣秀吉は、戦国時代の武将です。"
            assertEquals("あけちみつひではとおきょお駅へ向かいました。", voice.qwenReading("明智光秀は東京駅へ向かいました。"))
            assertEquals("とくがわいえやすととよとみひでよし", voice.qwenReading("徳川家康と豊臣秀吉"))
            assertEquals("とおきょお・おおさか", voice.qwenReading("東京・大阪"))
            assertEquals("おだのぶながのさいごとぼおほん。", voice.qwenReading("織田信長の最期と謀反。"))
            assertEquals("あけちみつひでのむほん。", voice.qwenReading("明智光秀の謀反。"))
            assertEquals("天下統一をめざして", voice.qwenReading("天下統一を目指して"))
            assertEquals("流行っている。", voice.qwenReading("流行っている。"))
            assertEquals("としつきをさしています。", voice.qwenReading("年月を指しています。"))
            assertEquals("りゅうこおをさかのぼる。", voice.qwenReading("流行を遡る。"))
            assertEquals("せんきゅうひゃくさんじゅうねんにおおさかへ行く。", voice.qwenReading("1930年に大阪へ行く。"))
            assertEquals("料金はせんきゅうひゃくはちじゅうえんです。", voice.qwenReading("料金は1,980円です。"))
            assertEquals("Hello 1930!", voice.qwenReading("Hello 1930!"))
            assertTrue(voice.synthesizeStreaming(text, "ja", autoPlay = false, simulateDeltas = true) >= 0)
            val samples = checkNotNull(voice.lastAudioData)
            assertTrue(samples.size > 24000 && samples.all { it.isFinite() } && samples.any { it != 0f })
            Log.i("QwenVoiceTest", "backend=${voice.npuModel?.label} samples=${samples.size}")
        } finally {
            voice.releaseVoice()
        }
    }

    private fun exerciseStream(npu: Boolean) {
        val voice = AiliaVoiceSample(ModelDownloader.modelDirectory(context)).apply {
            modelType = VoiceModelType.QWEN3_TTS_STREAMING
            if (npu) npuModel = checkNotNull(VoiceNpuModel.of(modelType))
            else quantizationMode = QuantizationMode.INT8
            qnnGraphSwitching = npuModel?.isQnn == true
        }
        val ref = AudioUtil().loadRawAudio(context.resources.openRawResource(R.raw.reference_audio_girl))
        try {
            assertTrue(voice.initializeVoice(0))
            assertTrue(voice.setReferenceAudio(ref.audioData, ref.channels, ref.sampleRate,
                "水をマレーシアから買わなくてはならない。", "ja"))
            // Interrupt after the first PCM chunk, then reuse this same instance.
            try {
                val parts = listOf("明日の天気は、", "晴れです。").iterator()
                voice.streamQwen3("ja", { if (parts.hasNext()) parts.next() else null }, {}) {
                    throw CancellationException()
                }
                fail("No PCM before cancellation")
            } catch (_: CancellationException) {}
            for (language in AiliaVoiceAgentSample.QwenLanguage.values()) {
                val parts = if (language == AiliaVoiceAgentSample.QwenLanguage.EN)
                    listOf("Hello. ", "The weather ", "is nice today.").iterator()
                else listOf("こんにちは。", "今日は、", "いい天気ですね。").iterator()
                val text = VoiceAgentQwenText(language) { if (parts.hasNext()) parts.next() else null }
                var chunks = 0
                var samples = 0
                voice.streamQwen3(language.code, text::read, {}) {
                    assertEquals(24000, it.sampleRate)
                    assertEquals(1, it.channels)
                    assertTrue(it.audioData.all { value -> value.isFinite() })
                    samples += it.audioData.size
                    chunks++
                }
                Log.i("QwenVoiceTest", "npu=$npu language=$language chunks=$chunks samples=$samples")
                assertTrue(chunks > 1)
                assertTrue(samples > 24000)
            }
        } finally {
            voice.releaseVoice()
        }
    }

    /** Exercise Gemma and the real AudioTrack with synthetic input and silent playback. */
    @Test fun agentRoundTrip() {
        val npu = args.getString("qwenNpu") == "true"
        val speechNpu = args.getString("speechNpu") == "true"
        val models = VoiceAgentModels(context)
        val config = AiliaVoiceAgentSample.Config(
            speechEnvId = 0, speechNpu = speechNpu, llmBackend = LLMBackend.NPU, voiceEnvId = 0,
            speechModelType = if (speechNpu) SpeechModelType.WHISPER_MEDIUM else SpeechModelType.SENSEVOICE_SMALL,
            speechQuantization = if (speechNpu) QuantizationMode.NONE else QuantizationMode.INT8,
            llmModelType = LLMModelType.GEMMA_4_E2B,
            synthesisModel = AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS, voiceNpu = npu,
            voiceQuantization = if (npu || args.getString("qwenInt8") == "false") QuantizationMode.NONE
                else QuantizationMode.INT8,
        )
        try {
            models.prepare(config, {}) { _, _, _ -> }
            val query = models.synthesize("こんにちは。") {}
            models.startListening({})
            models.pushSpeech(query.audioData, query.channels, query.sampleRate)
            val input = models.finishRecognition {}
            assertTrue(input.isNotBlank())
            var samples = 0
            var chunks = 0
            val stream = models.responseSpeech({}, { _, _ -> fail("Unexpected phrase playback") }) { source, check ->
                val playback = VoiceAgentQwenPlayback(source, config.qwenStartBufferMs)
                fun silentChunk(audio: AudioUtil.WavFileData): AudioUtil.WavFileData {
                    assertTrue(audio.audioData.all { it.isFinite() })
                    samples += audio.audioData.size
                    chunks++
                    return audio.copy(audioData = FloatArray(audio.audioData.size))
                }
                VoiceAgentPlayer().playStream(silentChunk(playback.awaitStart()), { playback.next()?.let(::silentChunk) },
                    check, waitingForAudio = { playback.waitingForAudio }) {}
            }
            stream.use {
                val reply = models.generateResponse(input, it::checkRunning, {}, { error("Unexpected camera request") },
                    {}, onSpeechText = it::update) {}
                assertTrue(reply, reply.isNotBlank())
                it.finish()
            }
            Log.i("QwenVoiceTest", "Agent npu=$npu input=$input chunks=$chunks samples=$samples")
            assertTrue(chunks > 1)
            assertTrue(samples > 24000)
        } finally {
            models.release()
        }
    }
}
