package jp.axinc.ailia_kotlin

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.os.SystemClock
import android.view.ContextThemeWrapper
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.RadioGroup
import android.widget.Spinner
import android.widget.TextView
import androidx.core.app.LocaleManagerCompat
import androidx.test.core.app.ActivityScenario
import androidx.appcompat.widget.SwitchCompat
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.util.concurrent.CancellationException
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sin

@RunWith(AndroidJUnit4::class)
class VoiceAgentInstrumentedTest {
    private val instrumentation get() = InstrumentationRegistry.getInstrumentation()

    private val synthesisModel get() = InstrumentationRegistry.getArguments().getString("voiceAgentSynthesisModel")
        ?.let { AiliaVoiceAgentSample.SynthesisModel.valueOf(it.uppercase()) } ?: AiliaVoiceAgentSample.defaultSynthesisModel()
    private val testLlmModel get() = InstrumentationRegistry.getArguments().getString("voiceAgentLlmModel")
        ?.let { LLMModelType.valueOf(it) } ?: AiliaVoiceAgentSample.defaultLlmModel()

    private val uiStrings get() = instrumentation.targetContext.resources
    private val japaneseOs get() = LocaleManagerCompat.getSystemLocales(instrumentation.targetContext)[0]?.language == "ja"

    @Test fun scrollingBackPausesTranscriptFollowingUntilNextTurn() {
        instrumentation.runOnMainSync {
            val context = ContextThemeWrapper(instrumentation.targetContext, R.style.Theme_Ailiakotlin)
            val session = LayoutInflater.from(context).inflate(R.layout.voice_agent_session, null)
            val scroll = session.findViewById<VoiceAgentTranscriptView>(R.id.voiceAgentTranscriptScroll)
            val output = session.findViewById<TextView>(R.id.voiceAgentOutput)
            val size = View.MeasureSpec.makeMeasureSpec(600, View.MeasureSpec.EXACTLY)
            fun render(lines: Int) {
                output.text = (1..lines).joinToString("\n") { "回答の $it 行目" }
                scroll.measure(size, size)
                scroll.layout(0, 0, 600, 600)
            }
            fun gesture(drag: Boolean) {
                val down = SystemClock.uptimeMillis()
                fun touch(action: Int, y: Float, elapsed: Long) {
                    val event = MotionEvent.obtain(down, down + elapsed, action, 200f, y, 0)
                    try { scroll.dispatchTouchEvent(event) } finally { event.recycle() }
                }
                touch(MotionEvent.ACTION_DOWN, 100f, 0)
                if (drag) {
                    touch(MotionEvent.ACTION_MOVE, 250f, 40)
                    touch(MotionEvent.ACTION_MOVE, 450f, 80)
                    // End the drag without a fling so we can check the exact reading position.
                    touch(MotionEvent.ACTION_CANCEL, 450f, 100)
                } else touch(MotionEvent.ACTION_UP, 100f, 40)
            }

            render(40)
            assertTrue(scroll.scrollY > 0)
            assertFalse(scroll.canScrollVertically(1))
            gesture(drag = false)
            render(45)
            assertFalse(scroll.canScrollVertically(1))
            gesture(drag = true)
            val readingPosition = scroll.scrollY
            assertTrue(scroll.canScrollVertically(1))
            render(50)
            render(60)
            assertEquals(readingPosition, scroll.scrollY)

            // Returning to the bottom manually must not unlock the same answer.
            scroll.scrollTo(0, scroll.getChildAt(0).height)
            val previousBottom = scroll.scrollY
            render(65)
            assertEquals(previousBottom, scroll.scrollY)
            scroll.beginTurn()
            render(0)
            render(40)
            render(50)
            assertTrue(scroll.scrollY > 0)
            assertFalse(scroll.canScrollVertically(1))
        }
    }

    @Test fun qwenSettingsAreIndependentOfRecognitionAndSurviveModelChanges() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            fun select(id: Int, index: Int) {
                scenario.onActivity { it.findViewById<Spinner>(id).setSelection(index) }
                instrumentation.waitForIdleSync()
            }
            scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
            instrumentation.waitForIdleSync()
            scenario.onActivity {
                it.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput).isChecked = true
            }
            select(R.id.voiceAgentVoiceModel, AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS.ordinal)
            scenario.onActivity {
                val language = it.findViewById<Spinner>(R.id.voiceAgentQwenLanguage)
                assertTrue(language.isShown && language.isEnabled)
                assertEquals("Auto-detect (auto)", language.selectedItem)
                assertEquals("Japanese (ja)", language.getItemAtPosition(AiliaVoiceAgentSample.QwenLanguage.JA.ordinal))
                assertEquals("English (en)", language.getItemAtPosition(AiliaVoiceAgentSample.QwenLanguage.EN.ordinal))
                val hiragana = it.findViewById<SwitchCompat>(R.id.voiceAgentQwenHiragana)
                assertTrue(hiragana.isShown && hiragana.isEnabled)
                assertTrue(hiragana.isChecked)
                assertEquals(it.getString(R.string.voice_agent_qwen_hiragana), hiragana.text.toString())
                hiragana.isChecked = false
                val buffer = it.findViewById<Spinner>(R.id.voiceAgentQwenBuffer)
                assertTrue(buffer.isShown && buffer.isEnabled)
                assertEquals("1.92 s", buffer.selectedItem)
                assertEquals("Play immediately", buffer.getItemAtPosition(0))
                assertEquals("3.20 s", buffer.getItemAtPosition(buffer.count - 1))
            }
            select(R.id.voiceAgentQwenLanguage, AiliaVoiceAgentSample.QwenLanguage.EN.ordinal)
            select(R.id.voiceAgentQwenBuffer, 2)
            scenario.onActivity {
                assertEquals(if (japaneseOs) 0 else 1,
                    it.findViewById<Spinner>(R.id.voiceAgentSpeechLanguage).selectedItemPosition)
                val language = it.findViewById<Spinner>(R.id.voiceAgentQwenLanguage)
                assertEquals("English (en)", language.selectedItem)
                assertEquals("Speech synthesis language", language.prompt)
                assertFalse(it.findViewById<SwitchCompat>(R.id.voiceAgentQwenHiragana).isEnabled)
                val buffer = it.findViewById<Spinner>(R.id.voiceAgentQwenBuffer)
                assertEquals("1.28 s", buffer.selectedItem)
                assertEquals("Playback start buffer", buffer.prompt)
                it.findViewById<RadioGroup>(R.id.voiceAgentInputMode).check(R.id.voiceAgentTestInput)
                it.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput).isChecked = false
                assertFalse(buffer.isEnabled)
                assertTrue(language.isEnabled)
            }
            select(R.id.voiceAgentVoiceModel, AiliaVoiceAgentSample.SynthesisModel.GPT_SOVITS.ordinal)
            scenario.onActivity {
                assertEquals(AiliaVoiceAgentSample.defaultSpeechModel().displayName,
                    it.findViewById<Spinner>(R.id.voiceAgentSpeechModel).selectedItem)
                assertFalse(it.findViewById<View>(R.id.voiceAgentQwenLanguage).isShown)
                assertFalse(it.findViewById<View>(R.id.voiceAgentQwenLanguageLabel).isShown)
                assertFalse(it.findViewById<View>(R.id.voiceAgentQwenHiragana).isShown)
                assertFalse(it.findViewById<View>(R.id.voiceAgentQwenBufferPanel).isShown)
            }
            select(R.id.voiceAgentVoiceModel, AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS.ordinal)
            scenario.onActivity {
                it.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput).isChecked = true
                assertEquals("English (en)", it.findViewById<Spinner>(R.id.voiceAgentQwenLanguage).selectedItem)
                val buffer = it.findViewById<Spinner>(R.id.voiceAgentQwenBuffer)
                assertTrue(buffer.isShown && buffer.isEnabled)
                assertEquals("1.28 s", buffer.selectedItem)
            }
            select(R.id.voiceAgentQwenLanguage, AiliaVoiceAgentSample.QwenLanguage.JA.ordinal)
            scenario.onActivity {
                val hiragana = it.findViewById<SwitchCompat>(R.id.voiceAgentQwenHiragana)
                assertTrue(hiragana.isEnabled)
                assertFalse(hiragana.isChecked)
                assertEquals(it.getString(R.string.voice_agent_qwen_hiragana), hiragana.text.toString())
            }
        }
    }

    @Test fun talkIsDefaultAndAgentRevealsTools() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
            instrumentation.waitForIdleSync()
            scenario.onActivity { activity ->
                val modes = activity.findViewById<RadioGroup>(R.id.voiceAgentMode)
                val camera = activity.findViewById<Spinner>(R.id.voiceAgentCameraFacing)
                val tools = activity.findViewById<View>(R.id.voiceAgentTools)
                val input = activity.findViewById<RadioGroup>(R.id.voiceAgentInputMode)
                assertEquals(R.id.voiceAgentTalkMode, modes.checkedRadioButtonId)
                assertFalse(tools.isShown)
                assertFalse(camera.isShown)
                input.check(R.id.voiceAgentTestInput)
                val voice = activity.findViewById<Spinner>(R.id.voiceAgentVoiceModel)
                assertEquals(AiliaVoiceAgentSample.defaultSynthesisModel().displayName, voice.selectedItem)
                val other = 1 - voice.selectedItemPosition
                voice.setSelection(other)
                assertEquals(other, voice.selectedItemPosition)
                modes.check(R.id.voiceAgentAgentMode)
                assertTrue(tools.isShown)
                if (!QnnSupport.voiceAgentLlmOnlyNpu()) assertTrue(camera.isShown)
                assertEquals(R.id.voiceAgentAgentMode, modes.checkedRadioButtonId)
                modes.check(R.id.voiceAgentTalkMode)
                assertFalse(tools.isShown)
                assertFalse(camera.isShown)
                assertEquals(R.id.voiceAgentTestInput, input.checkedRadioButtonId)
                assertEquals(other, voice.selectedItemPosition)
            }
        }
    }

    @Test fun displayLanguageFollowsSettings() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
            instrumentation.waitForIdleSync()
            scenario.onActivity { activity ->
                val start = activity.findViewById<Button>(R.id.voiceAgentStart)
                val camera = activity.findViewById<Spinner>(R.id.voiceAgentCameraFacing)
                val speech = activity.findViewById<Spinner>(R.id.voiceAgentSpeechLanguage)
                assertEquals(activity.getString(R.string.voice_agent_start), start.text.toString())
                assertEquals(activity.getString(R.string.voice_agent_camera), camera.prompt)
                assertEquals(if (japaneseOs) 0 else 1, speech.selectedItemPosition)
                activity.findViewById<RadioGroup>(R.id.voiceAgentInputMode).check(R.id.voiceAgentTestInput)
                val selection = 1 - speech.selectedItemPosition
                speech.setSelection(selection)
                activity.findViewById<EditText>(R.id.voiceAgentTestQueries).setText("")
                start.performClick()
                assertEquals(activity.getString(R.string.voice_agent_query_required),
                    activity.findViewById<TextView>(R.id.voiceAgentError).text)
                assertEquals(selection, speech.selectedItemPosition)
            }
        }
    }

    @Test fun setupAndSessionAreSeparateAndStopRestoresSettings() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                activity.selectModel(MainActivity.AlgorithmType.VOICE_AGENT)
            }
            instrumentation.waitForIdleSync()
            screenshot("voice-agent-setup.png")
            // Exercise the real UI transition while keeping heavyweight model work off the UI thread.
            instrumentation.uiAutomation.executeShellCommand("pm grant ${instrumentation.targetContext.packageName} android.permission.RECORD_AUDIO").use {
                FileInputStream(it.fileDescriptor).use { stream -> stream.readBytes() }
            }
            scenario.onActivity { activity ->
                assertTrue(activity.findViewById<View>(R.id.voiceAgentSetup).isShown)
                assertFalse(activity.findViewById<View>(R.id.modelList).isShown)
                val mode = activity.findViewById<RadioGroup>(R.id.voiceAgentInputMode)
                val queries = activity.findViewById<EditText>(R.id.voiceAgentTestQueries)
                val speechOutput = activity.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput)
                assertEquals("Speech output should be enabled by default only where the default voice runs on the NPU",
                    VoiceNpuModel.of(AiliaVoiceAgentSample.defaultSynthesisModel().npuType) != null, speechOutput.isChecked)
                assertEquals("Recognition should follow the OS language", if (japaneseOs) 0 else 1,
                    activity.findViewById<Spinner>(R.id.voiceAgentSpeechLanguage).selectedItemPosition)
                speechOutput.isChecked = false
                assertFalse(activity.findViewById<Spinner>(R.id.voiceAgentVoiceBackend).isEnabled)
                assertEquals(R.id.voiceAgentMicInput, mode.checkedRadioButtonId)
                assertEquals(View.GONE, activity.findViewById<View>(R.id.voiceAgentQueryPanel).visibility)
                mode.check(R.id.voiceAgentTestInput)
                assertTrue("Test query synthesis still needs the voice backend",
                    activity.findViewById<Spinner>(R.id.voiceAgentVoiceBackend).isEnabled)
                assertEquals(View.VISIBLE, activity.findViewById<View>(R.id.voiceAgentQueryPanel).visibility)
                queries.setText(" \n ")
                activity.findViewById<Button>(R.id.voiceAgentStart).performClick()
                assertTrue(activity.findViewById<View>(R.id.voiceAgentError).isShown)
                assertFalse(activity.findViewById<View>(R.id.voiceAgentSession).isShown)
                queries.setText(R.string.voice_agent_default_queries)
                // Starting and stopping in the same UI callback also exercises cancellation of test synthesis.
                activity.findViewById<Button>(R.id.voiceAgentStart).performClick()
                assertTrue(activity.findViewById<View>(R.id.voiceAgentSession).isShown)
                assertEquals(View.GONE, activity.findViewById<View>(R.id.voiceAgentSend).visibility)
                assertFalse(activity.findViewById<View>(R.id.rootScrollView).isShown)
                assertFalse(activity.findViewById<View>(R.id.llmChatContainer).isShown)
                assertFalse(activity.findViewById<View>(R.id.processingTimeTextView).isShown)
                activity.findViewById<Button>(R.id.voiceAgentEnd).performClick()
                assertTrue(activity.findViewById<View>(R.id.voiceAgentSetup).isShown)
            }
            waitForStartEnabled(scenario)
            scenario.onActivity { activity ->
                activity.findViewById<RadioGroup>(R.id.voiceAgentInputMode).check(R.id.voiceAgentMicInput)
                val speechOutput = activity.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput)
                assertFalse("Preserve the selected setting when returning from a session", speechOutput.isChecked)
                assertFalse(activity.findViewById<Spinner>(R.id.voiceAgentVoiceBackend).isEnabled)
                speechOutput.isChecked = true
                assertTrue(activity.findViewById<Spinner>(R.id.voiceAgentVoiceBackend).isEnabled)
                assertEquals(View.GONE, activity.findViewById<View>(R.id.voiceAgentQueryPanel).visibility)
                activity.findViewById<Button>(R.id.voiceAgentStart).performClick()
                assertTrue(activity.findViewById<View>(R.id.voiceAgentSession).isShown)
                assertTrue(activity.findViewById<View>(R.id.voiceAgentSend).isShown)
                assertFalse(activity.findViewById<Button>(R.id.voiceAgentSend).isEnabled)
                activity.findViewById<Button>(R.id.voiceAgentEnd).performClick()
                assertFalse(activity.findViewById<View>(R.id.voiceAgentSession).isShown)
                assertTrue(activity.findViewById<View>(R.id.voiceAgentSetup).isShown)
            }
        }
    }

    @Test fun speechOutputFollowsDeviceDefaultsAndRemembersEachModel() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
            instrumentation.waitForIdleSync()
            fun selectLlm(name: String) {
                scenario.onActivity { activity ->
                    val spinner = activity.findViewById<Spinner>(R.id.voiceAgentLlmModel)
                    val position = (0 until spinner.count).first { spinner.getItemAtPosition(it).toString().contains(name) }
                    spinner.setSelection(position)
                }
                instrumentation.waitForIdleSync()
                SystemClock.sleep(200) // Spinner dispatches selection after its next layout pass.
                instrumentation.waitForIdleSync()
            }
            scenario.onActivity {
                assertEquals(LLMModelType.GEMMA_4_E2B.displayName, it.findViewById<Spinner>(R.id.voiceAgentLlmModel).selectedItem)
                it.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput).isChecked = true
            }
            selectLlm("E4B")
            screenshot("voice-agent-e4b-speech-output.png")
            scenario.onActivity { activity ->
                val speechOutput = activity.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput)
                assertTrue("Speech output stays selectable for E4B", speechOutput.isEnabled)
                if (AiliaVoiceAgentSample.isSpeechOutputDefault(LLMModelType.GEMMA_4_E4B)) {
                    assertEquals(VoiceNpuModel.of(AiliaVoiceAgentSample.defaultSynthesisModel().npuType) != null, speechOutput.isChecked)
                } else {
                    assertFalse("E4B starts with speech output off", speechOutput.isChecked)
                    assertFalse("Microphone mode needs no voice backend without speech output",
                        activity.findViewById<Spinner>(R.id.voiceAgentVoiceBackend).isEnabled)
                    assertEquals(uiStrings.getString(R.string.voice_agent_speech_output_e4b_note),
                        activity.findViewById<TextView>(R.id.voiceAgentSpeechOutputNote).text.toString())
                    speechOutput.isChecked = true
                    assertTrue("The user can turn it on for E4B",
                        activity.findViewById<Spinner>(R.id.voiceAgentVoiceBackend).isEnabled)
                }
            }
            selectLlm("E2B")
            scenario.onActivity { activity ->
                val speechOutput = activity.findViewById<SwitchCompat>(R.id.voiceAgentSpeechOutput)
                assertTrue(speechOutput.isEnabled)
                assertTrue("The E2B selection must be restored", speechOutput.isChecked)
                assertEquals(uiStrings.getString(R.string.voice_agent_speech_output_note),
                    activity.findViewById<TextView>(R.id.voiceAgentSpeechOutputNote).text.toString())
            }
        }
    }

    /** Capture a short real microphone buffer and submit it before the silence endpoint can fire. */
    @Test(timeout = 60_000) fun microphoneSendButtonSubmitsWithoutWaitingForVad() {
        assumeTrue("Enable explicitly on a device with cached models", InstrumentationRegistry.getArguments().getString("voiceAgentNative") == "true")
        val context = instrumentation.targetContext
        System.loadLibrary("ailia")
        val speechFile = SpeechNpuModel.of(AiliaVoiceAgentSample.defaultSpeechModel())?.fileName
        val llmFile = LlmNpu.modelFileName(AiliaVoiceAgentSample.defaultLlmModel())
        assumeTrue(speechFile != null && llmFile != null)
        val directory = ModelDownloader.modelDirectory(context)
        assumeTrue(File(directory, speechFile!!).exists() && File(directory, llmFile!!).exists())
        instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.RECORD_AUDIO").use {
            FileInputStream(it.fileDescriptor).use { stream -> stream.readBytes() }
        }
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
            instrumentation.waitForIdleSync()
            scenario.onActivity { it.findViewById<Button>(R.id.voiceAgentStart).performClick() }
            val deadline = SystemClock.elapsedRealtime() + 15_000
            var ready = false
            while (!ready && SystemClock.elapsedRealtime() < deadline) {
                scenario.onActivity { ready = it.findViewById<Button>(R.id.voiceAgentSend).isEnabled }
                if (!ready) SystemClock.sleep(20)
            }
            assertTrue("Microphone did not become ready", ready)
            screenshot("voice-agent-microphone-send.png")
            scenario.onActivity { activity ->
                val send = activity.findViewById<Button>(R.id.voiceAgentSend)
                assertTrue(send.isShown)
                send.performClick()
                assertTrue("Switch immediately from send to cancel", send.isEnabled)
                assertEquals(uiStrings.getString(R.string.voice_agent_interrupt), send.contentDescription)
                assertEquals(uiStrings.getString(R.string.voice_agent_orb_submitting), activity.findViewById<VoiceAgentOrbView>(R.id.voiceAgentOrb).contentDescription)
            }
            var recognizing = false
            val recognitionDeadline = SystemClock.elapsedRealtime() + 30_000
            while (!recognizing && SystemClock.elapsedRealtime() < recognitionDeadline) {
                scenario.onActivity {
                    recognizing = it.findViewById<VoiceAgentOrbView>(R.id.voiceAgentOrb).contentDescription == uiStrings.getString(R.string.voice_agent_orb_recognizing)
                }
                if (!recognizing) SystemClock.sleep(20)
            }
            assertTrue("Manual send did not forward the recorded audio to recognition", recognizing)
            scenario.onActivity { activity ->
                assertTrue(activity.findViewById<Button>(R.id.voiceAgentSend).isEnabled)
                activity.findViewById<Button>(R.id.voiceAgentSend).performClick()
            }
            waitForOrbState(scenario, uiStrings.getString(R.string.voice_agent_orb_listening), 5000)
            waitForSendEnabled(scenario)
            scenario.onActivity { activity ->
                assertEquals(uiStrings.getString(R.string.voice_agent_send), activity.findViewById<Button>(R.id.voiceAgentSend).contentDescription)
                activity.findViewById<Button>(R.id.voiceAgentEnd).performClick()
                assertTrue(activity.findViewById<View>(R.id.voiceAgentSetup).isShown)
            }
            waitForStartEnabled(scenario, 15_000)
        }
    }

    @Test fun slimeMovesAtRestAndReactsToMicrophoneAndPlaybackAudio() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            fun frame(state: AiliaVoiceAgentSample.State?, audio: FloatArray?): Bitmap {
                val bitmap = Bitmap.createBitmap(400, 400, Bitmap.Config.ARGB_8888)
                scenario.onActivity {
                    val orb = it.findViewById<VoiceAgentOrbView>(R.id.voiceAgentOrb)
                    orb.layout(0, 0, 400, 400)
                    if (state != null) orb.setState(state)
                    if (audio != null) orb.setAudio(audio)
                    orb.draw(Canvas(bitmap))
                }
                return bitmap
            }
            val idle = frame(AiliaVoiceAgentSample.State.LISTENING, null)
            SystemClock.sleep(300)
            val movingIdle = frame(null, null)
            assertFalse("The character should keep moving without audio", idle.sameAs(movingIdle))
            assertEquals(Color.BLACK, idle.getPixel(0, 0))
            val audio = FloatArray(1600) { .45f * sin(it * .13f) }
            val quietMic = FloatArray(1600) { .007f * sin(it * .13f) }
            var microphone = idle
            repeat(12) {
                if (microphone !== idle) microphone.recycle()
                microphone = frame(null, quietMic)
                SystemClock.sleep(20)
            }
            val quietArea = whiteArea(idle)
            assertTrue("Microphone amplitude should expand the body", whiteArea(microphone) > quietArea * 1.2)
            var speaking = frame(AiliaVoiceAgentSample.State.SPEAKING, audio)
            repeat(12) {
                speaking.recycle()
                speaking = frame(null, audio)
                SystemClock.sleep(20)
            }
            assertTrue("Playback amplitude should expand the same body", whiteArea(speaking) > quietArea * 1.2)
            val directory = instrumentation.targetContext.getExternalFilesDir(null)
            for ((name, bitmap) in listOf("slime-idle.png" to idle, "slime-speaking.png" to speaking)) {
                File(directory, name).outputStream().use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
            }
            idle.recycle(); movingIdle.recycle(); microphone.recycle(); speaking.recycle()
        }
    }

    @Test(timeout = 600_000) fun responseButtonCancelsGenerationSynthesisAndPlayback() {
        assumeTrue("Enable explicitly on a device with cached models", InstrumentationRegistry.getArguments().getString("voiceAgentNative") == "true")
        val context = instrumentation.targetContext
        System.loadLibrary("ailia")
        val speech = SpeechNpuModel.of(AiliaVoiceAgentSample.defaultSpeechModel())?.fileName
        val llm = LlmNpu.modelFileName(AiliaVoiceAgentSample.defaultLlmModel())
        assumeTrue(speech != null && llm != null)
        val directory = ModelDownloader.modelDirectory(context)
        assumeTrue(File(directory, speech!!).exists() && File(directory, llm!!).exists())
        instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.RECORD_AUDIO").use {
            FileInputStream(it.fileDescriptor).use { stream -> stream.readBytes() }
        }
        val results = JSONArray()
        val stageFilter = InstrumentationRegistry.getArguments().getString("voiceAgentCancelStage")
        for ((stage, description) in listOf(
            "thinking" to uiStrings.getString(R.string.voice_agent_orb_thinking),
            "synthesis" to uiStrings.getString(R.string.voice_agent_orb_synthesizing),
            "playback" to uiStrings.getString(R.string.voice_agent_orb_speaking)
        )) {
            if (stageFilter != null && stage != stageFilter) continue
            ActivityScenario.launch(MainActivity::class.java).use { scenario ->
                scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
                instrumentation.waitForIdleSync()
                scenario.onActivity {
                    it.findViewById<RadioGroup>(R.id.voiceAgentInputMode).check(R.id.voiceAgentTestInput)
                    it.findViewById<EditText>(R.id.voiceAgentTestQueries).setText("こんにちは。自己紹介をしてください。")
                    it.findViewById<Button>(R.id.voiceAgentStart).performClick()
                }
                waitForOrbState(scenario, description, 180_000)
                if (stage == "synthesis") SystemClock.sleep(8000) // Allow model loading to enter the blocking synthesis call.
                screenshot("voice-agent-slime-$stage.png")
                val beforeCancel = SystemClock.elapsedRealtime()
                var displayedAnswer = ""
                scenario.onActivity {
                    val button = it.findViewById<Button>(R.id.voiceAgentSend)
                    assertTrue(button.isEnabled)
                    assertEquals(uiStrings.getString(R.string.voice_agent_interrupt), button.contentDescription)
                    assertEquals(description, it.findViewById<VoiceAgentOrbView>(R.id.voiceAgentOrb).contentDescription)
                    val output = it.findViewById<TextView>(R.id.voiceAgentOutput)
                    displayedAnswer = output.text.toString()
                    if (stage != "thinking") assertTrue(displayedAnswer.isNotBlank())
                    button.performClick()
                    assertEquals(displayedAnswer, output.text.toString())
                }
                waitForOrbState(scenario, uiStrings.getString(R.string.voice_agent_orb_listening), 5000)
                waitForSendEnabled(scenario)
                results.put(JSONObject().put("stage", stage).put("microphone_ready_ms", SystemClock.elapsedRealtime() - beforeCancel))
                if (stage == "synthesis") {
                    // Submit the next recording while the old blocking call is finishing, then cancel that queued turn too.
                    scenario.onActivity { it.findViewById<Button>(R.id.voiceAgentSend).performClick() }
                    SystemClock.sleep(250)
                    scenario.onActivity {
                        assertEquals(uiStrings.getString(R.string.voice_agent_orb_submitting), it.findViewById<VoiceAgentOrbView>(R.id.voiceAgentOrb).contentDescription)
                        assertEquals(uiStrings.getString(R.string.voice_agent_interrupt), it.findViewById<Button>(R.id.voiceAgentSend).contentDescription)
                        it.findViewById<Button>(R.id.voiceAgentSend).performClick()
                    }
                    waitForOrbState(scenario, uiStrings.getString(R.string.voice_agent_orb_listening), 5000)
                    waitForSendEnabled(scenario)
                }
                SystemClock.sleep(300)
                scenario.onActivity {
                    assertEquals(uiStrings.getString(R.string.voice_agent_orb_listening), it.findViewById<VoiceAgentOrbView>(R.id.voiceAgentOrb).contentDescription)
                    assertEquals(displayedAnswer, it.findViewById<TextView>(R.id.voiceAgentOutput).text.toString())
                    assertEquals(uiStrings.getString(R.string.voice_agent_send), it.findViewById<Button>(R.id.voiceAgentSend).contentDescription)
                    it.findViewById<Button>(R.id.voiceAgentEnd).performClick()
                }
                waitForStartEnabled(scenario, 60_000)
            }
        }
        File(context.getExternalFilesDir(null), "voice-agent-cancellation-test.json").writeText(results.toString(2))
    }

    private fun whiteArea(bitmap: Bitmap): Int {
        val pixels = IntArray(bitmap.width * bitmap.height)
        bitmap.getPixels(pixels, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
        return pixels.count { Color.red(it) > 245 && Color.green(it) > 245 && Color.blue(it) > 245 }
    }

    private fun waitForSendEnabled(scenario: ActivityScenario<MainActivity>) {
        val deadline = SystemClock.elapsedRealtime() + 5000
        while (SystemClock.elapsedRealtime() < deadline) {
            var ready = false
            scenario.onActivity { ready = it.findViewById<Button>(R.id.voiceAgentSend).isEnabled }
            if (ready) return
            SystemClock.sleep(20)
        }
        fail("Microphone send did not become ready")
    }

    private fun waitForOrbState(scenario: ActivityScenario<MainActivity>, state: String, timeoutMs: Long) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        var actual = ""
        while (SystemClock.elapsedRealtime() < deadline) {
            scenario.onActivity { actual = it.findViewById<VoiceAgentOrbView>(R.id.voiceAgentOrb).contentDescription.toString() }
            if (actual == state) return
            SystemClock.sleep(20)
        }
        fail("Expected $state but was $actual")
    }

    @Test(timeout = 5000) fun interruptWhileWaitingAtAQuietPointAndReusePlayer() {
        val player = VoiceAgentPlayer()
        val clip = AudioUtil.WavFileData(24000, 1, FloatArray(4800))
        val cancelAt = SystemClock.elapsedRealtime() + 500
        try {
            player.playStream(clip, next = { error("Read audio while the queue was empty") },
                checkActive = { if (SystemClock.elapsedRealtime() >= cancelAt) throw CancellationException() },
                waitingForAudio = { true }) {}
            fail("Expected playback cancellation")
        } catch (_: CancellationException) {
            // The next response must not inherit any buffered silence or unplayed speech.
        }
        player.play(clip, {}) {}
    }

    /** Exercise the SM8735 defaults with the full UI resident. Stop before playing the test query. */
    @Test(timeout = 240_000) fun sm8735PreparesResidentModelsTwice() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("voiceAgentNative") == "true")
        assumeTrue(QnnSupport.socName == "sm8735")
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_AGENT) }
            instrumentation.waitForIdleSync()
            scenario.onActivity {
                assertTrue(it.findViewById<SwitchCompat>(R.id.voiceAgentMtp).isChecked)
                assertFalse(it.findViewById<SwitchCompat>(R.id.voiceAgentGraphSwitching).isChecked)
                it.findViewById<RadioGroup>(R.id.voiceAgentInputMode).check(R.id.voiceAgentTestInput)
                it.findViewById<EditText>(R.id.voiceAgentTestQueries).setText("こんにちは。")
            }
            repeat(2) {
                scenario.onActivity { it.findViewById<Button>(R.id.voiceAgentStart).performClick() }
                waitForOrbState(scenario, uiStrings.getString(R.string.voice_agent_orb_synthesizing_query), 90_000)
                scenario.onActivity {
                    val tokens = it.findViewById<TextView>(R.id.voiceAgentTokens)
                    assertTrue(tokens.isShown)
                    assertTrue(tokens.text.toString().matches(Regex("0 / [1-9][0-9]* tokens")))
                    it.findViewById<Button>(R.id.voiceAgentEnd).performClick()
                }
                waitForStartEnabled(scenario, 20_000)
            }
        }
    }

    /** Measure the first PCM without a previous synthesized query or a playback buffer. */
    @Test(timeout = 180_000) fun sm8735QwenFirstAudio() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("voiceAgentNative") == "true")
        assumeTrue(QnnSupport.socName == "sm8735")
        val context = instrumentation.targetContext
        System.loadLibrary("ailia")
        axip.ailia.Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
        val cpu = axip.ailia.AiliaModel.getEnvironments().first {
            it.type == axip.ailia.AiliaEnvironment.TYPE_CPU && !QnnSupport.isQnnEnvironmentName(it.name)
        }
        val models = VoiceAgentModels(context)
        try {
            val begin = SystemClock.elapsedRealtime()
            models.prepare(AiliaVoiceAgentSample.Config(cpu.id, true, LLMBackend.NPU, cpu.id,
                voiceNpu = true, synthesisModel = AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS), {}) { _, _, _ -> }
            val ready = SystemClock.elapsedRealtime()
            models.responseSpeech({}, { _, _ -> fail("Expected streaming") }) { source, _ ->
                val audio = checkNotNull(source())
                val first = SystemClock.elapsedRealtime()
                assertTrue(audio.audioData.isNotEmpty())
                android.util.Log.i("VoiceAgentTest", "Qwen prepare=${ready - begin} ms firstPCM=${first - ready} ms")
                while (source() != null) Unit
            }.use {
                it.update("旅の始まりです。", true)
                it.finish()
            }
        } finally {
            models.release()
        }
    }

    /** Opt-in, silent check of the default audio backends with an NPU LLM. */
    @Test(timeout = 240_000) fun voiceModeRespondsWithoutPlayback() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("voiceAgentNative") == "true")
        val mode = AiliaVoiceAgentSample.VoiceMode.valueOf(args.getString("voiceAgentMode", "talk").uppercase())
        val context = instrumentation.targetContext
        System.loadLibrary("ailia")
        axip.ailia.Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
        val cpu = axip.ailia.AiliaModel.getEnvironments().first {
            it.type == axip.ailia.AiliaEnvironment.TYPE_CPU && !QnnSupport.isQnnEnvironmentName(it.name)
        }
        val models = VoiceAgentModels(context)
        try {
            val audioNpu = !QnnSupport.voiceAgentLlmOnlyNpu()
            val speechNpu = audioNpu && SpeechNpuModel.of(AiliaVoiceAgentSample.defaultSpeechModel()) != null
            val voiceNpu = audioNpu && VoiceNpuModel.of(synthesisModel.npuType) != null
            val capacity = models.prepare(AiliaVoiceAgentSample.Config(cpu.id, speechNpu, LLMBackend.NPU, cpu.id,
                qnnGraphSwitching = args.getString("voiceAgentGraphSwitching")?.toBooleanStrict()
                    ?: QnnSupport.defaultVoiceAgentQnnGraphSwitching(testLlmModel),
                voiceNpu = voiceNpu, voiceMode = mode, llmModelType = testLlmModel, synthesisModel = synthesisModel), {}) { name, _, _ ->
                if (mode == AiliaVoiceAgentSample.VoiceMode.TALK) assertFalse(name.contains("mmproj"))
            }
            val query = models.synthesize("こんにちは。自己紹介をしてください。") {}
            models.startListening({})
            val size = query.sampleRate * query.channels / 10
            val pcm = query.audioData.copyOf(query.audioData.size + size * 20)
            for (offset in pcm.indices step size) {
                if (models.pushSpeech(pcm.copyOfRange(offset, minOf(offset + size, pcm.size)),
                        query.channels, query.sampleRate)) break
            }
            val input = models.finishRecognition {}
            assertTrue(input.isNotBlank())
            val qwen = synthesisModel == AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS
            val start = SystemClock.elapsedRealtime()
            var chunks = 0
            fun receive(audio: AudioUtil.WavFileData) {
                assertTrue(audio.audioData.isNotEmpty() && audio.audioData.all { it.isFinite() })
                if (chunks++ == 0) android.util.Log.i("VoiceAgentTest",
                    "$mode first PCM after ${SystemClock.elapsedRealtime() - start} ms")
            }
            models.responseSpeech({}, playClip = { clip, _ ->
                assertFalse(qwen)
                receive(clip)
            }, playStream = { next, _ ->
                assertTrue(qwen)
                while (true) receive(next() ?: break)
            }).use { speech ->
                val usage = mutableListOf<Int>()
                val answer = models.generateResponse(input, speech::checkRunning, { error("Unexpected AC command") },
                    { error("Unexpected photo request") }, { error("Unexpected photo") }, speech::update,
                    onTokenUsage = { used, limit ->
                        assertEquals(capacity, limit)
                        assertTrue(used in 1..limit)
                        usage += used
                    }) {}
                assertTrue(answer.isNotBlank())
                assertTrue(usage.last() > usage.first())
                android.util.Log.i("VoiceAgentTest", "Tokens ${usage.first()} -> ${usage.last()} / $capacity")
                speech.finish()
            }
            assertTrue("No response audio", chunks > 0)
        } finally {
            models.release()
        }
    }

    /** Two generated questions pass through VAD; then real microphone capture must remain idle. */
    @Test(timeout = 600_000) fun synthesizedQueriesCompleteTwoVoiceTurns() {
        assumeTrue("Enable explicitly on a device with cached models", InstrumentationRegistry.getArguments().getString("voiceAgentNative") == "true")
        val context = instrumentation.targetContext
        System.loadLibrary("ailia")
        axip.ailia.Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
        val speechModelType = InstrumentationRegistry.getArguments().getString("voiceAgentSpeechModel")
            ?.let { SpeechModelType.valueOf(it) } ?: AiliaVoiceAgentSample.defaultSpeechModel()
        val llmModelType = testLlmModel
        // Speech follows the settings default: the NPU where Whisper has a package, except on SoCs that keep the NPU
        // for Gemma only (sm8475), where Whisper runs on the CPU. `-e voiceAgentSpeechNpu true|false` overrides it.
        val qnnSpeech = SpeechNpuModel.of(speechModelType)?.fileName
        val speechNpu = InstrumentationRegistry.getArguments().getString("voiceAgentSpeechNpu")?.toBooleanStrict()
            ?: (qnnSpeech != null && !QnnSupport.voiceAgentLlmOnlyNpu())
        val qnnLlm = LlmNpu.modelFileName(llmModelType)
        assumeTrue(qnnLlm != null && (!speechNpu || qnnSpeech != null))
        val directory = ModelDownloader.modelDirectory(context)
        assumeTrue((!speechNpu || File(directory, qnnSpeech!!).exists()) && File(directory, qnnLlm!!).exists())
        val cpu = axip.ailia.AiliaModel.getEnvironments().first {
            it.type == axip.ailia.AiliaEnvironment.TYPE_CPU && !QnnSupport.isQnnEnvironmentName(it.name)
        }
        val executor = Executors.newSingleThreadExecutor()
        val sample = AiliaVoiceAgentSample(context, executor)
        val states = CopyOnWriteArrayList<AiliaVoiceAgentSample.State>()
        val inputs = CopyOnWriteArrayList<String>()
        val answers = CopyOnWriteArrayList<String>()
        val speechDuringGeneration = CopyOnWriteArrayList<Boolean>()
        // Measured from THINKING on the main thread: time to the first audio vs. to the final answer.
        val firstAudioMs = CopyOnWriteArrayList<Long>()
        val generationMs = CopyOnWriteArrayList<Long>()
        var thinkingAt = 0L
        val completed = CountDownLatch(1)
        val stopped = CountDownLatch(1)
        val observingMicrophone = AtomicBoolean(false)
        val microphoneReady = CountDownLatch(1)
        val queries = context.getString(R.string.voice_agent_default_queries).lines()
        // Follow the speech output default for the selected LLM unless explicitly overridden.
        val speechOutputEnabled = InstrumentationRegistry.getArguments().getString("voiceAgentSpeechOutput")?.toBooleanStrict()
            ?: AiliaVoiceAgentSample.isSpeechOutputDefault(llmModelType)
        // Synthesis follows the settings default: the selected voice on the NPU (QNN / Neuron) where it is available.
        // `-e voiceAgentVoiceNpu true|false` overrides it.
        val voiceNpu = InstrumentationRegistry.getArguments().getString("voiceAgentVoiceNpu")?.toBooleanStrict()
            ?: (VoiceNpuModel.of(synthesisModel.npuType) != null && !QnnSupport.voiceAgentLlmOnlyNpu())
        // `-e voiceAgentGraphSwitching true|false` overrides the default QNN Graph Switching.
        val graphSwitching = InstrumentationRegistry.getArguments().getString("voiceAgentGraphSwitching")
            ?.toBooleanStrict() ?: QnnSupport.defaultVoiceAgentQnnGraphSwitching(llmModelType)
        if (voiceNpu) {
            assertNotNull("This device has no $synthesisModel NPU model", VoiceNpuModel.of(synthesisModel.npuType))
        }
        assertEquals("Exercise a second question after the first answer", 2, queries.size)
        instrumentation.uiAutomation.executeShellCommand("pm grant ${context.packageName} android.permission.RECORD_AUDIO").use {
            FileInputStream(it.fileDescriptor).use { stream -> stream.readBytes() }
        }
        var latestOutput = ""
        var failure: String? = null
        try {
            instrumentation.runOnMainSync {
                sample.start(AiliaVoiceAgentSample.Config(cpu.id, speechNpu, LLMBackend.NPU, cpu.id,
                    AiliaVoiceAgentSample.InputMode.SYNTHESIZED_QUERIES, queries, speechOutputEnabled,
                    speechModelType = speechModelType, llmModelType = llmModelType, qnnGraphSwitching = graphSwitching,
                    voiceNpu = voiceNpu, synthesisModel = synthesisModel,
                    voiceMode = AiliaVoiceAgentSample.VoiceMode.valueOf(
                        InstrumentationRegistry.getArguments().getString("voiceAgentMode", "talk").uppercase()),
                    // `-e voiceAgentSpeechLanguage ja|auto` selects Whisper's language (default: ja for the Japanese test queries).
                    speechLanguage = InstrumentationRegistry.getArguments().getString("voiceAgentSpeechLanguage")
                        ?: AiliaVoiceAgentSample.SPEECH_LANGUAGE_JA),
                    object : AiliaVoiceAgentSample.Listener {
                        override fun onState(state: AiliaVoiceAgentSample.State) {
                            states += state
                            if (state == AiliaVoiceAgentSample.State.THINKING) thinkingAt = SystemClock.elapsedRealtime()
                            // Playback may start mid-generation, before onOutput() delivers the final answer.
                            if (state == AiliaVoiceAgentSample.State.SPEAKING) {
                                speechDuringGeneration += latestOutput.isEmpty()
                                firstAudioMs += SystemClock.elapsedRealtime() - thinkingAt
                            }
                            if (latestOutput.isNotBlank() &&
                                state in setOf(AiliaVoiceAgentSample.State.SYNTHESIZING_QUERY, AiliaVoiceAgentSample.State.TEST_COMPLETE)) {
                                answers += latestOutput
                            }
                            if (state == AiliaVoiceAgentSample.State.TEST_COMPLETE) completed.countDown()
                        }
                        override fun onInput(text: String) { inputs += text }
                        override fun onOutput(text: String) {
                            latestOutput = text
                            if (text.isNotEmpty()) generationMs += SystemClock.elapsedRealtime() - thinkingAt
                        }
                        override fun onWaveform(samples: FloatArray) {
                            if (observingMicrophone.get()) microphoneReady.countDown()
                        }
                        override fun onDownload(fileName: String, downloaded: Long, total: Long) = Unit
                        override fun onStopped(error: String?) {
                            failure = error
                            completed.countDown()
                            stopped.countDown()
                        }
                    })
            }
            assertTrue("Synthesized query test timed out", completed.await(540, TimeUnit.SECONDS))
            instrumentation.waitForIdleSync()
            val report = File(context.getExternalFilesDir(null), "voice-agent-synthesized-test.json")
            val result = JSONObject().put("soc", LlmNpu.socName)
                    .put("speech_model", speechModelType.name).put("llm_model", llmModelType.name)
                    .put("queries", JSONArray(queries)).put("recognized", JSONArray(inputs))
                    .put("speech_output_enabled", speechOutputEnabled)
                    .put("answers", JSONArray(answers)).put("states", JSONArray(states.map { it.name }))
                    .put("speech_during_generation", JSONArray(speechDuringGeneration))
                    .put("first_audio_ms", JSONArray(firstAudioMs)).put("generation_ms", JSONArray(generationMs))
                    .put("error", failure ?: JSONObject.NULL)
            report.writeText(result.toString(2))
            assertNull("Voice agent failed", failure)
            assertEquals(2, inputs.size)
            assertTrue(inputs.first().contains("自己紹介"))
            assertTrue("The second question must also be recognized: ${inputs.last()}",
                inputs.last().contains("1") || inputs.last().contains("一"))
            assertEquals(2, answers.size)
            assertTrue(answers.all { it.isNotBlank() })
            assertTrue("Expected an answer of two: ${answers.last()}", answers.last().contains("2") || answers.last().contains("二"))
            assertFalse(states.contains(AiliaVoiceAgentSample.State.LISTENING))
            val turn = listOf(AiliaVoiceAgentSample.State.SYNTHESIZING_QUERY, AiliaVoiceAgentSample.State.WAITING_QUERY,
                AiliaVoiceAgentSample.State.PLAYING_QUERY, AiliaVoiceAgentSample.State.SUBMITTING,
                AiliaVoiceAgentSample.State.RECOGNIZING, AiliaVoiceAgentSample.State.THINKING) +
                if (speechOutputEnabled) listOf(AiliaVoiceAgentSample.State.SPEAKING) else emptyList()
            // SYNTHESIZING appears only when generation finishes before the first clip is played.
            assertEquals(listOf(AiliaVoiceAgentSample.State.PREPARING) + turn + turn +
                AiliaVoiceAgentSample.State.TEST_COMPLETE,
                states.filter { it != AiliaVoiceAgentSample.State.SYNTHESIZING })
            for ((index, state) in states.withIndex()) {
                if (state == AiliaVoiceAgentSample.State.SYNTHESIZING) {
                    assertEquals(AiliaVoiceAgentSample.State.THINKING, states[index - 1])
                    assertEquals(AiliaVoiceAgentSample.State.SPEAKING, states[index + 1])
                }
            }

            // Normal turn completion must also survive the speaker-to-real-microphone handover.
            val baseline = states.size
            val beforeResume = SystemClock.elapsedRealtime()
            observingMicrophone.set(true)
            instrumentation.runOnMainSync { sample.resumeMicrophoneInput() }
            assertTrue("Microphone did not resume", microphoneReady.await(5, TimeUnit.SECONDS))
            // Capture resumes before Whisper is loaded. Wait for SDK initialization and the
            // already queued pushes, so the idle assertion actually exercises Silero.
            executor.submit {}.get(30, TimeUnit.SECONDS)
            result.put("microphone_sdk_ready_ms", SystemClock.elapsedRealtime() - beforeResume)
            SystemClock.sleep(2200)
            executor.submit {}.get(30, TimeUnit.SECONDS)
            val microphoneStates = states.drop(baseline)
            result.put("microphone_resume_states", JSONArray(microphoneStates.map { it.name }))
                .put("microphone_observed_ms", SystemClock.elapsedRealtime() - beforeResume)
            report.writeText(result.toString(2))
            assertEquals("No automatic VAD submission after playback without a new utterance",
                listOf(AiliaVoiceAgentSample.State.LISTENING), microphoneStates)
        } finally {
            instrumentation.runOnMainSync { sample.stop() }
            assertTrue("Models were not released", stopped.await(30, TimeUnit.SECONDS))
            executor.shutdown()
        }
    }

    private fun waitForStartEnabled(scenario: ActivityScenario<MainActivity>, timeoutMs: Long = 5000) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (SystemClock.elapsedRealtime() < deadline) {
            var enabled = false
            scenario.onActivity { enabled = it.findViewById<Button>(R.id.voiceAgentStart).isEnabled }
            if (enabled) return
            SystemClock.sleep(50)
        }
        fail("Start button did not become enabled after cancellation")
    }

    @Test(timeout = 240_000) fun speechBufferedRecognizesQuietInputAndResetsForTheNextQuestion() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("voiceAgentNative") == "true")
        val context = instrumentation.targetContext
        System.loadLibrary("ailia")
        axip.ailia.Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
        val qnnFile = SpeechNpuModel.of(SpeechModelType.WHISPER_LARGE_V3_TURBO)?.fileName
        assumeTrue(qnnFile != null && File(ModelDownloader.modelDirectory(context), qnnFile).exists())
        val cpu = axip.ailia.AiliaModel.getEnvironments().first {
            it.type == axip.ailia.AiliaEnvironment.TYPE_CPU && !QnnSupport.isQnnEnvironmentName(it.name)
        }
        val executor = Executors.newSingleThreadExecutor()
        try {
            executor.submit {
                val speech = AiliaSpeechSample(ModelDownloader.modelDirectory(context)).apply {
                    currentModelType = SpeechModelType.WHISPER_LARGE_V3_TURBO
                    useNpu = true
                    language = "ja"
                }
                try {
                    assertTrue(speech.downloadModel())
                    assertTrue(speech.initializeSpeech(cpu.id, liveMode = false))
                    val turn = speech.createVadBufferedTurn()
                    val reference = AudioUtil().loadRawAudio(context.resources.openRawResource(R.raw.reference_audio_girl))
                    val audio = SpeakerVerificationAudio.toMono16k(reference.audioData, reference.channels, reference.sampleRate)
                    val baseRms = voiceAgentAudioRms(audio)
                    val results = JSONArray()
                    for (gain in listOf(1f, .006f / baseRms)) {
                        repeat(15) { assertFalse("Reset must not leave the previous utterance buffered",
                            turn.push(FloatArray(1600), 1, 16000)) }
                        val input = FloatArray(audio.size) { audio[it] * gain }
                        var buffered = false
                        for (offset in input.indices step 1600) {
                            buffered = turn.push(input.copyOfRange(offset, minOf(offset + 1600, input.size)), 1, 16000)
                            if (buffered) break
                        }
                        repeat(20) { if (!buffered) buffered = turn.push(FloatArray(1600), 1, 16000) }
                        assertTrue("Silero must detect speech even below the old RMS threshold", buffered)
                        val text = voiceAgentTranscript(turn.finish {})
                        assertTrue("Speech should be transcribed: $text", text.isNotBlank())
                        results.put(JSONObject().put("rms", voiceAgentAudioRms(input).toDouble())
                            .put("recognized", text).put("buffered", buffered))
                    }
                    repeat(15) { assertFalse(turn.push(FloatArray(1600), 1, 16000)) }
                    assertTrue("Silence after reset must not repeat previous text", turn.finish {}.isEmpty())
                    File(context.getExternalFilesDir(null), "voice-agent-silero-buffered-test.json").writeText(results.toString(2))
                } finally { speech.releaseSpeech() }
            }.get(220, TimeUnit.SECONDS)
        } finally { executor.shutdown() }
    }

    private fun screenshot(name: String) {
        instrumentation.waitForIdleSync()
        SystemClock.sleep(350) // Let ActionBar hide/show and the next layout frame finish.
        val bitmap = instrumentation.uiAutomation.takeScreenshot() ?: return
        File(instrumentation.targetContext.getExternalFilesDir(null), name).outputStream().use {
            bitmap.compress(Bitmap.CompressFormat.PNG, 100, it)
        }
        bitmap.recycle()
    }
}
