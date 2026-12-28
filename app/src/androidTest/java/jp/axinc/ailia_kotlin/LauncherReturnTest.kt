package jp.axinc.ailia_kotlin

import android.content.Intent
import android.view.View
import android.widget.RadioGroup
import android.widget.Spinner
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class LauncherReturnTest {
    @Test fun backgroundingKeepsTheVoiceSessionOpen() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        assumeTrue(InstrumentationRegistry.getArguments().getString("voiceAgentNative") == "true")
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity {
                it.findViewById<Spinner>(R.id.algorithmSpinner).setSelection(MainActivity.AlgorithmType.VOICE_AGENT.ordinal)
            }
            instrumentation.waitForIdleSync()
            scenario.onActivity {
                // Use the cached E2B model and synthesized input so no microphone is opened.
                val llm = it.findViewById<Spinner>(R.id.voiceAgentLlmModel)
                llm.setSelection(LLMModelType.GEMMA_4_MODELS.indexOf(LLMModelType.GEMMA_4_E2B))
                it.findViewById<RadioGroup>(R.id.voiceAgentInputMode).check(R.id.voiceAgentTestInput)
            }
            instrumentation.waitForIdleSync()
            scenario.onActivity {
                it.findViewById<View>(R.id.voiceAgentStart).performClick()
                assertTrue(it.findViewById<View>(R.id.voiceAgentSession).isShown)
            }
            scenario.moveToState(Lifecycle.State.CREATED)
            scenario.moveToState(Lifecycle.State.RESUMED)
            scenario.onActivity {
                assertTrue(it.findViewById<View>(R.id.voiceAgentSession).isShown)
                it.findViewById<View>(R.id.voiceAgentEnd).performClick()
                assertTrue(it.findViewById<View>(R.id.voiceAgentSetup).isShown)
            }
        }
    }

    @Test fun launcherResumesVoiceAgentAfterDirectStart() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val context = instrumentation.targetContext
        // A direct adb start has no MAIN action or LAUNCHER category.
        val direct = Intent(context, MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK)
        val launcher = "am start -W -a android.intent.action.MAIN -c android.intent.category.LAUNCHER " +
            "-f 0x10200000 -n ${direct.component!!.flattenToString()}"
        ActivityScenario.launch<MainActivity>(direct).use { scenario ->
            val agent = MainActivity.AlgorithmType.VOICE_AGENT.ordinal
            scenario.onActivity { it.findViewById<Spinner>(R.id.algorithmSpinner).setSelection(agent) }
            instrumentation.waitForIdleSync()
            scenario.onActivity { it.findViewById<RadioGroup>(R.id.voiceAgentMode).check(R.id.voiceAgentAgentMode) }
            repeat(2) {
                scenario.onActivity { assertTrue(it.moveTaskToBack(true)) }
                instrumentation.waitForIdleSync()
                instrumentation.uiAutomation.executeShellCommand(launcher).use {
                    java.io.FileInputStream(it.fileDescriptor).use { stream -> stream.readBytes() }
                }
                instrumentation.waitForIdleSync()
                assertEquals(Lifecycle.State.RESUMED, scenario.state)
                scenario.onActivity {
                    assertEquals(agent, it.findViewById<Spinner>(R.id.algorithmSpinner).selectedItemPosition)
                    assertEquals(R.id.voiceAgentAgentMode, it.findViewById<RadioGroup>(R.id.voiceAgentMode).checkedRadioButtonId)
                }
            }
        }
    }
}
