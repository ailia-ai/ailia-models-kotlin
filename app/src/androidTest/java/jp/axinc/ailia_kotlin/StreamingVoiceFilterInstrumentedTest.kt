package jp.axinc.ailia_kotlin

import android.os.SystemClock
import android.util.Log
import android.view.View
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.sqrt

@RunWith(AndroidJUnit4::class)
class StreamingVoiceFilterInstrumentedTest {
    // Opt in to downloading the models with -e voiceFilterNative true.
    @Test fun filterWavsAndResetStateBetweenRuns() {
        assumeTrue(InstrumentationRegistry.getArguments().getString("voiceFilterNative") == "true")
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            checkFilter(scenario, "ailia Voice Filter", 144000,
                doubleArrayOf(.05584, .11837, .13562, .09540, .05600, .05851, .10658, .03704, .09564, .08146))
            scenario.onActivity { it.onBackPressedDispatcher.onBackPressed() }
            checkFilter(scenario, "DeepFilterNet v3", 129600,
                doubleArrayOf(.12744, .09289, .10316, .09280, .05920, .10364, .06194, .09606, .02314, .000064))
        }
    }

    private fun checkFilter(
        scenario: ActivityScenario<MainActivity>, name: String, samples: Int, expectedRms: DoubleArray,
    ) {
        scenario.onActivity { it.selectModel(MainActivity.AlgorithmType.VOICE_FILTER, name) }
        InstrumentationRegistry.getInstrumentation().waitForIdleSync()
        val result = filterWav(scenario)
        val output = result.outputAudio
        assertEquals(48000, result.sampleRate)
        assertEquals(samples, result.inputAudio.size)
        assertEquals(samples, output.size)
        assertTrue(output.all { it.isFinite() })
        // RMS over consecutive tenths of each WAV, measured with the upstream Python -m sample.
        val width = samples / expectedRms.size
        for ((i, expected) in expectedRms.withIndex()) {
            val power = (i * width until (i + 1) * width).sumOf { output[it].toDouble() * output[it] }
            assertEquals("$name segment $i", expected, sqrt(power / width), .003)
        }
        val repeat = filterWav(scenario)
        Log.i("FilterTest", "$name: ${result.processingTimeMs} / ${repeat.processingTimeMs} ms, $samples samples")
        assertArrayEquals(output, repeat.outputAudio, 1e-5f)
    }

    private fun filterWav(scenario: ActivityScenario<MainActivity>): VoiceFilterResult {
        scenario.onActivity { assertTrue(it.findViewById<View>(R.id.speakerVerifyButton).performClick()) }
        val deadline = SystemClock.elapsedRealtime() + 120000
        var status = ""
        while (SystemClock.elapsedRealtime() < deadline) {
            scenario.onActivity { status = it.findViewById<TextView>(R.id.speakerStatusTextView).text.toString() }
            if (status == "Status: Complete") break
            if (status.contains("failed", true) || status.contains("error", true)) fail(status)
            SystemClock.sleep(100)
        }
        assertEquals("Status: Complete", status)
        lateinit var result: VoiceFilterResult
        scenario.onActivity {
            assertTrue(it.findViewById<View>(R.id.voiceFilterPlayInputButton).isEnabled)
            assertTrue(it.findViewById<View>(R.id.voiceFilterPlayOutputButton).isEnabled)
            result = checkNotNull(it.latestVoiceFilterResult)
        }
        return result
    }
}
