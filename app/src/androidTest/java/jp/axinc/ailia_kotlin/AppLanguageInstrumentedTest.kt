package jp.axinc.ailia_kotlin

import android.os.SystemClock
import android.view.View
import android.widget.Spinner
import android.widget.TextView
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.app.LocaleManagerCompat
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class AppLanguageInstrumentedTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()

    @Test fun instructionsFollowSettingsAndControlsStayEnglish() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            val original = AppCompatDelegate.getApplicationLocales()
            val japaneseOs = LocaleManagerCompat.getSystemLocales(instrumentation.targetContext)[0]?.language == "ja"
            try {
                for ((index, tag) in listOf(2 to "en", 1 to "ja", 0 to "")) {
                    instrumentation.waitForIdleSync()
                    scenario.onActivity { activity ->
                        assertTrue(activity.findViewById<View>(R.id.actionSettings).performClick())
                        activity.findViewById<Spinner>(R.id.settingsLanguage).setSelection(index)
                    }
                    val japanese = tag == "ja" || (tag.isEmpty() && japaneseOs)
                    val deadline = SystemClock.elapsedRealtime() + 8000
                    var applied = false
                    do {
                        SystemClock.sleep(100)
                        instrumentation.waitForIdleSync()
                        scenario.onActivity { activity ->
                            val spinner = activity.findViewById<Spinner>(R.id.settingsLanguage)
                            val note = activity.findViewById<TextView>(R.id.settingsQnnFormatNoteTextView)
                            applied = spinner.isShown && spinner.selectedItemPosition == index &&
                                AppCompatDelegate.getApplicationLocales().toLanguageTags() == tag &&
                                note.text.contains("再起動") == japanese
                        }
                    } while (!applied && SystemClock.elapsedRealtime() < deadline)
                    assertTrue("Display language did not switch to option $index", applied)
                    scenario.onActivity { activity ->
                        activity.onSupportNavigateUp()
                        activity.selectModel(MainActivity.AlgorithmType.PADIM)
                        assertEquals("Anomaly Detection", activity.title)
                        assertEquals("Start camera", activity.findViewById<TextView>(R.id.padimStart).text)
                        assertEquals(japanese, activity.findViewById<TextView>(R.id.padimHint).text.contains("録画"))
                        activity.onSupportNavigateUp()
                        activity.selectModel(MainActivity.AlgorithmType.VOICE_AGENT)
                        assertEquals("Start", activity.findViewById<TextView>(R.id.voiceAgentStart).text)
                        assertEquals(japanese, activity.findViewById<TextView>(R.id.voiceAgentIntro).text.contains("発話"))
                        val bufferNote = activity.findViewById<TextView>(R.id.voiceAgentQwenBufferNote)
                        assertEquals(japanese, bufferNote.text.contains("再生前"))
                        assertEquals("Auto-detect (auto)", activity.findViewById<Spinner>(R.id.voiceAgentQwenLanguage).selectedItem)
                        assertEquals("1.92 s", activity.findViewById<Spinner>(R.id.voiceAgentQwenBuffer).selectedItem)
                        assertEquals(if (japaneseOs) 0 else 1,
                            activity.findViewById<Spinner>(R.id.voiceAgentSpeechLanguage).selectedItemPosition)
                        activity.onSupportNavigateUp()
                    }
                }
            } finally {
                instrumentation.runOnMainSync { AppCompatDelegate.setApplicationLocales(original) }
                instrumentation.waitForIdleSync()
            }
        }
    }
}
