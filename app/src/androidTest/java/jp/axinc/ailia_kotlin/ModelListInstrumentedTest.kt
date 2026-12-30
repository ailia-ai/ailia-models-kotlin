package jp.axinc.ailia_kotlin

import android.os.SystemClock
import android.view.View
import android.view.ViewGroup
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import androidx.appcompat.widget.SearchView
import androidx.core.view.children
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import jp.axinc.ailia_kotlin.MainActivity.AlgorithmType
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

private fun MainActivity.rows() = findViewById<ViewGroup>(R.id.modelListItems).children
    .filter { it.tag is AlgorithmType && it.isShown }

internal fun MainActivity.selectModel(algorithm: AlgorithmType, name: String? = null) {
    val row = rows().single {
        it.tag == algorithm && (name == null || it.findViewById<TextView>(R.id.modelName).text == name)
    }
    assertTrue(row.performClick())
}

@RunWith(AndroidJUnit4::class)
class ModelListInstrumentedTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()

    @Test fun everyFeatureAndModelOpensFromTheListAndReturns() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            lateinit var models: List<View>
            scenario.onActivity { activity ->
                assertTrue(activity.findViewById<View>(R.id.modelList).isShown)
                assertFalse(activity.findViewById<View>(R.id.rootScrollView).isShown)
                models = activity.rows().toList()
                assertEquals(AlgorithmType.values().toSet() - AlgorithmType.SETTINGS, models.map { it.tag }.toSet())
                val categories = models.map { activity.modelCategory(it.tag as AlgorithmType) }
                assertEquals(categories.sortedWith(String.CASE_INSENSITIVE_ORDER), categories)
                val speaker = models.single { it.tag == AlgorithmType.SPEAKER_VERIFICATION }
                assertEquals("WeSpeaker ResNet34 (VoxCeleb)", speaker.findViewById<TextView>(R.id.modelName).text)
                val filters = models.filter { it.tag == AlgorithmType.VOICE_FILTER }
                assertEquals(
                    listOf("ailia Voice Filter", "DeepFilterNet v3", "VoiceFilter + GE2E"),
                    filters.map { it.findViewById<TextView>(R.id.modelName).text.toString() },
                )
                for ((category, rows) in models.groupBy { it.tag }) {
                    val names = rows.map { it.findViewById<TextView>(R.id.modelName).text.toString() }
                    assertEquals(category.toString(), names.sortedWith(String.CASE_INSENSITIVE_ORDER), names)
                }
                assertEquals(4, models.count { it.tag == AlgorithmType.OBJECT_DETECTION })
                assertEquals(5, models.count { it.tag == AlgorithmType.CLASSIFICATION })
                assertEquals(SpeechModelType.values().size, models.count { it.tag == AlgorithmType.SPEECH_TO_TEXT })
                assertEquals(VoiceModelType.values().size, models.count { it.tag == AlgorithmType.TEXT_TO_SPEECH })
            }
            for (row in models) {
                val feature = row.tag as AlgorithmType
                scenario.onActivity {
                    assertTrue(row.isShown)
                    assertTrue(row.performClick())
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity { activity ->
                    assertFalse(activity.findViewById<View>(R.id.modelList).isShown)
                    assertTrue(activity.findViewById<View>(R.id.rootScrollView).isShown)
                    assertEquals(feature.label, activity.title)
                    val name = row.findViewById<TextView>(R.id.modelName).text.toString()
                    if (feature == AlgorithmType.VOICE_FILTER) {
                        for (id in listOf(R.id.speakerProfileSpinner, R.id.speakerRegisterButton, R.id.speakerReferencePlayButton)) {
                            assertEquals(name, name != "DeepFilterNet v3", activity.findViewById<View>(id).isShown)
                        }
                    }
                    if (feature == AlgorithmType.VOICE_AGENT) {
                        assertEquals("ailia Voice Agent", name)
                        assertTrue(activity.findViewById<Spinner>(R.id.voiceAgentLlmModel).isShown)
                    } else {
                        assertTrue(activity.findViewById<TextView>(R.id.modelTitle).text.startsWith(name))
                    }
                    activity.onBackPressedDispatcher.onBackPressed()
                    assertTrue(activity.findViewById<View>(R.id.modelList).isShown)
                    assertFalse(activity.findViewById<View>(R.id.llmInputBar).isShown)
                }
            }
        }
    }

    @Test fun languageModelsHaveOneHeadingAndSearchableSubcategories() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val items = activity.findViewById<ViewGroup>(R.id.modelListItems)
                val search = activity.findViewById<SearchView>(R.id.modelSearch)
                fun headings(id: Int) = items.children.filter { it.isShown }
                    .mapNotNull { it.findViewById<TextView>(id)?.text?.toString() }.toList()

                val features = listOf("LLM", "VLM", "ALM", "ToolUse")
                assertEquals(1, headings(R.id.modelCategory).count { it == "Language Models" })
                assertTrue(headings(R.id.modelCategory).none { it in features })
                assertEquals(features, headings(R.id.modelSubcategory))
                search.setQuery("language models", false)
                assertEquals(listOf("Language Models"), headings(R.id.modelCategory))
                assertEquals(features, activity.rows().map { (it.tag as AlgorithmType).label }.distinct().toList())
                search.setQuery("ToolUse Gemma 4 E2B", false)
                assertEquals(listOf("Language Models"), headings(R.id.modelCategory))
                assertEquals(listOf("ToolUse"), headings(R.id.modelSubcategory))
                activity.selectModel(AlgorithmType.TOOL_USE)
                assertEquals("ToolUse", activity.title)
                activity.onSupportNavigateUp()
                search.setQuery("yolox", false)
                assertFalse("Language Models" in headings(R.id.modelCategory))
                assertTrue(headings(R.id.modelSubcategory).isEmpty())
            }
        }
    }

    @Test fun searchAndUpPreserveTheListAndSwitchRuntime() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val search = activity.findViewById<SearchView>(R.id.modelSearch)
                search.setQuery("unknown model", false)
                assertTrue(activity.findViewById<View>(R.id.modelNoResults).isShown)
                search.setQuery("yolox onnx", false)
                assertEquals(2, activity.rows().count())
                search.setQuery("yolox-s", false)
                assertEquals(4, activity.rows().count())
                val rows = activity.rows().filter { it.tag == AlgorithmType.OBJECT_DETECTION }.toList()
                assertEquals(2, rows.size)
                for ((i, runtime) in listOf("ONNX", "TFLite").withIndex()) {
                    assertTrue(rows[i].performClick())
                    assertEquals("YOLOX-S ($runtime)", activity.findViewById<TextView>(R.id.modelTitle).text)
                    val backend = activity.findViewById<Spinner>(R.id.envSpinner)
                    assertEquals(runtime == "TFLite", backend.selectedItem == "NNAPI")
                    assertTrue(activity.onSupportNavigateUp())
                    assertEquals("yolox-s", search.query.toString())
                }
                search.setQuery("", false)
            }
            instrumentation.waitForIdleSync()
            scenario.onActivity { activity ->
                val scroll = activity.findViewById<ScrollView>(R.id.modelListScroll)
                scroll.scrollTo(0, 300)
                assertTrue(activity.findViewById<View>(R.id.actionSettings).performClick())
                assertTrue(activity.findViewById<View>(R.id.settingsDeleteQnnLabel).isShown)
            }
            instrumentation.waitForIdleSync()
            scenario.onActivity { activity ->
                assertFalse(activity.findViewById<View>(R.id.actionSettings)?.isShown == true)
                activity.onSupportNavigateUp()
            }
            instrumentation.waitForIdleSync()
            scenario.onActivity {
                assertTrue(it.findViewById<View>(R.id.actionSettings).isShown)
                assertEquals(300, it.findViewById<ScrollView>(R.id.modelListScroll).scrollY)
            }
        }
    }

    @Test fun returningToTheListKeepsVoiceAgentSettings() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                activity.selectModel(AlgorithmType.VOICE_AGENT)
                val model = activity.findViewById<Spinner>(R.id.voiceAgentLlmModel)
                val other = 1 - model.selectedItemPosition
                model.setSelection(other)
                activity.onBackPressedDispatcher.onBackPressed()
                activity.selectModel(AlgorithmType.POSE_ESTIMATION)
                activity.onSupportNavigateUp()
                activity.selectModel(AlgorithmType.VOICE_AGENT)
                assertEquals(other, model.selectedItemPosition)
            }
        }
    }

    @Test fun switchingDuringCachedPoseInferenceDoesNotOverwriteTheNextScreen() {
        val directory = ModelDownloader.modelDirectory(instrumentation.targetContext)
        val file = "lightweight-human-pose-estimation.opt.onnx"
        assumeTrue(directory.resolve(file).isFile && directory.resolve("$file.prototxt").isFile)
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { it.selectModel(AlgorithmType.POSE_ESTIMATION) }
            instrumentation.waitForIdleSync()
            scenario.onActivity { assertTrue(it.findViewById<View>(R.id.visionRunButton).performClick()) }
            val deadline = SystemClock.elapsedRealtime() + 30000
            var ready = false
            while (!ready && SystemClock.elapsedRealtime() < deadline) {
                scenario.onActivity {
                    val time = it.findViewById<TextView>(R.id.processingTimeTextView).text
                    ready = it.findViewById<View>(R.id.visionRunButton).isEnabled &&
                        time.startsWith("Processing Time: ") && !time.contains("--")
                }
                if (!ready) SystemClock.sleep(100)
            }
            assertTrue("Pose inference did not complete", ready)
            scenario.onActivity { activity ->
                assertTrue(activity.findViewById<View>(R.id.visionRunButton).performClick())
                activity.onBackPressedDispatcher.onBackPressed()
                activity.selectModel(AlgorithmType.TOKENIZE)
            }
            val switched = SystemClock.elapsedRealtime() + 10000
            do {
                scenario.onActivity { ready = it.findViewById<View>(R.id.tokenizerInputEditText).isShown }
                if (!ready) SystemClock.sleep(100)
            } while (!ready && SystemClock.elapsedRealtime() < switched)
            assertTrue("Tokenize did not open", ready)
            scenario.onActivity {
                assertEquals("Processing Time: -- ms", it.findViewById<TextView>(R.id.processingTimeTextView).text)
            }
        }
    }
}
