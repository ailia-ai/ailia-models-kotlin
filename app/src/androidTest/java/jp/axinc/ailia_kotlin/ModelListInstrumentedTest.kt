package jp.axinc.ailia_kotlin

import android.os.SystemClock
import android.view.View
import android.view.ViewGroup
import android.widget.RadioGroup
import android.widget.ListAdapter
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
                assertEquals(3, models.count { it.tag == AlgorithmType.OBJECT_DETECTION })
                assertEquals(3, models.count { it.tag == AlgorithmType.CLASSIFICATION })
                assertEquals(1, models.count { it.tag == AlgorithmType.TRACKING })
                for (row in models) {
                    val name = row.findViewById<TextView>(R.id.modelName).text.toString()
                    val badge = row.findViewById<TextView>(R.id.modelVariant)
                    val backend = when (row.tag) {
                        AlgorithmType.POSE_ESTIMATION, AlgorithmType.OBJECT_DETECTION,
                        AlgorithmType.TRACKING, AlgorithmType.CLASSIFICATION,
                        AlgorithmType.BACKGROUND_REMOVAL, AlgorithmType.TOKENIZE,
                        AlgorithmType.SPEAKER_VERIFICATION, AlgorithmType.VOICE_FILTER -> continue
                        AlgorithmType.SPEECH_TO_TEXT -> SpeechNpuModel.of(SpeechModelType.values().single { it.displayName == name })?.backend
                        AlgorithmType.TEXT_TO_SPEECH -> VoiceNpuModel.of(VoiceModelType.values().single { it.displayName == name })?.backend
                        else -> LLMModelType.values().find { it.displayName == name }
                            ?.takeIf { LlmNpu.isAvailable(it) }?.let { LlmNpu.backendName }
                    }
                    assertEquals(name, backend, badge.text.toString().takeIf { badge.isShown })
                }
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
                    val env = activity.findViewById<Spinner>(R.id.envSpinner)
                    fun checkNeuronDefault() {
                        val adapter = env.adapter as ListAdapter
                        val neuron = (0 until adapter.count).firstOrNull { index ->
                            adapter.isEnabled(index) && adapter.getItem(index).toString().contains("Neuron", ignoreCase = true)
                        }
                        if (neuron != null) assertEquals(name, neuron, env.selectedItemPosition)
                    }
                    if (env.isShown) {
                        checkNeuronDefault()
                        val adapter = env.adapter as ListAdapter
                        val expected = (0 until adapter.count).firstNotNullOfOrNull { index ->
                            val item = adapter.getItem(index).toString()
                            when {
                                !adapter.isEnabled(index) -> null
                                item.contains("QNN", ignoreCase = true) -> "QNN"
                                item.contains("Neuron", ignoreCase = true) -> "Neuron"
                                else -> null
                            }
                        }
                        val badge = row.findViewById<TextView>(R.id.modelVariant)
                        assertEquals(name, expected, badge.text.toString().takeIf { badge.visibility == View.VISIBLE })
                    }
                    if (feature == AlgorithmType.TEXT_TO_SPEECH) {
                        val voiceEnv = activity.findViewById<Spinner>(R.id.voiceEnvSpinner)
                        val generate = activity.findViewById<View>(R.id.voiceGenerateButton)
                        assertEquals(name, generate.top, voiceEnv.top)
                        assertEquals(name, generate.bottom, voiceEnv.bottom)
                    }
                    if (feature == AlgorithmType.VOICE_FILTER) {
                        for (id in listOf(R.id.speakerProfileSpinner, R.id.speakerRegisterButton, R.id.speakerReferencePlayButton)) {
                            assertEquals(name, name != "DeepFilterNet v3", activity.findViewById<View>(id).isShown)
                        }
                    }
                    val dual = name in setOf("MobileNetV2", "ResNet50", "YOLOX-S", "YOLOX-S + ByteTrack")
                    val runtime = activity.findViewById<RadioGroup>(R.id.runtimeRadioGroup)
                    assertEquals(name, dual, runtime.isShown)
                    if (dual) {
                        val backend = activity.findViewById<Spinner>(R.id.envSpinner)
                        assertEquals(R.id.onnxRadioButton, runtime.checkedRadioButtonId)
                        activity.findViewById<View>(R.id.tfliteRadioButton).performClick()
                        assertEquals(R.id.tfliteRadioButton, runtime.checkedRadioButtonId)
                        assertEquals("NNAPI", backend.selectedItem)
                        activity.findViewById<View>(R.id.onnxRadioButton).performClick()
                        assertEquals(R.id.onnxRadioButton, runtime.checkedRadioButtonId)
                        assertFalse(backend.selectedItem == "NNAPI")
                        checkNeuronDefault()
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
                search.setQuery("tflite", false)
                assertEquals(4, activity.rows().count())
                search.setQuery("yolox-s", false)
                assertEquals(2, activity.rows().count())
                activity.selectModel(AlgorithmType.OBJECT_DETECTION)
                activity.findViewById<View>(R.id.tfliteRadioButton).performClick()
                assertEquals("NNAPI", activity.findViewById<Spinner>(R.id.envSpinner).selectedItem)
                assertTrue(activity.onSupportNavigateUp())
                assertEquals("yolox-s", search.query.toString())
                activity.selectModel(AlgorithmType.TRACKING)
                assertEquals(R.id.onnxRadioButton, activity.findViewById<RadioGroup>(R.id.runtimeRadioGroup).checkedRadioButtonId)
                activity.onSupportNavigateUp()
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

    @Test fun cachedYoloxRunsOnBothRuntimesWithoutLeavingTheScreen() {
        val directory = ModelDownloader.modelDirectory(instrumentation.targetContext)
        val files = listOf("yolox_s.opt.onnx", "yolox_s.opt.onnx.prototxt", "yolox_s_full_integer_quant.opt.tflite")
        assumeTrue(files.all { directory.resolve(it).isFile })
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            fun awaitResult(condition: (MainActivity) -> Boolean) {
                val deadline = SystemClock.elapsedRealtime() + 30000
                do {
                    var ready = false
                    scenario.onActivity { ready = condition(it) }
                    if (ready) return
                    SystemClock.sleep(100)
                } while (SystemClock.elapsedRealtime() < deadline)
                scenario.onActivity { throw AssertionError(it.findViewById<TextView>(R.id.processingTimeTextView).text) }
            }
            scenario.onActivity { it.selectModel(AlgorithmType.OBJECT_DETECTION, "YOLOX-S") }
            for (id in listOf(R.id.onnxRadioButton, R.id.tfliteRadioButton, R.id.onnxRadioButton)) {
                scenario.onActivity { it.findViewById<View>(id).performClick() }
                awaitResult { it.findViewById<View>(R.id.visionRunButton).isEnabled }
                scenario.onActivity { activity ->
                    val backend = activity.findViewById<Spinner>(R.id.envSpinner)
                    assertEquals(id == R.id.tfliteRadioButton, backend.selectedItem == "NNAPI")
                    if (id == R.id.tfliteRadioButton) backend.setSelection(0)
                    assertEquals("Processing Time: -- ms", activity.findViewById<TextView>(R.id.processingTimeTextView).text)
                }
                instrumentation.waitForIdleSync()
                scenario.onActivity { assertTrue(it.findViewById<View>(R.id.visionRunButton).performClick()) }
                awaitResult {
                    val time = it.findViewById<TextView>(R.id.processingTimeTextView).text.toString()
                    it.findViewById<View>(R.id.visionRunButton).isEnabled && time.matches(Regex("Processing Time: [0-9]+ms"))
                }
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
