package jp.axinc.ailia_kotlin

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.content.res.Resources
import android.graphics.Color
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.drawable.Drawable
import android.media.AudioManager
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.InputMethodManager
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.RadioGroup
import android.widget.Spinner
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.annotation.IdRes
import androidx.annotation.StringRes
import androidx.appcompat.widget.SwitchCompat
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.os.ConfigurationCompat
import androidx.core.view.WindowCompat
import androidx.exifinterface.media.ExifInterface
import com.google.android.material.button.MaterialButton
import axip.ailia.Ailia
import axip.ailia.AiliaModel
import java.util.concurrent.ExecutorService
import java.io.File
import java.util.Locale
import java.util.concurrent.CancellationException

internal fun voiceAgentUiLocale(primaryLocale: Locale?): Locale =
    if (primaryLocale?.language == Locale.JAPANESE.language) Locale.JAPANESE else Locale.ENGLISH

/** Owns the setup and minimal in-call UI; model work stays in AiliaVoiceAgentSample. */
class VoiceAgentController(
    private val activity: AppCompatActivity,
    executor: ExecutorService,
    private val requestMicrophone: () -> Unit,
    private val requestCamera: () -> Unit,
    private val showSession: (Boolean) -> Unit,
) {
    /** [npu]はNPUモデル(.qnn/.neuron)で実行するか。[qnn]はそのうちQNNで、Graph Switchingを使えるか。 */
    private data class Environment(val name: String, val id: Int, val npu: Boolean = false, val qnn: Boolean = false)
    private val uiLanguage: RadioGroup = activity.findViewById(R.id.voiceAgentUiLanguage)
    private lateinit var strings: Resources
    @StringRes private var errorMessageId = 0
    private var errorDetail: String? = null
    private var finishing = false
    private val sample = AiliaVoiceAgentSample(activity, executor)
    private val speechModels = AiliaVoiceAgentSample.SPEECH_MODELS
    private val llmModels = LLMModelType.GEMMA_4_MODELS
    private val speechModel: Spinner = activity.findViewById(R.id.voiceAgentSpeechModel)
    private val llmModel: Spinner = activity.findViewById(R.id.voiceAgentLlmModel)
    private val speechBackend: Spinner = activity.findViewById(R.id.voiceAgentSpeechBackend)
    private val speechQuantization: Spinner = activity.findViewById(R.id.voiceAgentSpeechQuantization)
    private val voiceQuantization: Spinner = activity.findViewById(R.id.voiceAgentVoiceQuantization)
    private val voiceQuantizationLabel: TextView = activity.findViewById(R.id.voiceAgentVoiceQuantizationLabel)
    private val qwenLanguageLabel: TextView = activity.findViewById(R.id.voiceAgentQwenLanguageLabel)
    private val qwenLanguage: Spinner = activity.findViewById(R.id.voiceAgentQwenLanguage)
    private val qwenHiragana: SwitchCompat = activity.findViewById(R.id.voiceAgentQwenHiragana)
    private val qwenHiraganaNote: TextView = activity.findViewById(R.id.voiceAgentQwenHiraganaNote)
    private val selectedQwenLanguage get() = AiliaVoiceAgentSample.QwenLanguage.values()[qwenLanguage.selectedItemPosition]
    private val qwenBufferPanel: View = activity.findViewById(R.id.voiceAgentQwenBufferPanel)
    private val qwenBuffer: Spinner = activity.findViewById(R.id.voiceAgentQwenBuffer)
    private val speechLanguage: Spinner = activity.findViewById(R.id.voiceAgentSpeechLanguage)
    // Once the user changes the recognition language, preserve it across display language changes.
    private var lastSpeechDefault = AdapterView.INVALID_POSITION
    private var speechLanguageOverridden = false
    private val llmBackend: Spinner = activity.findViewById(R.id.voiceAgentLlmBackend)
    private val mtp: SwitchCompat = activity.findViewById(R.id.voiceAgentMtp)
    private val mtpNote: TextView = activity.findViewById(R.id.voiceAgentMtpNote)
    private val mtpSelections = mutableMapOf(LLMModelType.GEMMA_4_E2B to true, LLMModelType.GEMMA_4_E4B to false)
    private var updatingMtp = false
    private val graphSwitching: SwitchCompat = activity.findViewById(R.id.voiceAgentGraphSwitching)
    private val graphSwitchingNote: TextView = activity.findViewById(R.id.voiceAgentGraphSwitchingNote)
    /** Graph Switchingのモデルごとの選択。初期値は端末とモデルごとの既定値。 */
    private val graphSwitchingSelections = llmModels.associateWith {
        QnnSupport.defaultVoiceAgentQnnGraphSwitching(it)
    }.toMutableMap()
    private var updatingGraphSwitching = false
    private val voiceBackendLabel: TextView = activity.findViewById(R.id.voiceAgentVoiceBackendLabel)
    private val voiceBackend: Spinner = activity.findViewById(R.id.voiceAgentVoiceBackend)
    private val cameraFacing: Spinner = activity.findViewById(R.id.voiceAgentCameraFacing)
    private val cameraFacings = listOf(VoiceAgentCamera.Facing.BACK, VoiceAgentCamera.Facing.FRONT)
    private var sessionCameraFacing = VoiceAgentCamera.Facing.BACK
    private val speechOutput: SwitchCompat = activity.findViewById(R.id.voiceAgentSpeechOutput)
    private val speechOutputNote: TextView = activity.findViewById(R.id.voiceAgentSpeechOutputNote)
    /** Remember the user's speech output choice separately for each Gemma model. */
    private val speechOutputSelections = mutableMapOf<LLMModelType, Boolean>()
    private var updatingSpeechOutput = false
    private val voiceModel: Spinner = activity.findViewById(R.id.voiceAgentVoiceModel)
    private val synthesisModels = AiliaVoiceAgentSample.SynthesisModel.values()
    private val selectedSynthesisModel get() = synthesisModels[voiceModel.selectedItemPosition]
    private var standardVoiceEnvironments = emptyList<Environment>()
    private val voiceModelLabel: TextView = activity.findViewById(R.id.voiceAgentVoiceModelLabel)
    private val voiceModeGroup: RadioGroup = activity.findViewById(R.id.voiceAgentMode)
    private val voiceMode: AiliaVoiceAgentSample.VoiceMode
        get() = if (voiceModeGroup.checkedRadioButtonId == R.id.voiceAgentAgentMode)
            AiliaVoiceAgentSample.VoiceMode.AGENT else AiliaVoiceAgentSample.VoiceMode.TALK
    private val inputMode: RadioGroup = activity.findViewById(R.id.voiceAgentInputMode)
    private val queryPanel: View = activity.findViewById(R.id.voiceAgentQueryPanel)
    private val testQueries: EditText = activity.findViewById(R.id.voiceAgentTestQueries)
    private val start: Button = activity.findViewById(R.id.voiceAgentStart)
    private val end: Button = activity.findViewById(R.id.voiceAgentEnd)
    private val send: MaterialButton = activity.findViewById(R.id.voiceAgentSend)
    private val error: TextView = activity.findViewById(R.id.voiceAgentError)
    private val status: TextView = activity.findViewById(R.id.voiceAgentStatus)
    private val progress: TextView = activity.findViewById(R.id.voiceAgentProgress)
    private val input: TextView = activity.findViewById(R.id.voiceAgentInput)
    private val output: TextView = activity.findViewById(R.id.voiceAgentOutput)
    private val transcriptScroll: ScrollView = activity.findViewById(R.id.voiceAgentTranscriptScroll)
    private val orb: VoiceAgentOrbView = activity.findViewById(R.id.voiceAgentOrb)
    private val temperature: TextView = activity.findViewById(R.id.voiceAgentTemperature)
    private val photo: ImageView = activity.findViewById(R.id.voiceAgentPhoto)
    private val camera = VoiceAgentCamera(activity)
    private var pendingPhoto: ((Result<File>) -> Unit)? = null
    private var photoFile: File? = null
    private var cpuSpeechEnvironments = emptyList<Environment>()
    private lateinit var defaultSpeechEnvironment: Environment
    private var speechEnvironments = emptyList<Environment>()
    private var voiceEnvironments = emptyList<Environment>()
    private var llmBackends = emptyList<LLMBackend>()
    private var preferredLlmBackend = LLMBackend.NPU
    private var selectedLlmBackend = LLMBackend.CPU
    private var disposed = false
    private enum class PermissionAction { START, RESUME }
    private var permissionAction: PermissionAction? = null
    private val root: View = activity.findViewById(R.id.rootLayout)
    private var originalBackground: Drawable? = null
    private var lightStatusBars = false
    private var lightNavigationBars = false
    private var sessionShown = false
    private var actionBarWasVisible = false
    private var currentState: AiliaVoiceAgentSample.State? = null
    private val audioManager = activity.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val focusListener = AudioManager.OnAudioFocusChangeListener { focus -> if (focus < 0) activity.runOnUiThread { stop() } }
    private val back = object : OnBackPressedCallback(false) {
        override fun handleOnBackPressed() = stop()
    }

    init {
        output.addOnLayoutChangeListener { _, _, _, _, bottom, _, _, _, oldBottom ->
            if (bottom != oldBottom) scrollTranscriptToBottom()
        }
        // Android may resolve resources against a secondary language. Only the first OS locale counts.
        val locale = voiceAgentUiLocale(ConfigurationCompat.getLocales(Resources.getSystem().configuration)[0])
        uiLanguage.check(if (locale == Locale.JAPANESE) R.id.voiceAgentJapanese else R.id.voiceAgentEnglish)
        applyUiLanguage(locale)
        uiLanguage.setOnCheckedChangeListener { _, id ->
            applyUiLanguage(if (id == R.id.voiceAgentJapanese) Locale.JAPANESE else Locale.ENGLISH)
        }
        activity.onBackPressedDispatcher.addCallback(activity, back)
        start.setOnClickListener { start() }
        end.setOnClickListener { stop() }
        send.setOnClickListener {
            if (currentState == AiliaVoiceAgentSample.State.LISTENING) {
                sample.submitMicrophoneInput()
            } else if (currentState in AiliaVoiceAgentSample.INTERRUPTIBLE_STATES) {
                val granted = ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
                if (sample.interruptResponse(resumeMicrophone = granted) && !granted) {
                    permissionAction = PermissionAction.RESUME
                    requestMicrophone()
                }
            }
        }
        voiceModeGroup.setOnCheckedChangeListener { _, _ -> updateModeControls() }
        inputMode.setOnCheckedChangeListener { _, checkedId ->
            queryPanel.visibility = if (checkedId == R.id.voiceAgentTestInput) View.VISIBLE else View.GONE
            updateVoiceControls()
        }
        speechOutput.setOnCheckedChangeListener { _, checked ->
            if (!updatingSpeechOutput) speechOutputSelections[llmModels[llmModel.selectedItemPosition]] = checked
            updateVoiceControls()
            updateNotes()
        }
        try {
            setupBackends()
        } catch (e: Exception) {
            Log.e("VoiceAgent", "Cannot load backends", e)
            showError(R.string.voice_agent_backend_error, e.message)
            start.isEnabled = false
        }
    }

    private fun setupBackends() {
        Ailia.SetTemporaryCachePath(activity.cacheDir.absolutePath)
        val environments = AiliaModel.getEnvironments().filter { isSelectableAiliaEnvironment(it.name) }
        val cpu = environments.filter { !QnnSupport.isQnnEnvironmentName(it.name) }
        if (cpu.isEmpty()) {
            showError(R.string.voice_agent_no_backend)
            start.isEnabled = false
            return
        }
        val cpuIndex = preferredBlasThenCpuEnvironmentIndex(cpu.map { it.type })
        cpuSpeechEnvironments = cpu.map { Environment(it.name, it.id) }
        defaultSpeechEnvironment = cpuSpeechEnvironments[cpuIndex]
        standardVoiceEnvironments = environments.filter {
            !QnnSupport.isQnnEnvironmentName(it.name) || QnnSupport.isFp16Supported()
        }.map { Environment(it.name, it.id) }
        val synthesisDefault = AiliaVoiceAgentSample.defaultSynthesisModel()
        val speechOutputDefault = VoiceNpuModel.of(synthesisDefault.npuType) != null
        llmModels.forEach { speechOutputSelections[it] = speechOutputDefault && AiliaVoiceAgentSample.isSpeechOutputDefault(it) }
        configure(voiceModel, synthesisModels.map { it.displayName }, synthesisModels.indexOf(synthesisDefault))
        configure(speechModel, speechModels.map { it.displayName },
            speechModels.indexOf(AiliaVoiceAgentSample.defaultSpeechModel()).coerceAtLeast(0))
        configure(llmModel, llmModels.map { it.displayName },
            llmModels.indexOf(AiliaVoiceAgentSample.defaultLlmModel()))
        mtp.setOnCheckedChangeListener { _, enabled ->
            if (!updatingMtp) mtpSelections[llmModels[llmModel.selectedItemPosition]] = enabled
        }
        graphSwitching.setOnCheckedChangeListener { _, enabled ->
            if (!updatingGraphSwitching) graphSwitchingSelections[llmModels[llmModel.selectedItemPosition]] = enabled
        }
        updateSpeechBackends()
        updateLlmBackends()
        speechModel.onItemSelectedListener = selectionListener { updateSpeechBackends() }
        llmModel.onItemSelectedListener = selectionListener {
            updateLlmBackends()
            updateSpeechOutputControls()
        }
        updateVoiceBackends()
        qwenLanguage.onItemSelectedListener = selectionListener { updateVoiceControls() }
        voiceModel.onItemSelectedListener = selectionListener {
            updateVoiceBackends()
            updateVoiceControls()
        }
        updateSpeechOutputControls()
    }

    /** Rebind text in place so the model settings and edited queries survive a language change. */
    private fun applyUiLanguage(locale: Locale) {
        strings = activity.createConfigurationContext(Configuration().apply { setLocale(locale) }).resources
        fun label(@IdRes id: Int, @StringRes text: Int, spinner: Spinner? = null) {
            val value = strings.getString(text)
            activity.findViewById<TextView>(id).text = value
            spinner?.prompt = value
        }
        label(R.id.voiceAgentUiLanguageLabel, R.string.voice_agent_ui_language)
        label(R.id.voiceAgentIntro, R.string.voice_agent_intro)
        label(R.id.voiceAgentModeLabel, R.string.voice_agent_mode)
        updateModeControls()
        label(R.id.voiceAgentTools, R.string.voice_agent_tools)
        label(R.id.voiceAgentCameraLabel, R.string.voice_agent_camera, cameraFacing)
        configure(cameraFacing, listOf(strings.getString(R.string.voice_agent_camera_back),
            strings.getString(R.string.voice_agent_camera_front)), cameraFacing.selectedItemPosition.coerceAtLeast(0))
        label(R.id.voiceAgentMicInput, R.string.voice_agent_input_mic)
        label(R.id.voiceAgentTestInput, R.string.voice_agent_input_test)
        label(R.id.voiceAgentTestNote, R.string.voice_agent_test_note)
        testQueries.hint = strings.getString(R.string.voice_agent_query_hint)
        label(R.id.voiceAgentSpeechModelLabel, R.string.voice_agent_speech_model, speechModel)
        label(R.id.voiceAgentSpeechBackendLabel, R.string.voice_agent_speech_backend, speechBackend)
        label(R.id.voiceAgentSpeechQuantizationLabel, R.string.voice_agent_speech_quantization, speechQuantization)
        label(R.id.voiceAgentVoiceQuantizationLabel, R.string.voice_agent_voice_quantization, voiceQuantization)
        label(R.id.voiceAgentQwenLanguageLabel, R.string.voice_agent_qwen_language, qwenLanguage)
        configure(qwenLanguage, strings.getStringArray(R.array.voice_agent_qwen_languages).toList(),
            qwenLanguage.selectedItemPosition.takeIf { it >= 0 } ?: AiliaVoiceAgentSample.QwenLanguage.AUTO.ordinal)
        label(R.id.voiceAgentQwenHiragana, R.string.voice_agent_qwen_hiragana)
        label(R.id.voiceAgentQwenHiraganaNote, R.string.voice_agent_qwen_hiragana_note)
        label(R.id.voiceAgentQwenBufferLabel, R.string.voice_agent_qwen_buffer, qwenBuffer)
        label(R.id.voiceAgentQwenBufferNote, R.string.voice_agent_qwen_buffer_note)
        val options = VoiceAgentQwenPlayback.BUFFER_OPTIONS_MS
        val selectedBuffer = qwenBuffer.selectedItemPosition.takeIf { it in options.indices }
            ?: options.indexOf(VoiceAgentQwenPlayback.DEFAULT_BUFFER_MS)
        configure(qwenBuffer, options.map { ms ->
            if (ms == 0) strings.getString(R.string.voice_agent_qwen_immediate)
            else strings.getString(R.string.voice_agent_qwen_seconds, ms / 1000.0)
        }, selectedBuffer)
        speechQuantization.setupQuantization(strings) { mode ->
            if (mode == QuantizationMode.INT8) selectCpu(speechBackend, speechEnvironments)
        }
        voiceQuantization.setupQuantization(strings) { mode ->
            if (mode == QuantizationMode.INT8) selectCpu(voiceBackend, voiceEnvironments)
        }
        label(R.id.voiceAgentSpeechLanguageLabel, R.string.voice_agent_speech_language, speechLanguage)
        val selected = speechLanguage.selectedItemPosition
        if (selected != lastSpeechDefault) speechLanguageOverridden = true
        val defaultLanguage = if (locale == Locale.JAPANESE) AiliaVoiceAgentSample.SPEECH_LANGUAGE_JA
            else AiliaVoiceAgentSample.SPEECH_LANGUAGE_AUTO
        lastSpeechDefault = AiliaVoiceAgentSample.SPEECH_LANGUAGES.indexOf(defaultLanguage)
        configure(speechLanguage, strings.getStringArray(R.array.voice_agent_speech_languages).toList(),
            if (speechLanguageOverridden) selected else lastSpeechDefault)
        label(R.id.voiceAgentLlmModelLabel, R.string.voice_agent_llm_model, llmModel)
        label(R.id.voiceAgentLlmBackendLabel, R.string.voice_agent_llm_backend, llmBackend)
        mtp.text = strings.getString(R.string.voice_agent_mtp)
        graphSwitching.text = strings.getString(R.string.voice_agent_graph_switching)
        speechOutput.text = strings.getString(R.string.voice_agent_speech_output)
        updateNotes()
        label(R.id.voiceAgentVoiceModelLabel, R.string.voice_agent_voice_model, voiceModel)
        label(R.id.voiceAgentVoiceBackendLabel, R.string.voice_agent_voice_backend, voiceBackend)
        updateVoiceBackendLabel()
        label(R.id.voiceAgentDownloadNote, R.string.voice_agent_download_note)
        start.text = strings.getString(if (finishing) R.string.voice_agent_finishing else R.string.voice_agent_start)
        if (errorMessageId != 0) showError(errorMessageId, errorDetail)
        photo.contentDescription = strings.getString(R.string.voice_agent_photo)
        input.contentDescription = strings.getString(R.string.voice_agent_input)
        output.contentDescription = strings.getString(R.string.voice_agent_output)
    }

    private fun updateNotes() {
        mtpNote.text = strings.getString(if (mtp.isEnabled) R.string.voice_agent_mtp_note
            else R.string.voice_agent_mtp_unavailable)
        graphSwitchingNote.text = strings.getString(if (graphSwitching.isEnabled) R.string.voice_agent_graph_switching_note
            else R.string.voice_agent_graph_switching_unavailable)
        val llm = llmModels.getOrNull(llmModel.selectedItemPosition)
        speechOutputNote.text = strings.getString(
            if (llm != null && !AiliaVoiceAgentSample.isSpeechOutputDefault(llm)) R.string.voice_agent_speech_output_e4b_note
            else R.string.voice_agent_speech_output_note)
    }

    private fun configure(spinner: Spinner, names: List<String>, selection: Int) {
        spinner.adapter = ArrayAdapter(activity, android.R.layout.simple_spinner_item, names).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        spinner.setSelection(selection)
    }

    private fun selectionListener(action: () -> Unit) = object : AdapterView.OnItemSelectedListener {
        override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) = action()
        override fun onNothingSelected(parent: AdapterView<*>?) = Unit
    }

    private fun selectCpu(backend: Spinner, environments: List<Environment>) {
        val index = environments.indexOfFirst { !it.npu && it.id == QuantizationMode.CPU_ENV_ID }
        if (index >= 0) backend.setSelection(index)
    }

    private fun updateSpeechBackends() {
        val previous = speechEnvironments.getOrNull(speechBackend.selectedItemPosition)
        val npu = SpeechNpuModel.of(speechModels[speechModel.selectedItemPosition])?.let {
            Environment("${it.backend} (NPU) ${it.socName}", defaultSpeechEnvironment.id,
                npu = true, qnn = it.isQnn)
        }
        speechEnvironments = cpuSpeechEnvironments + listOfNotNull(npu)
        // NPUをGemmaだけに使う端末(sm8475)では、Whisperを選んでもCPU(BLAS)を既定にする
        val npuDefault = npu.takeUnless { QnnSupport.voiceAgentLlmOnlyNpu() }
        val preferred = previous ?: npuDefault ?: defaultSpeechEnvironment
        val selection = speechEnvironments.indexOf(preferred).takeIf { it >= 0 }
            ?: speechEnvironments.indexOf(defaultSpeechEnvironment)
        configure(speechBackend, speechEnvironments.map { it.name }, selection)
        speechBackend.onItemSelectedListener = selectionListener {
            val backend = speechEnvironments[speechBackend.selectedItemPosition]
            speechQuantization.resetQuantizationIfUnsupported(backend.id, backend.npu)
            updateGraphSwitchingControls()
        }
        updateGraphSwitchingControls()
    }

    private fun updateModeControls() {
        val agent = voiceMode == AiliaVoiceAgentSample.VoiceMode.AGENT
        val cameraAvailable = agent && QnnSupport.voiceAgentPhotoSupported(selectedLlmBackend)
        activity.findViewById<View>(R.id.voiceAgentTools).visibility = if (agent) View.VISIBLE else View.GONE
        activity.findViewById<TextView>(R.id.voiceAgentToolsDescription).text = strings.getString(when {
            !agent -> R.string.voice_agent_talk_description
            cameraAvailable -> R.string.voice_agent_tools_description
            else -> R.string.voice_agent_ac_description
        })
        cameraFacing.visibility = if (cameraAvailable) View.VISIBLE else View.GONE
        activity.findViewById<View>(R.id.voiceAgentCameraLabel).visibility = cameraFacing.visibility
    }

    private fun updateLlmBackends() {
        llmBackend.onItemSelectedListener = null
        llmBackends = LLMBackend.values().filter {
            it != LLMBackend.NPU || LlmNpu.isAvailable(llmModels[llmModel.selectedItemPosition])
        }
        // Preserve the preferred backend when a model temporarily requires CPU.
        selectedLlmBackend = preferredLlmBackend.takeIf { it in llmBackends } ?: LLMBackend.CPU
        updateModeControls()
        configure(llmBackend, llmBackends.map { it.displayName }, llmBackends.indexOf(selectedLlmBackend))
        llmBackend.onItemSelectedListener = selectionListener {
            val backend = llmBackends[llmBackend.selectedItemPosition]
            if (backend != selectedLlmBackend) {
                selectedLlmBackend = backend
                preferredLlmBackend = backend
                updateModeControls()
                updateMtpControls()
                updateGraphSwitchingControls()
            }
        }
        updateMtpControls()
        updateGraphSwitchingControls()
    }

    /** 選んでいる音声合成のバックエンド。 */
    private val selectedVoiceEnvironment: Environment?
        get() = voiceEnvironments.getOrNull(voiceBackend.selectedItemPosition)

    private fun updateVoiceBackends() {
        val previous = selectedVoiceEnvironment
        val npu = VoiceNpuModel.of(selectedSynthesisModel.npuType)?.let {
            Environment("${it.backend} (NPU) ${it.socName}", defaultSpeechEnvironment.id,
                npu = true, qnn = it.isQnn)
        }
        voiceBackend.onItemSelectedListener = null
        voiceEnvironments = standardVoiceEnvironments + listOfNotNull(npu)
        val preferred = previous ?: npu?.takeUnless { QnnSupport.voiceAgentLlmOnlyNpu() }
        val index = voiceEnvironments.indexOfFirst { it == preferred }.takeIf { it >= 0 }
            ?: voiceEnvironments.indexOf(defaultSpeechEnvironment)
        configure(voiceBackend, voiceEnvironments.map { it.name }, index)
        voiceBackend.onItemSelectedListener = selectionListener { onVoiceBackendChanged() }
        onVoiceBackendChanged()
    }

    private fun onVoiceBackendChanged() {
        selectedVoiceEnvironment?.let { voiceQuantization.resetQuantizationIfUnsupported(it.id, it.npu) }
        updateVoiceBackendLabel()
        updateGraphSwitchingControls()
    }

    private fun updateVoiceBackendLabel() {
        val model = synthesisModels.getOrNull(voiceModel.selectedItemPosition) ?: return
        val backend = strings.getString(R.string.voice_agent_voice_backend)
        voiceBackendLabel.text = if (model.standardType != model.npuType && selectedVoiceEnvironment?.npu != true)
            "$backend · ${model.standardType.displayName}" else backend
    }

    /** Graph SwitchingはQNNでのみ使えるため、音声認識・テキスト生成・音声合成のどれもQNNでなければ無効にする。 */
    private fun updateGraphSwitchingControls() {
        val speechQnn = speechEnvironments.getOrNull(speechBackend.selectedItemPosition)?.qnn == true
        val voiceQnn = selectedVoiceEnvironment?.qnn == true
        val supported = speechQnn || voiceQnn || LlmNpu.isQnn(selectedLlmBackend)
        updatingGraphSwitching = true
        graphSwitching.isEnabled = supported
        graphSwitching.isChecked = supported && graphSwitchingSelections.getValue(llmModels[llmModel.selectedItemPosition])
        graphSwitching.alpha = if (supported) 1f else .4f
        updateNotes()
        updatingGraphSwitching = false
    }

    private fun updateMtpControls() {
        val model = llmModels[llmModel.selectedItemPosition]
        val supported = LLMMtp.assistantFileName(model, selectedLlmBackend) != null
        updatingMtp = true
        mtp.isEnabled = supported
        mtp.isChecked = supported && mtpSelections.getValue(model)
        mtp.alpha = if (supported) 1f else .4f
        updateNotes()
        updatingMtp = false
    }

    private fun updateSpeechOutputControls() {
        updatingSpeechOutput = true
        speechOutput.isChecked = speechOutputSelections.getValue(llmModels[llmModel.selectedItemPosition])
        updateNotes()
        updatingSpeechOutput = false
        updateVoiceControls()
    }

    private fun updateVoiceControls() {
        val needed = speechOutput.isChecked || inputMode.checkedRadioButtonId == R.id.voiceAgentTestInput
        voiceModel.isEnabled = needed
        voiceBackend.isEnabled = needed
        voiceBackend.alpha = if (needed) 1f else .4f
        voiceModel.alpha = voiceBackend.alpha
        voiceModelLabel.alpha = voiceBackend.alpha
        voiceBackendLabel.alpha = voiceBackend.alpha
        voiceQuantization.isEnabled = needed
        voiceQuantization.alpha = voiceBackend.alpha
        voiceQuantizationLabel.alpha = voiceBackend.alpha
        val qwenVisibility = if (selectedSynthesisModel == AiliaVoiceAgentSample.SynthesisModel.QWEN3_TTS)
            View.VISIBLE else View.GONE
        qwenLanguageLabel.visibility = qwenVisibility
        qwenLanguage.visibility = qwenVisibility
        qwenLanguage.isEnabled = needed
        qwenLanguage.alpha = voiceBackend.alpha
        qwenLanguageLabel.alpha = voiceBackend.alpha
        qwenHiragana.isEnabled = needed && selectedQwenLanguage != AiliaVoiceAgentSample.QwenLanguage.EN
        for (view in listOf(qwenHiragana, qwenHiraganaNote)) {
            view.visibility = qwenVisibility
            view.alpha = if (qwenHiragana.isEnabled) 1f else .4f
        }
        qwenBufferPanel.visibility = qwenVisibility
        qwenBuffer.isEnabled = speechOutput.isChecked
        qwenBufferPanel.alpha = if (speechOutput.isChecked) 1f else .4f
    }

    @Suppress("DEPRECATION")
    fun start() {
        if (disposed || !start.isEnabled || sample.isActive) return
        val mode = if (inputMode.checkedRadioButtonId == R.id.voiceAgentTestInput)
            AiliaVoiceAgentSample.InputMode.SYNTHESIZED_QUERIES else AiliaVoiceAgentSample.InputMode.MICROPHONE
        val queries = testQueries.text.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
        if (mode == AiliaVoiceAgentSample.InputMode.SYNTHESIZED_QUERIES && queries.isEmpty()) {
            showError(R.string.voice_agent_query_required)
            return
        }
        if (mode == AiliaVoiceAgentSample.InputMode.MICROPHONE &&
            ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            permissionAction = PermissionAction.START
            requestMicrophone()
            return
        }
        if (audioManager.requestAudioFocus(focusListener, AudioManager.STREAM_MUSIC, AudioManager.AUDIOFOCUS_GAIN_TRANSIENT) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
            showError(R.string.voice_agent_audio_busy)
            return
        }
        val speech = speechEnvironments[speechBackend.selectedItemPosition]
        if (cameraFacing.isShown) sessionCameraFacing = cameraFacings[cameraFacing.selectedItemPosition]
        val voice = voiceEnvironments[voiceBackend.selectedItemPosition]
        val config = AiliaVoiceAgentSample.Config(speech.id, speech.npu,
            llmBackends[llmBackend.selectedItemPosition], voice.id, voiceNpu = voice.npu,
            synthesisModel = selectedSynthesisModel,
            qwenLanguage = selectedQwenLanguage,
            qwenHiraganaEnabled = qwenHiragana.isChecked,
            qwenStartBufferMs = VoiceAgentQwenPlayback.BUFFER_OPTIONS_MS[qwenBuffer.selectedItemPosition],
            voiceMode = voiceMode, inputMode = mode, testQueries = queries, speechOutputEnabled = speechOutput.isChecked,
            speechModelType = speechModels[speechModel.selectedItemPosition],
            speechQuantization = speechQuantization.quantizationMode,
            voiceQuantization = voiceQuantization.quantizationMode,
            llmModelType = llmModels[llmModel.selectedItemPosition], mtpEnabled = mtp.isChecked,
            qnnGraphSwitching = graphSwitching.isChecked,
            speechLanguage = AiliaVoiceAgentSample.SPEECH_LANGUAGES[speechLanguage.selectedItemPosition])
        errorMessageId = 0
        errorDetail = null
        error.visibility = View.GONE
        clearToolViews()
        input.text = ""
        output.text = ""
        end.contentDescription = strings.getString(R.string.voice_agent_end)
        send.visibility = if (mode == AiliaVoiceAgentSample.InputMode.MICROPHONE) View.VISIBLE else View.GONE
        send.isEnabled = false
        send.setIconResource(R.drawable.ic_send)
        send.contentDescription = strings.getString(R.string.voice_agent_send)
        progress.text = strings.getString(R.string.voice_agent_preparing_models)
        progress.visibility = View.VISIBLE
        actionBarWasVisible = activity.supportActionBar?.isShowing == true
        originalBackground = root.background
        root.setBackgroundColor(Color.BLACK)
        val bars = WindowCompat.getInsetsController(activity.window, root)
        lightStatusBars = bars.isAppearanceLightStatusBars
        lightNavigationBars = bars.isAppearanceLightNavigationBars
        bars.isAppearanceLightStatusBars = false
        bars.isAppearanceLightNavigationBars = false
        sessionShown = true
        activity.supportActionBar?.hide()
        activity.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        start.isEnabled = false
        back.isEnabled = true
        testQueries.clearFocus()
        (activity.getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager)
            .hideSoftInputFromWindow(testQueries.windowToken, 0)
        showSession(true)
        sample.start(config, object : AiliaVoiceAgentSample.Listener {
            override fun onState(state: AiliaVoiceAgentSample.State) {
                if (disposed) return
                currentState = state
                if (state == AiliaVoiceAgentSample.State.CANCELLING) cancelPhoto()
                status.text = strings.getString(when (state) {
                    AiliaVoiceAgentSample.State.PREPARING -> R.string.voice_agent_status_preparing
                    AiliaVoiceAgentSample.State.LISTENING,
                    AiliaVoiceAgentSample.State.WAITING_QUERY -> R.string.voice_agent_status_listening
                    AiliaVoiceAgentSample.State.SUBMITTING,
                    AiliaVoiceAgentSample.State.RECOGNIZING -> R.string.voice_agent_status_recognizing
                    AiliaVoiceAgentSample.State.THINKING -> R.string.voice_agent_status_thinking
                    AiliaVoiceAgentSample.State.SYNTHESIZING_QUERY,
                    AiliaVoiceAgentSample.State.SYNTHESIZING -> R.string.voice_agent_status_synthesizing
                    AiliaVoiceAgentSample.State.PLAYING_QUERY,
                    AiliaVoiceAgentSample.State.SPEAKING -> R.string.voice_agent_status_speaking
                    AiliaVoiceAgentSample.State.CANCELLING -> R.string.voice_agent_status_cancelling
                    AiliaVoiceAgentSample.State.TEST_COMPLETE -> R.string.voice_agent_status_complete
                    AiliaVoiceAgentSample.State.STOPPING -> R.string.voice_agent_status_stopping
                })
                send.isEnabled = false
                send.alpha = .35f
                when {
                    state == AiliaVoiceAgentSample.State.LISTENING -> {
                        send.visibility = View.VISIBLE
                        send.setIconResource(R.drawable.ic_send)
                        send.contentDescription = strings.getString(R.string.voice_agent_send)
                    }
                    state in AiliaVoiceAgentSample.INTERRUPTIBLE_STATES -> {
                        send.visibility = View.VISIBLE
                        send.setIconResource(R.drawable.ic_stop)
                        send.contentDescription = strings.getString(R.string.voice_agent_interrupt)
                        send.isEnabled = true
                        send.alpha = 1f
                    }
                    state == AiliaVoiceAgentSample.State.TEST_COMPLETE -> send.visibility = View.GONE
                }
                orb.setState(state, strings)
                if (state == AiliaVoiceAgentSample.State.TEST_COMPLETE) {
                    end.contentDescription = strings.getString(R.string.voice_agent_test_complete_end)
                }
                progress.visibility = if (state == AiliaVoiceAgentSample.State.PREPARING) View.VISIBLE else View.GONE
            }
            override fun onInput(text: String) {
                if (!disposed) {
                    input.text = text
                    input.contentDescription = strings.getString(R.string.voice_agent_input_description, text)
                }
            }
            override fun onOutput(text: String) {
                if (!disposed) {
                    output.text = text
                    output.contentDescription = strings.getString(R.string.voice_agent_output_description, text)
                    scrollTranscriptToBottom()
                }
            }
            override fun onIntermediateInput(text: String) = onInput(text)
            override fun onOutputPreview(text: String) = onOutput(text)
            override fun onWaveform(samples: FloatArray) {
                if (!disposed) {
                    orb.setAudio(samples)
                    if (currentState == AiliaVoiceAgentSample.State.LISTENING) {
                        send.isEnabled = true
                        send.alpha = 1f
                    }
                }
            }
            override fun onDownload(fileName: String, downloaded: Long, total: Long) {
                if (!disposed) progress.text = formatDownloadProgress(fileName, downloaded, total,
                    strings.getString(R.string.voice_agent_downloading))
            }
            override fun onAirConditionerTemperature(temperature: Double) {
                if (!disposed) {
                    val value = String.format(Locale.ROOT, "%.1f", temperature).removeSuffix(".0")
                    this@VoiceAgentController.temperature.text = strings.getString(R.string.voice_agent_temperature, value)
                    this@VoiceAgentController.temperature.visibility = View.VISIBLE
                }
            }
            override fun onTakePhoto(onComplete: (Result<File>) -> Unit) {
                pendingPhoto = onComplete
                if (ContextCompat.checkSelfPermission(activity, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    capturePhoto()
                } else requestCamera()
            }
            override fun onPhoto(file: File) {
                if (disposed || !sessionShown) { file.delete(); return }
                try {
                    val options = BitmapFactory.Options().apply { inJustDecodeBounds = true; inSampleSize = 1 }
                    BitmapFactory.decodeFile(file.absolutePath, options)
                    while (maxOf(options.outWidth, options.outHeight) / options.inSampleSize > 512) options.inSampleSize *= 2
                    options.inJustDecodeBounds = false
                    val image = checkNotNull(BitmapFactory.decodeFile(file.absolutePath, options)) { "Could not decode photo" }
                    val exif = ExifInterface(file.absolutePath)
                    val matrix = Matrix().apply {
                        postRotate(exif.rotationDegrees.toFloat())
                        if (exif.isFlipped) postScale(-1f, 1f)
                    }
                    val upright = Bitmap.createBitmap(image, 0, 0, image.width, image.height, matrix, true)
                    if (upright !== image) image.recycle()
                    photo.setImageBitmap(upright)
                    photo.visibility = View.VISIBLE
                    photoFile?.delete()
                    photoFile = file
                } catch (error: Exception) {
                    file.delete()
                    Log.e("VoiceAgent", "Cannot display photo", error)
                    Toast.makeText(activity, strings.getString(R.string.voice_agent_photo_error), Toast.LENGTH_SHORT).show()
                }
            }
            override fun onStopped(error: String?) {
                cancelPhoto()
                restoreSetup()
                if (disposed) return
                start.isEnabled = true
                finishing = false
                start.text = strings.getString(R.string.voice_agent_start)
                if (error != null) showError(R.string.voice_agent_session_error, error)
            }
        })
    }

    fun onCameraPermission(granted: Boolean) {
        if (pendingPhoto == null) return
        if (granted) capturePhoto()
        else completePhoto(Result.failure(IllegalStateException(strings.getString(R.string.voice_agent_camera_permission))))
    }

    private fun capturePhoto() {
        try { camera.takePhoto(sessionCameraFacing) { result -> completePhoto(result) } }
        catch (error: Exception) { completePhoto(Result.failure(error)) }
    }

    private fun completePhoto(result: Result<File>) {
        val callback = pendingPhoto
        pendingPhoto = null
        if (callback != null) callback(result) else result.getOrNull()?.delete()
    }

    private fun cancelPhoto() {
        camera.cancel()
        completePhoto(Result.failure(CancellationException(strings.getString(R.string.voice_agent_photo_cancelled))))
    }

    private fun clearToolViews() {
        temperature.visibility = View.GONE
        temperature.text = ""
        photo.visibility = View.GONE
        photo.setImageDrawable(null)
        photoFile?.delete()
        photoFile = null
    }

    fun onMicrophonePermission(granted: Boolean) {
        val action = permissionAction ?: return
        permissionAction = null
        if (granted) {
            when (action) {
                PermissionAction.START -> start()
                PermissionAction.RESUME -> sample.resumeMicrophoneInput()
            }
        } else if (action == PermissionAction.RESUME) {
            stop()
            showError(R.string.voice_agent_mic_resume)
        } else showError(R.string.voice_agent_mic_start)
    }

    fun stop() {
        permissionAction = null
        cancelPhoto()
        if (!sample.isActive) return
        sample.stop()
        restoreSetup()
        finishing = true
        if (!disposed) start.text = strings.getString(R.string.voice_agent_finishing)
    }

    @Suppress("DEPRECATION")
    private fun restoreSetup() {
        clearToolViews()
        audioManager.abandonAudioFocus(focusListener)
        activity.window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        back.isEnabled = false
        if (!disposed) {
            if (sessionShown) {
                root.background = originalBackground
                val bars = WindowCompat.getInsetsController(activity.window, root)
                bars.isAppearanceLightStatusBars = lightStatusBars
                bars.isAppearanceLightNavigationBars = lightNavigationBars
                sessionShown = false
            }
            if (actionBarWasVisible) activity.supportActionBar?.show()
            showSession(false)
        }
    }

    fun close() { stop(); camera.close(); disposed = true }
    private fun scrollTranscriptToBottom() {
        transcriptScroll.post {
            if (!disposed && sessionShown) {
                val bottom = transcriptScroll.getChildAt(0)?.bottom ?: 0
                transcriptScroll.scrollTo(0, (bottom - transcriptScroll.height + transcriptScroll.paddingBottom).coerceAtLeast(0))
            }
        }
    }

    private fun showError(@StringRes messageId: Int, detail: String? = null) {
        errorMessageId = messageId
        errorDetail = detail
        error.text = listOfNotNull(strings.getString(messageId), detail).joinToString("\n")
        error.visibility = View.VISIBLE
    }
}
