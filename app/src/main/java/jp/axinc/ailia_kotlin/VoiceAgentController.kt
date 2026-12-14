package jp.axinc.ailia_kotlin

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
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
import androidx.appcompat.widget.SwitchCompat
import androidx.activity.OnBackPressedCallback
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.WindowCompat
import androidx.exifinterface.media.ExifInterface
import com.google.android.material.button.MaterialButton
import axip.ailia.Ailia
import axip.ailia.AiliaModel
import java.util.concurrent.ExecutorService
import java.io.File
import java.util.Locale
import java.util.concurrent.CancellationException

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
    private val sample = AiliaVoiceAgentSample(activity, executor)
    private val speechModels = listOf(
        SpeechModelType.WHISPER_MEDIUM, SpeechModelType.WHISPER_LARGE_V3, SpeechModelType.WHISPER_LARGE_V3_TURBO)
    private val llmModels = LLMModelType.GEMMA_4_MODELS
    private val speechModel: Spinner = activity.findViewById(R.id.voiceAgentSpeechModel)
    private val llmModel: Spinner = activity.findViewById(R.id.voiceAgentLlmModel)
    private val speechBackend: Spinner = activity.findViewById(R.id.voiceAgentSpeechBackend)
    private val speechLanguage: Spinner = activity.findViewById(R.id.voiceAgentSpeechLanguage)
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
    private val voiceBackend: Spinner = activity.findViewById(R.id.voiceAgentVoiceBackend)
    private val cameraFacing: Spinner = activity.findViewById(R.id.voiceAgentCameraFacing)
    private val cameraFacings = listOf(VoiceAgentCamera.Facing.BACK, VoiceAgentCamera.Facing.FRONT)
    private var sessionCameraFacing = VoiceAgentCamera.Facing.BACK
    private val speechOutput: SwitchCompat = activity.findViewById(R.id.voiceAgentSpeechOutput)
    private val speechOutputNote: TextView = activity.findViewById(R.id.voiceAgentSpeechOutputNote)
    /** User's choice, restored when switching back from a model that cannot use speech output. */
    private var speechOutputSelection = false
    private var updatingSpeechOutput = false
    private val voiceModelLabel: TextView = activity.findViewById(R.id.voiceAgentVoiceModelLabel)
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
        configure(cameraFacing, listOf(activity.getString(R.string.voice_agent_camera_back),
            activity.getString(R.string.voice_agent_camera_front)), 0)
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
        inputMode.setOnCheckedChangeListener { _, checkedId ->
            queryPanel.visibility = if (checkedId == R.id.voiceAgentTestInput) View.VISIBLE else View.GONE
            updateVoiceControls()
        }
        // GPT-SoVITSをNPUで実行できる端末(sm7635のQNN、mt6991のNeuron)では、全モデルを常駐させても
        // 応答の音声合成まで収まるため、既定でオンにする
        speechOutput.isChecked = runCatching { VoiceNpuModel.of(VoiceModelType.GPT_SOVITS_V2_PRO) != null }.getOrDefault(false)
        speechOutputSelection = speechOutput.isChecked
        speechOutput.setOnCheckedChangeListener { _, checked ->
            if (!updatingSpeechOutput) speechOutputSelection = checked
            updateVoiceControls()
        }
        try {
            Ailia.SetTemporaryCachePath(activity.cacheDir.absolutePath)
            val environments = AiliaModel.getEnvironments().filter { isSelectableAiliaEnvironment(it.name) }
            val cpu = environments.filter { !QnnSupport.isQnnEnvironmentName(it.name) }
            check(cpu.isNotEmpty()) { "音声認識に使用できるバックエンドがありません" }
            val cpuIndex = preferredBlasThenCpuEnvironmentIndex(cpu.map { it.type })
            cpuSpeechEnvironments = cpu.map { Environment(it.name, it.id) }
            defaultSpeechEnvironment = cpuSpeechEnvironments[cpuIndex]
            // GPT-SoVITS V2-Proの変換済みNPUモデルがあれば、decoderとVITSをNPUで実行する選択肢を加える。
            // 残りのグラフは音声認識と同じBLAS(なければCPU)で実行する
            val voiceNpu = VoiceNpuModel.of(VoiceModelType.GPT_SOVITS_V2_PRO)?.let {
                Environment("${it.backend} (NPU) ${it.socName}", cpu[cpuIndex].id, npu = true, qnn = it.isQnn)
            }
            voiceEnvironments = environments.filter {
                !QnnSupport.isQnnEnvironmentName(it.name) || QnnSupport.isFp16Supported()
            }.map { Environment(it.name, it.id) } + listOfNotNull(voiceNpu)
            configure(speechModel, speechModels.map { it.displayName }, 0)
            // 既定は日本語。言語を自動判定するautoも選べる(順序はAiliaVoiceAgentSample.SPEECH_LANGUAGESに合わせる)
            configure(speechLanguage, activity.resources.getStringArray(R.array.voice_agent_speech_languages).toList(), 0)
            configure(llmModel, llmModels.map { it.displayName }, 0)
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
            // 変換済みのNPUモデル(QNN / Neuron)がある端末ではNPUを既定にする
            val voiceDefault = voiceEnvironments.indexOfFirst { it.npu }.takeIf { it >= 0 }
                ?: voiceEnvironments.indexOfFirst { it.id == cpu[cpuIndex].id }.coerceAtLeast(0)
            configure(voiceBackend, voiceEnvironments.map { it.name }, voiceDefault)
            voiceBackend.onItemSelectedListener = selectionListener {
                updateVoiceModelLabel()
                updateGraphSwitchingControls()
            }
            updateVoiceModelLabel()
            updateSpeechOutputControls()
        } catch (e: Exception) {
            showError(e.message ?: "バックエンドの取得に失敗しました")
            start.isEnabled = false
        }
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

    private fun updateSpeechBackends() {
        val previous = speechEnvironments.getOrNull(speechBackend.selectedItemPosition)
        val npu = SpeechNpuModel.of(speechModels[speechModel.selectedItemPosition])?.let {
            Environment("${it.backend} (NPU) ${it.socName}", defaultSpeechEnvironment.id,
                npu = true, qnn = it.isQnn)
        }
        speechEnvironments = cpuSpeechEnvironments + listOfNotNull(npu)
        val preferred = previous ?: npu ?: defaultSpeechEnvironment
        val selection = speechEnvironments.indexOf(preferred).takeIf { it >= 0 }
            ?: speechEnvironments.indexOf(defaultSpeechEnvironment)
        configure(speechBackend, speechEnvironments.map { it.name }, selection)
        speechBackend.onItemSelectedListener = selectionListener { updateGraphSwitchingControls() }
        updateGraphSwitchingControls()
    }

    private fun updateLlmBackends() {
        llmBackend.onItemSelectedListener = null
        llmBackends = LLMBackend.values().filter {
            it != LLMBackend.NPU || LlmNpu.isAvailable(llmModels[llmModel.selectedItemPosition])
        }
        // Preserve the preferred backend when a model temporarily requires CPU.
        selectedLlmBackend = preferredLlmBackend.takeIf { it in llmBackends } ?: LLMBackend.CPU
        configure(llmBackend, llmBackends.map { it.displayName }, llmBackends.indexOf(selectedLlmBackend))
        llmBackend.onItemSelectedListener = selectionListener {
            val backend = llmBackends[llmBackend.selectedItemPosition]
            if (backend != selectedLlmBackend) {
                selectedLlmBackend = backend
                preferredLlmBackend = backend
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

    /** NPUではGPT-SoVITS V2-Pro、それ以外ではV2-Pro Distill Tinyで合成するため、見出しのモデル名を合わせる。 */
    private fun updateVoiceModelLabel() {
        voiceModelLabel.setText(if (selectedVoiceEnvironment?.npu == true) R.string.voice_agent_voice_model_npu
            else R.string.voice_agent_voice_model)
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
        graphSwitchingNote.setText(if (supported) R.string.voice_agent_graph_switching_note
            else R.string.voice_agent_graph_switching_unavailable)
        updatingGraphSwitching = false
    }

    private fun updateMtpControls() {
        val model = llmModels[llmModel.selectedItemPosition]
        val supported = LLMMtp.assistantFileName(model, selectedLlmBackend) != null
        updatingMtp = true
        mtp.isEnabled = supported
        mtp.isChecked = supported && mtpSelections.getValue(model)
        mtp.alpha = if (supported) 1f else .4f
        mtpNote.setText(if (supported) R.string.voice_agent_mtp_note else R.string.voice_agent_mtp_unavailable)
        updatingMtp = false
    }

    private fun updateSpeechOutputControls() {
        val supported = AiliaVoiceAgentSample.isSpeechOutputSupported(llmModels[llmModel.selectedItemPosition])
        updatingSpeechOutput = true
        speechOutput.isEnabled = supported
        speechOutput.isChecked = supported && speechOutputSelection
        speechOutput.alpha = if (supported) 1f else .4f
        speechOutputNote.setText(if (supported) R.string.voice_agent_speech_output_note
            else R.string.voice_agent_speech_output_unavailable)
        updatingSpeechOutput = false
        updateVoiceControls()
    }

    private fun updateVoiceControls() {
        val needed = speechOutput.isChecked || inputMode.checkedRadioButtonId == R.id.voiceAgentTestInput
        voiceBackend.isEnabled = needed
        voiceBackend.alpha = if (needed) 1f else .4f
        voiceModelLabel.alpha = voiceBackend.alpha
    }

    @Suppress("DEPRECATION")
    fun start() {
        if (disposed || !start.isEnabled || sample.isActive) return
        val mode = if (inputMode.checkedRadioButtonId == R.id.voiceAgentTestInput)
            AiliaVoiceAgentSample.InputMode.SYNTHESIZED_QUERIES else AiliaVoiceAgentSample.InputMode.MICROPHONE
        val queries = testQueries.text.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
        if (mode == AiliaVoiceAgentSample.InputMode.SYNTHESIZED_QUERIES && queries.isEmpty()) {
            showError(activity.getString(R.string.voice_agent_query_required))
            return
        }
        if (mode == AiliaVoiceAgentSample.InputMode.MICROPHONE &&
            ContextCompat.checkSelfPermission(activity, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            permissionAction = PermissionAction.START
            requestMicrophone()
            return
        }
        if (audioManager.requestAudioFocus(focusListener, AudioManager.STREAM_MUSIC, AudioManager.AUDIOFOCUS_GAIN_TRANSIENT) != AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
            showError("音声入出力を開始できません。他の音声アプリの終了後にお試しください")
            return
        }
        val speech = speechEnvironments[speechBackend.selectedItemPosition]
        sessionCameraFacing = cameraFacings[cameraFacing.selectedItemPosition]
        val voice = voiceEnvironments[voiceBackend.selectedItemPosition]
        val config = AiliaVoiceAgentSample.Config(speech.id, speech.npu,
            llmBackends[llmBackend.selectedItemPosition], voice.id, voiceNpu = voice.npu,
            inputMode = mode, testQueries = queries, speechOutputEnabled = speechOutput.isChecked,
            speechModelType = speechModels[speechModel.selectedItemPosition],
            llmModelType = llmModels[llmModel.selectedItemPosition], mtpEnabled = mtp.isChecked,
            qnnGraphSwitching = graphSwitching.isChecked,
            speechLanguage = AiliaVoiceAgentSample.SPEECH_LANGUAGES[speechLanguage.selectedItemPosition])
        error.visibility = View.GONE
        clearToolViews()
        input.text = ""
        output.text = ""
        end.contentDescription = activity.getString(R.string.voice_agent_end)
        send.visibility = if (mode == AiliaVoiceAgentSample.InputMode.MICROPHONE) View.VISIBLE else View.GONE
        send.isEnabled = false
        send.setIconResource(R.drawable.ic_send)
        send.contentDescription = activity.getString(R.string.voice_agent_send)
        progress.text = "モデルを準備しています…"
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
                status.setText(when (state) {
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
                        send.contentDescription = activity.getString(R.string.voice_agent_send)
                    }
                    state in AiliaVoiceAgentSample.INTERRUPTIBLE_STATES -> {
                        send.visibility = View.VISIBLE
                        send.setIconResource(R.drawable.ic_stop)
                        send.contentDescription = activity.getString(R.string.voice_agent_interrupt)
                        send.isEnabled = true
                        send.alpha = 1f
                    }
                    state == AiliaVoiceAgentSample.State.TEST_COMPLETE -> send.visibility = View.GONE
                }
                orb.setState(state)
                if (state == AiliaVoiceAgentSample.State.TEST_COMPLETE) {
                    end.contentDescription = activity.getString(R.string.voice_agent_test_complete_end)
                }
                progress.visibility = if (state == AiliaVoiceAgentSample.State.PREPARING) View.VISIBLE else View.GONE
            }
            override fun onInput(text: String) {
                if (!disposed) { input.text = text; input.contentDescription = "音声入力: $text" }
            }
            override fun onOutput(text: String) {
                if (!disposed) {
                    output.text = text
                    output.contentDescription = "音声出力: $text"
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
                if (!disposed) progress.text = formatDownloadProgress(fileName, downloaded, total)
            }
            override fun onAirConditionerTemperature(temperature: Double) {
                if (!disposed) {
                    val value = String.format(Locale.ROOT, "%.1f", temperature).removeSuffix(".0")
                    this@VoiceAgentController.temperature.text = activity.getString(R.string.voice_agent_temperature, value)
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
                    val image = checkNotNull(BitmapFactory.decodeFile(file.absolutePath, options)) { "写真を読み込めませんでした" }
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
                    Toast.makeText(activity, "撮影した写真を表示できませんでした", Toast.LENGTH_SHORT).show()
                }
            }
            override fun onStopped(error: String?) {
                cancelPhoto()
                restoreSetup()
                if (disposed) return
                start.isEnabled = true
                start.text = "開始"
                if (error != null) showError(error)
            }
        })
    }

    fun onCameraPermission(granted: Boolean) {
        if (pendingPhoto == null) return
        if (granted) capturePhoto()
        else completePhoto(Result.failure(IllegalStateException("カメラの許可がないため撮影できませんでした")))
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
        completePhoto(Result.failure(CancellationException("撮影を中止しました")))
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
            showError("マイクを許可すると音声入力を再開できます")
        } else showError("マイクを許可すると音声対話を開始できます")
    }

    fun stop() {
        permissionAction = null
        cancelPhoto()
        if (!sample.isActive) return
        sample.stop()
        restoreSetup()
        if (!disposed) start.text = "終了処理中…"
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
    private fun showError(text: String) { error.text = text; error.visibility = View.VISIBLE }
}
