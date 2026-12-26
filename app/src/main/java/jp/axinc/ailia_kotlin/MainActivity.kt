package jp.axinc.ailia_kotlin

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapFactory.Options
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.Bundle
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.widget.*
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import androidx.camera.core.*
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import com.google.android.material.button.MaterialButton
import axip.ailia.*
import axip.ailia_tflite.*
import axip.ailia_llm.AiliaLLM
import java.io.*
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class MainActivity : AppCompatActivity() {
    private lateinit var cameraExecutor: ExecutorService
    private lateinit var imageView: ImageView
    private lateinit var cameraPreviewView: PreviewView
    private lateinit var modeRadioGroup: RadioGroup
    private lateinit var algorithmSpinner: Spinner
    private lateinit var envSpinner: Spinner
    private lateinit var processingTimeTextView: TextView
    private lateinit var modelDownloadProgressTextView: TextView
    private lateinit var modelDownloadProgressBar: ProgressBar
    private lateinit var resultScrollView: FrameLayout
    private lateinit var classificationResultTextView: TextView
    private lateinit var tokenizerInputLabel: TextView
    private lateinit var tokenizerInputEditText: EditText
    private lateinit var tokenizerOutputLabel: TextView
    private lateinit var tokenizerOutputTextView: TextView
    private lateinit var trackingResultTextView: TextView
    private lateinit var voiceInputEditText: EditText
    private lateinit var voiceEnvSpinner: Spinner
    private lateinit var speechEnvSpinner: Spinner
    private lateinit var speechQuantizationRow: View
    private lateinit var voiceQuantizationRow: View
    private lateinit var speechQuantizationSpinner: Spinner
    private lateinit var voiceQuantizationSpinner: Spinner
    private lateinit var voiceReplayButton: Button
    private lateinit var voiceStatusTextView: TextView
    private lateinit var voiceGenerateButton: Button
    private lateinit var voiceResultTextView: TextView
    private lateinit var llmInputEditText: EditText
    private lateinit var llmSendButton: MaterialButton
    private lateinit var llmOutputLabel: TextView
    private lateinit var llmChatContainer: LinearLayout
    private lateinit var llmStatusTextView: TextView
    private lateinit var llmEnvSpinner: Spinner
    private lateinit var llmBenchmarkButton: Button
    private lateinit var llmInputBar: LinearLayout
    private lateinit var toolUseThinkingSwitch: SwitchCompat
    private lateinit var llmMtpSwitch: SwitchCompat
    private lateinit var llmGraphSwitchingSwitch: SwitchCompat
    private lateinit var llmGraphSwitchingNoteTextView: TextView
    /** LLM系の画面ごとのGraph Switchingの選択。未操作の画面は端末と画面の種類ごとの既定値。 */
    private val llmGraphSwitchingSelections = mutableMapOf<AlgorithmType, Boolean>()
    private lateinit var speechGraphSwitchingSwitch: SwitchCompat
    private lateinit var settingsDebugLabel: TextView
    private lateinit var settingsQnnFormatLabel: TextView
    private lateinit var settingsQnnFormatRadioGroup: RadioGroup
    private lateinit var settingsQnnFormatNoteTextView: TextView
    private lateinit var settingsDeleteQnnLabel: TextView
    private lateinit var settingsSpeechQnnLabel: TextView
    private lateinit var settingsSpeechQnnFilesTextView: TextView
    private lateinit var settingsSpeechQnnDeleteButton: Button
    private lateinit var settingsLlmQnnLabel: TextView
    private lateinit var settingsLlmQnnFilesTextView: TextView
    private lateinit var settingsLlmQnnDeleteButton: Button
    private lateinit var almInputModeRadioGroup: RadioGroup
    private lateinit var almWavRadioButton: RadioButton
    private lateinit var almMicRadioButton: RadioButton
    private lateinit var almRecordButton: Button
    private lateinit var almInputNameTextView: TextView
    private lateinit var almWaveformView: WaveformView
    private lateinit var multimodalImageView: ImageView
    private lateinit var speechLanguageLabel: TextView
    private lateinit var speechLanguageSpinner: Spinner
    private lateinit var speechModeRadioGroup: RadioGroup
    private lateinit var diarizationCheckBox: CheckBox
    private lateinit var liveModeCheckBox: CheckBox
    private lateinit var cameraSpinner: Spinner
    private lateinit var speechRunButton: Button
    private lateinit var micRecordButton: Button
    private lateinit var waveformView: WaveformView
    private lateinit var waveformInfoTextView: TextView
    private lateinit var voiceWaveformView: WaveformView
    private lateinit var modelSpinner: Spinner
    private lateinit var transcriptTextView: TextView
    private lateinit var rootScrollView: ScrollView
    private lateinit var visionRunButton: Button
    private lateinit var speakerProfileLabel: TextView
    private lateinit var speakerProfileSpinner: Spinner
    private lateinit var speakerInputModeRadioGroup: RadioGroup
    private lateinit var speakerVerifyButton: Button
    private lateinit var speakerInputWavNameTextView: TextView
    private lateinit var speakerRecordedActionButton: Button
    private lateinit var speakerRegisterButton: Button
    private lateinit var speakerReferencePlayButton: Button
    private lateinit var speakerWaveformView: WaveformView
    private lateinit var speakerInputPlayButton: Button
    private lateinit var speakerStatusTextView: TextView
    private lateinit var speakerResultTextView: TextView
    private lateinit var voiceFilterInputWaveformLabel: TextView
    private lateinit var voiceFilterPlayInputButton: Button
    private lateinit var voiceFilterOutputWaveformLabel: TextView
    private lateinit var voiceFilterOutputWaveformView: WaveformView
    private lateinit var voiceFilterPlayOutputButton: Button

    // 画像系/Tokenizeアルゴリズムは、Runボタンが押されるまで
    // モデルのダウンロードと実行を行わない
    private var runRequested = false

    // 議事録風トランスクリプト([mm:ss - mm:ss] text の蓄積)
    private val speechTranscript = mutableListOf<String>()
    private var speechIntermediateText: String? = null
    private var speechMicGeneration = 0L

    private val modelDirectory by lazy { ModelDownloader.modelDirectory(this) }
    private val poseEstimatorSample by lazy { AiliaPoseEstimatorSample(modelDirectory) }
    private val objectDetectionSample by lazy {
        AiliaTFLiteObjectDetectionSample(modelDirectory)
    }
    private val classificationSample by lazy { AiliaTFLiteClassificationSample(modelDirectory) }
    private val miniLMv2Sample by lazy { AiliaMiniLMv2Sample(modelDirectory) }
    private val trackerSample = AiliaTrackerSample()
    private val speechSample by lazy { AiliaSpeechSample(modelDirectory) }
    private val voiceSample by lazy { AiliaVoiceSample(modelDirectory) }
    private val llmSample = AiliaLLMSample()
    private val multimodalLLMSample = AiliaMultimodalLLMSample(MultimodalMediaType.IMAGE)
    private val almSample = AiliaMultimodalLLMSample(MultimodalMediaType.AUDIO)
    private val toolUseSample = AiliaToolUseSample()
    private var voiceAgentController: VoiceAgentController? = null
    private lateinit var voiceAgentSetup: View
    private val almRecorder = WavRecorder()
    private val onnxObjectDetectionSample by lazy { AiliaOnnxObjectDetectionSample(modelDirectory) }
    private val onnxClassificationSample by lazy { AiliaOnnxClassificationSample(modelDirectory) }
    private val u2netSample by lazy { AiliaU2NetSample(modelDirectory) }
    private val detrSample by lazy { AiliaDetrSample(modelDirectory) }
    private val deticSample by lazy { AiliaDeticSample(modelDirectory) }
    private val weSpeakerSample by lazy { AiliaWeSpeakerSample(modelDirectory) }
    private val speakerProfileStore by lazy { SpeakerProfileStore(this) }
    private val voiceFilterSample by lazy { AiliaVoiceFilterSample(modelDirectory) }
    private val voiceFilterProfileStore by lazy {
        SpeakerProfileStore(this, "voice_filter_profiles")
    }

    // ObjectDetectionのONNXモデルとしてDETRを使うかどうか(falseならYOLOX)
    private var useDetr = false
    // ObjectDetectionのONNXモデルとしてDetic(LVISの1203カテゴリ、マスク付き)を使うかどうか
    private var useDetic = false

    private var selectedEnvId: Int = 0
    private var selectedRuntime: String = "TFLite"
    private var ailiaEnvironments: List<AiliaEnvironment>? = null
    private var isInitialized = false
    private var currentAlgorithm = AlgorithmType.POSE_ESTIMATION
    private var pendingAlgorithmSwitch: AlgorithmType? = null
    private var pendingModeSwitch: Int? = null
    private var isProcessing = AtomicBoolean(false)
    private var isWaitAlgorithmSwitch = AtomicBoolean(false)
    private var isWaitModeSwitch = AtomicBoolean(false)
    private var isStopCamera = AtomicBoolean(false)
    private var isDownloadingModel = AtomicBoolean(false)
    private val operationGeneration = AtomicLong(0)
    private val visionDisplayGeneration = AtomicLong(0)
    private val activityDestroyed = AtomicBoolean(false)

    private var imageAnalyzer: ImageAnalysis? = null
    private var cameraPreview: Preview? = null
    private var camera: Camera? = null
    private var latestCameraBitmap: Bitmap? = null

    /**
     * VLMのカメラ入力で、チャット開始時のフレームに固定しているか。
     * 固定中はカメラ映像を更新せず、ImageとCameraを切り替えると解除して更新を再開する。
     */
    private var vlmCameraFrameFrozen = false

    // カメラ選択(リストボックスで切り替え)
    private data class CameraChoice(val name: String, val selector: CameraSelector)
    private val cameraChoices = listOf(
        CameraChoice("Back Camera", CameraSelector.DEFAULT_BACK_CAMERA),
        CameraChoice("Front Camera", CameraSelector.DEFAULT_FRONT_CAMERA),
    )
    private var selectedCameraIndex = 0

    // 音声認識処理用の低優先度Executor。カメラ/マイク読み出しと分離して
    // transcribe中もUI(波形表示等)がカクつかないようにする。
    private lateinit var speechExecutor: ExecutorService
    /** cameraExecutor / speechExecutor のスレッド。モデルを初期化したスレッドで解放するために使う。 */
    @Volatile
    private var cameraThread: Thread? = null
    @Volatile
    private var speechThread: Thread? = null

    private var selectedVoiceModelType: VoiceModelType = VoiceModelType.GPT_SOVITS_V1
    private var selectedSpeechModelType: SpeechModelType = SpeechModelType.SENSEVOICE_SMALL
    private var selectedSpeechLanguage: String = "ja"
    private var selectedLLMModelType: LLMModelType = LLMModelType.GEMMA_4_E2B
    /** VLM / ALM / ToolUseで使うモデル。Gemma 4のみ選べる。 */
    private var selectedGemma4ModelType: LLMModelType = LLMModelType.GEMMA_4_E2B
    // 既定はQNN(NPU)。QNNモデルがない端末/モデルではsetupLLMBackendSpinnerでCPUに落ちる
    private var selectedLLMBackend: LLMBackend = LLMBackend.NPU
    /**
     * ユーザーが選んだバックエンド。モデルにQNN版がない場合は一時的にCPUで実行し、
     * QNN版のあるモデルに戻したときはこの選択に戻す。
     */
    private var preferredLLMBackend: LLMBackend = LLMBackend.NPU
    /**
     * Speech2Textで変換済みNPUモデル(QNNの.qnnまたはNeuronの.neuron)をNPUで実行するか。
     * setupSpeechEnvSpinnerで決まる。
     */
    private var selectedSpeechUseNpu = false
    /**
     * ユーザーがSpeech2TextでNPU(QNN/Neuron)を選んでいるか。既定はNPU。
     * NPU版のないモデルでは一時的にCPUで実行し、NPU版のあるモデルに戻したときはこの選択に戻す。
     */
    private var preferredSpeechUseNpu = true
    /**
     * Text2SpeechでGPT-SoVITS V2-Proのdecoder(fsdec / sdec)とVITSを変換済みNPUモデル(QNNの.qnnまたはNeuronの.neuron)で実行するか。
     * setupVoiceEnvSpinnerで決まる。
     */
    private var selectedVoiceUseNpu = false
    /**
     * ユーザーがText2SpeechでNPU(QNN/Neuron)を選んでいるか。既定はNPU。
     * NPU版のないモデルでは一時的にCPUで実行し、NPU版のあるモデルに戻したときはこの選択に戻す。
     */
    private var preferredVoiceUseNpu = true
    /** 生成中かどうか。生成中はSendボタンをStopボタンとして使う。 */
    private var llmGenerating = false

    /** Stopボタンで生成を止めたかどうか。エラー表示と区別するために使う。 */
    private var llmStopRequested = false

    /** ALMで推論に使う音声ファイル。Wav選択時はサンプル、Mic選択時は録音結果。 */
    private var almAudioPath: String? = null

    private data class SpeakerReference(
        val name: String,
        val embedding: FloatArray? = null,
        val presetRawResource: Int? = null,
        val profileId: String? = null,
    )

    private enum class SpeakerRecordingPurpose { VERIFY, ENROLL }
    private enum class SpeakerPlayback { REFERENCE, INPUT }
    private enum class VoiceFilterRecordingPurpose { FILTER, ENROLL }
    private enum class VoiceFilterPlayback { REFERENCE, BEFORE, AFTER }
    private enum class PendingAudioAction {
        SPEECH,
        SPEAKER_VERIFY,
        SPEAKER_ENROLL,
        VOICE_FILTER,
        VOICE_FILTER_ENROLL,
        ALM,
    }

    private var speakerReferences = emptyList<SpeakerReference>()
    private val presetSpeakerEmbeddings = mutableMapOf<Int, FloatArray>()
    private var speakerRecordingPurpose: SpeakerRecordingPurpose? = null
    private var lastSpeakerMicAudio: FloatArray? = null
    private var lastSpeakerMicSampleRate = SpeakerVerificationAudio.SAMPLE_RATE
    private var speakerPlayback: SpeakerPlayback? = null
    private var voiceFilterReferences = emptyList<SpeakerReference>()
    private val presetVoiceFilterEmbeddings = mutableMapOf<Int, FloatArray>()
    private var voiceFilterRecordingPurpose: VoiceFilterRecordingPurpose? = null
    private var lastVoiceFilterMicAudio: FloatArray? = null
    private var lastVoiceFilterMicSampleRate = VoiceFilterAudio.SAMPLE_RATE
    private var latestVoiceFilterResult: VoiceFilterResult? = null
    private var voiceFilterPlayback: VoiceFilterPlayback? = null
    private var pendingAudioAction: PendingAudioAction? = null

    // マイク録音のREC経過時間表示用
    private val recTimerHandler = android.os.Handler(android.os.Looper.getMainLooper())
    private var recStartMs: Long = 0
    private val recTimerRunnable = object : Runnable {
        override fun run() {
            if (speechSample.isMicRecording) {
                val elapsedSec = (android.os.SystemClock.elapsedRealtime() - recStartMs) / 1000
                waveformInfoTextView.text = String.format(Locale.ROOT, "● REC %02d:%02d", elapsedSec / 60, elapsedSec % 60)
                recTimerHandler.postDelayed(this, 500)
            }
        }
    }

    enum class AlgorithmType {
        POSE_ESTIMATION,
        OBJECT_DETECTION,
        TRACKING,
        TOKENIZE,
        CLASSIFICATION,
        BACKGROUND_REMOVAL,
        SPEECH_TO_TEXT,
        TEXT_TO_SPEECH,
        LLM,
        MULTIMODAL_LLM,
        ALM,
        TOOL_USE,
        VOICE_AGENT,
        SPEAKER_VERIFICATION,
        VOICE_FILTER,
        SETTINGS,
    }

    companion object {
        init {
            System.loadLibrary("ailia")
        }

        private const val REQUEST_CODE_CAMERA_PERMISSION = 10
        private const val REQUEST_CODE_AUDIO_PERMISSION = 11
        private const val REQUEST_CODE_VOICE_AGENT_PERMISSION = 12
        private const val REQUEST_CODE_VOICE_AGENT_CAMERA_PERMISSION = 13

        /** ALMの既定プロンプト。入力音声の内容を説明させる。 */
        private const val ALM_DEFAULT_PROMPT = "入力された音声の内容を説明してください"

        /** ALMのWav入力で使用するサンプル音声のファイル名。 */
        private const val ALM_SAMPLE_AUDIO_FILE = "alm_sample.wav"

        /** ALMのMic入力で録音した音声の保存先ファイル名。 */
        private const val ALM_RECORDED_AUDIO_FILE = "alm_recorded.wav"
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        // Android 15 (targetSdk 35) 以降はエッジツーエッジが強制されるため、
        // システムバー/ディスプレイカットアウトのインセットを上下左右のpaddingとして適用する。
        // ActionBar が消費した後の残りのインセット(ステータスバー分は消費済み)を
        // コンテンツのルートに反映することで、ナビゲーションバー/ノッチとの被りを防ぐ。
        val rootLayout = findViewById<View>(R.id.rootLayout)
        ViewCompat.setOnApplyWindowInsetsListener(rootLayout) { v, insets ->
            val bars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or
                    WindowInsetsCompat.Type.displayCutout() or
                    WindowInsetsCompat.Type.ime()
            )
            v.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }

        // cameraExecutorはsetupModeSelection()より先に初期化する必要がある
        // (SpinnerのonItemSelectedでinitializeAilia()が呼ばれるため)
        cameraExecutor = Executors.newSingleThreadExecutor { r ->
            Thread(r).also { cameraThread = it }
        }

        // 音声認識はバックグラウンド優先度の専用スレッドで実行し、
        // 推論中でもUIスレッドがCPUを確保できるようにする
        speechExecutor = Executors.newSingleThreadExecutor { r ->
            Thread {
                android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                r.run()
            }.also { speechThread = it }
        }

        initializeViews()
        adjustContentSizeForScreen()
        setupModeSelection()
        updateUIVisibility()

        // Camera and microphone permissions are requested only when their feature is selected.
    }

    private fun initializeViews() {
        voiceAgentSetup = findViewById(R.id.voiceAgentSetup)
        imageView = findViewById(R.id.imageView)
        cameraPreviewView = findViewById(R.id.cameraPreviewView)
        modeRadioGroup = findViewById(R.id.modeRadioGroup)
        algorithmSpinner = findViewById(R.id.algorithmSpinner)
        envSpinner = findViewById(R.id.envSpinner)
        processingTimeTextView = findViewById(R.id.processingTimeTextView)
        modelDownloadProgressTextView = findViewById(R.id.modelDownloadProgressTextView)
        modelDownloadProgressBar = findViewById(R.id.modelDownloadProgressBar)
        resultScrollView = findViewById(R.id.resultScrollView)
        classificationResultTextView = findViewById(R.id.classificationResultTextView)
        tokenizerInputLabel = findViewById(R.id.tokenizerInputLabel)
        tokenizerInputEditText = findViewById(R.id.tokenizerInputEditText)
        tokenizerOutputLabel = findViewById(R.id.tokenizerOutputLabel)
        tokenizerOutputTextView = findViewById(R.id.tokenizerOutputTextView)
        trackingResultTextView = findViewById(R.id.trackingResultTextView)
        voiceInputEditText = findViewById(R.id.voiceInputEditText)
        voiceEnvSpinner = findViewById(R.id.voiceEnvSpinner)
        speechEnvSpinner = findViewById(R.id.speechEnvSpinner)
        speechQuantizationRow = findViewById(R.id.speechQuantizationRow)
        voiceQuantizationRow = findViewById(R.id.voiceQuantizationRow)
        speechQuantizationSpinner = findViewById(R.id.speechQuantizationSpinner)
        voiceQuantizationSpinner = findViewById(R.id.voiceQuantizationSpinner)
        speechQuantizationSpinner.setupQuantization(resources) { mode ->
            if (currentAlgorithm == AlgorithmType.SPEECH_TO_TEXT) {
                if (mode == QuantizationMode.INT8) setupSpeechEnvSpinner()
                resetSpeechModel()
            }
        }
        voiceQuantizationSpinner.setupQuantization(resources) { mode ->
            if (currentAlgorithm == AlgorithmType.TEXT_TO_SPEECH) {
                if (mode == QuantizationMode.INT8) setupVoiceEnvSpinner()
                releaseVoiceModel()
                isInitialized = false
            }
        }
        voiceReplayButton = findViewById(R.id.voiceReplayButton)
        voiceStatusTextView = findViewById(R.id.voiceStatusTextView)
        voiceGenerateButton = findViewById(R.id.voiceGenerateButton)
        voiceResultTextView = findViewById(R.id.voiceResultTextView)
        llmInputEditText = findViewById(R.id.llmInputEditText)
        llmSendButton = findViewById(R.id.llmSendButton)
        llmOutputLabel = findViewById(R.id.llmOutputLabel)
        llmChatContainer = findViewById(R.id.llmChatContainer)
        llmStatusTextView = findViewById(R.id.llmStatusTextView)
        llmEnvSpinner = findViewById(R.id.llmEnvSpinner)
        llmBenchmarkButton = findViewById(R.id.llmBenchmarkButton)
        llmInputBar = findViewById(R.id.llmInputBar)
        toolUseThinkingSwitch = findViewById(R.id.toolUseThinkingSwitch)
        llmMtpSwitch = findViewById(R.id.llmMtpSwitch)
        // MTPのON/OFFを変えたらモデルを開き直す(Assistantは後から外せないため)
        llmMtpSwitch.setOnCheckedChangeListener { _, _ -> releaseLLMSamples() }
        // Graph Switchingは画面ごとの値を表示する(updateLlmGraphSwitchingControls)
        llmGraphSwitchingSwitch = findViewById(R.id.llmGraphSwitchingSwitch)
        llmGraphSwitchingNoteTextView = findViewById(R.id.llmGraphSwitchingNoteTextView)
        llmGraphSwitchingSwitch.setOnCheckedChangeListener(llmGraphSwitchingListener)
        speechGraphSwitchingSwitch = findViewById(R.id.speechGraphSwitchingSwitch)
        speechGraphSwitchingSwitch.isChecked = QnnSupport.defaultSpeechQnnGraphSwitching(selectedSpeechModelType)
        speechGraphSwitchingSwitch.setOnCheckedChangeListener { _, _ -> resetSpeechModel() }
        settingsDebugLabel = findViewById(R.id.settingsDebugLabel)
        settingsQnnFormatLabel = findViewById(R.id.settingsQnnFormatLabel)
        settingsQnnFormatRadioGroup = findViewById(R.id.settingsQnnFormatRadioGroup)
        settingsQnnFormatNoteTextView = findViewById(R.id.settingsQnnFormatNoteTextView)
        settingsDeleteQnnLabel = findViewById(R.id.settingsDeleteQnnLabel)
        settingsSpeechQnnLabel = findViewById(R.id.settingsSpeechQnnLabel)
        settingsSpeechQnnFilesTextView = findViewById(R.id.settingsSpeechQnnFilesTextView)
        settingsSpeechQnnDeleteButton = findViewById(R.id.settingsSpeechQnnDeleteButton)
        settingsLlmQnnLabel = findViewById(R.id.settingsLlmQnnLabel)
        settingsLlmQnnFilesTextView = findViewById(R.id.settingsLlmQnnFilesTextView)
        settingsLlmQnnDeleteButton = findViewById(R.id.settingsLlmQnnDeleteButton)
        settingsSpeechQnnDeleteButton.setOnClickListener {
            confirmDeleteQnnModels(ModelDownloader.QnnModelCategory.SPEECH, "Speech2Text")
        }
        settingsLlmQnnDeleteButton.setOnClickListener {
            confirmDeleteQnnModels(ModelDownloader.QnnModelCategory.LLM, "LLM / VLM / ALM")
        }
        settingsQnnFormatRadioGroup.setOnCheckedChangeListener { _, checkedId ->
            // QNNモデルのフォーマットはメモリ上だけで保持し、再起動でv1.6.0に戻す
            val format = when (checkedId) {
                R.id.settingsQnnFormatV151RadioButton -> QnnSupport.QnnModelFormat.V1_5_1
                R.id.settingsQnnFormatV150RadioButton -> QnnSupport.QnnModelFormat.V1_5_0
                else -> QnnSupport.QnnModelFormat.V1_6_0
            }
            if (format != QnnSupport.modelFormat) {
                QnnSupport.modelFormat = format
                Log.i("AILIA_Main", "QNN model format: ${format.displayName}")
                // 読み込むファイルが変わるため、開いているLLMを解放して次のSend押下時に開き直す
                releaseLLMModels()
            }
        }
        almInputModeRadioGroup = findViewById(R.id.almInputModeRadioGroup)
        almWavRadioButton = findViewById(R.id.almWavRadioButton)
        almMicRadioButton = findViewById(R.id.almMicRadioButton)
        almRecordButton = findViewById(R.id.almRecordButton)
        almInputNameTextView = findViewById(R.id.almInputNameTextView)
        almWaveformView = findViewById(R.id.almWaveformView)
        multimodalImageView = findViewById(R.id.multimodalImageView)
        speechLanguageLabel = findViewById(R.id.speechLanguageLabel)
        speechLanguageSpinner = findViewById(R.id.speechLanguageSpinner)
        speechModeRadioGroup = findViewById(R.id.speechModeRadioGroup)
        diarizationCheckBox = findViewById(R.id.diarizationCheckBox)
        liveModeCheckBox = findViewById(R.id.liveModeCheckBox)
        cameraSpinner = findViewById(R.id.cameraSpinner)
        transcriptTextView = findViewById(R.id.transcriptTextView)
        speechRunButton = findViewById(R.id.speechRunButton)
        micRecordButton = findViewById(R.id.micRecordButton)
        waveformView = findViewById(R.id.waveformView)
        waveformInfoTextView = findViewById(R.id.waveformInfoTextView)
        voiceWaveformView = findViewById(R.id.voiceWaveformView)
        modelSpinner = findViewById(R.id.modelSpinner)
        rootScrollView = findViewById(R.id.rootScrollView)
        setupFollowScroll()
        visionRunButton = findViewById(R.id.visionRunButton)
        speakerProfileLabel = findViewById(R.id.speakerProfileLabel)
        speakerProfileSpinner = findViewById(R.id.speakerProfileSpinner)
        speakerInputModeRadioGroup = findViewById(R.id.speakerInputModeRadioGroup)
        speakerVerifyButton = findViewById(R.id.speakerVerifyButton)
        speakerInputWavNameTextView = findViewById(R.id.speakerInputWavNameTextView)
        speakerRecordedActionButton = findViewById(R.id.speakerRecordedActionButton)
        speakerRegisterButton = findViewById(R.id.speakerRegisterButton)
        speakerReferencePlayButton = findViewById(R.id.speakerReferencePlayButton)
        speakerWaveformView = findViewById(R.id.speakerWaveformView)
        speakerInputPlayButton = findViewById(R.id.speakerInputPlayButton)
        speakerStatusTextView = findViewById(R.id.speakerStatusTextView)
        speakerResultTextView = findViewById(R.id.speakerResultTextView)
        voiceFilterInputWaveformLabel = findViewById(R.id.voiceFilterInputWaveformLabel)
        voiceFilterPlayInputButton = findViewById(R.id.voiceFilterPlayInputButton)
        voiceFilterOutputWaveformLabel = findViewById(R.id.voiceFilterOutputWaveformLabel)
        voiceFilterOutputWaveformView = findViewById(R.id.voiceFilterOutputWaveformView)
        voiceFilterPlayOutputButton = findViewById(R.id.voiceFilterPlayOutputButton)
    }

    private fun setupModeSelection() {
        val algorithms = arrayOf(
            "PoseEstimation",
            "ObjectDetection",
            "Tracking",
            "Tokenize",
            "Classification",
            "BackgroundRemoval",
            "Speech2Text",
            "Text2Speech",
            "LLM",
            "VLM",
            "ALM",
            "ToolUse",
            "Voice Agent",
            "SpeakerVerification",
            "VoiceFilter",
            "Settings",
        )

        // 全体メニュー風の見た目にするため専用のitemレイアウト(白太字・中央寄せ)を使う
        val adapter = ArrayAdapter(this, R.layout.spinner_item_menu, algorithms)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        algorithmSpinner.adapter = adapter

        algorithmSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?,
                view: View?,
                position: Int,
                id: Long
            ) {
                val newAlgorithm = AlgorithmType.values()[position]
                updateEnvSpinner(newAlgorithm)
                updateModelSpinner(newAlgorithm)
                if (newAlgorithm != currentAlgorithm) {
                    switchAlgorithm(newAlgorithm)
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        modeRadioGroup.setOnCheckedChangeListener { _, checkedId ->
            when (checkedId) {
                R.id.imageRadioButton -> {
                    switchToImageMode()
                }

                R.id.cameraRadioButton -> {
                    switchToCameraMode()
                }
            }
        }

        // 初回起動時、最初のモデル初期化より前にデフォルトのenv(GPU等)を確定させる。
        // これを行わないと selectedEnvId=0 のまま初期化され、後から遅延実行される
        // algorithmSpinner の onItemSelected が envスピナーの表示だけをデフォルト値に
        // 更新するため「表示env≠実際に使われるenv」の不一致が起きる。
        updateEnvSpinner(currentAlgorithm)
        updateModelSpinner()
        setupCameraSpinner()
        setupVisionRunButton()

        switchToImageMode()
    }

    /**
     * 画像/カメラの表示領域を画面サイズに合わせて調整する。
     * 横画面でも高さが画面内に収まるよう、正方形の一辺を
     * 「画面幅(マージン込み)」と「画面高さの60%」の小さい方にする。
     * 画面回転時はActivityを作り直さないため、onConfigurationChangedで再計算する。
     */
    private fun adjustContentSizeForScreen() {
        val dm = resources.displayMetrics
        val horizontalMargin = (32 * dm.density).toInt()
        val side = minOf(dm.widthPixels - horizontalMargin, (dm.heightPixels * 0.6f).toInt())
        for (view in listOf<View>(imageView, cameraPreviewView)) {
            val lp = view.layoutParams
            lp.width = side
            lp.height = side
            view.layoutParams = lp
        }
    }

    /** Runボタンが必要な(押すまで実行しない)アルゴリズムかどうか */
    private fun needsVisionRunButton(algorithm: AlgorithmType = currentAlgorithm): Boolean {
        return when (algorithm) {
            AlgorithmType.POSE_ESTIMATION,
            AlgorithmType.OBJECT_DETECTION,
            AlgorithmType.TRACKING,
            AlgorithmType.CLASSIFICATION,
            AlgorithmType.BACKGROUND_REMOVAL,
            AlgorithmType.TOKENIZE -> true
            else -> false
        }
    }

    /** CameraFrameAnalyzerで画像推論を行うアルゴリズムかどうか。 */
    private fun usesVisionCameraInference(algorithm: AlgorithmType): Boolean {
        return when (algorithm) {
            AlgorithmType.POSE_ESTIMATION,
            AlgorithmType.OBJECT_DETECTION,
            AlgorithmType.TRACKING,
            AlgorithmType.CLASSIFICATION,
            AlgorithmType.BACKGROUND_REMOVAL -> true
            else -> false
        }
    }

    /** Run状態をリセットしてボタン表記をRunに戻す */
    private fun resetRunState() {
        runRequested = false
        visionRunButton.text = "Run"
    }

    /** モデル変更前の推論結果を消し、現在の入力表示へ戻す。 */
    private fun resetVisionDisplayForModelChange() {
        // 切り替え前に開始したカメラ推論のUI反映も無効化する。
        visionDisplayGeneration.incrementAndGet()
        latestCameraBitmap = null
        vlmCameraFrameFrozen = false
        processingTimeTextView.text = "Processing Time: -- ms"
        // Speech2Textでは同じTextViewをSpeech Resultとして使うため表記を切り替える。
        classificationResultTextView.text = if (currentAlgorithm == AlgorithmType.SPEECH_TO_TEXT) {
            "Speech Result: --"
        } else {
            "Classification Result: --"
        }
        trackingResultTextView.text = "Tracking Results: --"

        if (modeRadioGroup.checkedRadioButtonId == R.id.cameraRadioButton) {
            // ImageViewはPreviewViewより手前にあるため、前モデルの最終フレームを消す。
            imageView.setImageBitmap(null)
            imageView.invalidate()
        } else if (currentAlgorithm != AlgorithmType.TOKENIZE) {
            val options = Options().apply { inScaled = false }
            imageView.setImageBitmap(
                BitmapFactory.decodeResource(resources, R.raw.person, options)
            )
        }
    }

    private fun setupVisionRunButton() {
        visionRunButton.setOnClickListener {
            if (isDownloadingModel.get()) {
                return@setOnClickListener
            }
            val isCameraMode = modeRadioGroup.checkedRadioButtonId == R.id.cameraRadioButton &&
                currentAlgorithm != AlgorithmType.TOKENIZE
            if (isCameraMode) {
                if (runRequested) {
                    // Stop: フレーム処理を停止する(プレビューは継続)
                    resetRunState()
                    processingTimeTextView.text = "Stopped. Press Run to restart"
                } else {
                    runRequested = true
                    visionRunButton.text = "Stop"
                    // CameraFrameAnalyzerが次フレームから処理を開始する
                }
            } else {
                runRequested = true
                processImageMode()
            }
        }
    }

    private fun setupCameraSpinner() {
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, cameraChoices.map { it.name }.toTypedArray())
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        cameraSpinner.adapter = adapter
        cameraSpinner.setSelection(selectedCameraIndex)
        cameraSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (position != selectedCameraIndex) {
                    selectedCameraIndex = position
                    // カメラモード中なら選択したカメラで再バインドする
                    if (modeRadioGroup.checkedRadioButtonId == R.id.cameraRadioButton) {
                        startCamera()
                    }
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    private fun setupOnnxEnvSpinner(
        useBlas: Boolean,
        target: Spinner = envSpinner,
        fallbackToCpu: Boolean = false,
    ) {
        try {
            if (ailiaEnvironments == null) {
                Ailia.SetTemporaryCachePath(cacheDir.absolutePath)
                ailiaEnvironments = AiliaModel.getEnvironments().filter {
                    isSelectableAiliaEnvironment(it.name)
                }
            }
            // FP16非対応のSoCではQNNを実行できないため、理由を表示して選択できないようにする
            val fp16Supported = QnnSupport.isFp16Supported()
            val disabledPositions = ailiaEnvironments!!.withIndex()
                .filter { (_, env) -> !fp16Supported && QnnSupport.isQnnEnvironmentName(env.name) }
                .map { (index, _) -> index }
                .toSet()
            val envNames = ailiaEnvironments!!.mapIndexed { index, env ->
                val label = "${env.name} (id:${env.id})"
                if (index in disabledPositions) "$label - This SoC QNN FP16 not supported" else label
            }.toTypedArray()
            val adapter = SelectableArrayAdapter(
                this,
                android.R.layout.simple_spinner_item,
                envNames,
                disabledPositions,
            )
            adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
            target.adapter = adapter

            var defaultIndex = 0
            if (useBlas) {
                // デフォルトはBLAS (CPU-OpenBlas)
                val blasIndex = ailiaEnvironments!!.indexOfFirst {
                    it.type == AiliaEnvironment.TYPE_BLAS ||
                        it.name.contains("OpenBlas", ignoreCase = true)
                }
                if (blasIndex >= 0) {
                    defaultIndex = blasIndex
                } else if (fallbackToCpu) {
                    // QNN版にはBLASがないため、先頭のQNNではなく通常CPUを選ぶ。
                    defaultIndex = preferredBlasThenCpuEnvironmentIndex(
                        ailiaEnvironments!!.map { it.type },
                    )
                }
            } else {
                // デフォルトはGPU
                for ((index, env) in ailiaEnvironments!!.withIndex()) {
                    if (env.type == AiliaEnvironment.TYPE_GPU && env.props and AiliaEnvironment.PROPERTY_FP16 == 0) {
                        defaultIndex = index
                        break
                    }
                }
            }
            if (defaultIndex in disabledPositions) {
                // 既定値が選択できないQNNになる構成では、選択可能な先頭の環境に退避する
                defaultIndex = envNames.indices.firstOrNull { it !in disabledPositions } ?: 0
            }
            target.setSelection(defaultIndex)
            selectedEnvId = ailiaEnvironments!![defaultIndex].id

            target.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                    val newEnvId = ailiaEnvironments!![position].id
                    if (newEnvId != selectedEnvId) {
                        selectedEnvId = newEnvId
                        isInitialized = false
                        isDownloadingModel.set(false)
                        resetRunState()
                        resetVisionDisplayForModelChange()
                        val isImageMode = modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton
                        if (isImageMode) {
                            releaseCurrentAlgorithm()
                            processImageMode()
                        } else {
                            // Camera mode: cameraExecutorでリリース→再初期化
                            cameraExecutor.execute {
                                releaseCurrentAlgorithm()
                            }
                        }
                    }
                }
                override fun onNothingSelected(parent: AdapterView<*>?) {}
            }

            target.visibility = View.VISIBLE
        } catch (e: Exception) {
            Log.e("AILIA_Main", "Failed to get ailia environments: ${e.message}")
            target.visibility = View.GONE
        }
    }

    private fun updateEnvSpinner(algorithm: AlgorithmType) {
        when (algorithm) {
            AlgorithmType.POSE_ESTIMATION, AlgorithmType.BACKGROUND_REMOVAL -> {
                setupOnnxEnvSpinner(useBlas = false)
            }

            AlgorithmType.SPEAKER_VERIFICATION,
            AlgorithmType.VOICE_FILTER -> {
                setupOnnxEnvSpinner(useBlas = true, fallbackToCpu = true)
            }

            AlgorithmType.TOKENIZE -> {
                setupOnnxEnvSpinner(useBlas = true)
            }

            AlgorithmType.SPEECH_TO_TEXT -> {
                // Speech2Textのバックエンド選択はRun/Recordボタンの右側に表示する
                envSpinner.visibility = View.GONE
                setupSpeechEnvSpinner()
            }

            AlgorithmType.TEXT_TO_SPEECH -> {
                // TTSのバックエンド選択はGenerateボタンの右側に表示する
                envSpinner.visibility = View.GONE
                setupVoiceEnvSpinner()
            }

            AlgorithmType.OBJECT_DETECTION, AlgorithmType.CLASSIFICATION, AlgorithmType.TRACKING -> {
                if (selectedRuntime == "ONNX") {
                    setupOnnxEnvSpinner(useBlas = true)
                } else {
                    // TFLite: Reference (CPU) と NNAPI を表示
                    val tfliteEnvNames = arrayOf("Reference (CPU)", "NNAPI")
                    val tfliteEnvIds = intArrayOf(AiliaTFLite.AILIA_TFLITE_ENV_REFERENCE, AiliaTFLite.AILIA_TFLITE_ENV_NNAPI)
                    val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, tfliteEnvNames)
                    adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
                    envSpinner.adapter = adapter

                    // デフォルトは NNAPI
                    envSpinner.setSelection(1)
                    selectedEnvId = AiliaTFLite.AILIA_TFLITE_ENV_NNAPI

                    envSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
                        override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                            val newEnvId = tfliteEnvIds[position]
                            if (newEnvId != selectedEnvId) {
                                selectedEnvId = newEnvId
                                isInitialized = false
                                isDownloadingModel.set(false)
                                resetRunState()
                                resetVisionDisplayForModelChange()
                                val isImageMode = modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton
                                if (isImageMode) {
                                    releaseCurrentAlgorithm()
                                    processImageMode()
                                } else {
                                    cameraExecutor.execute {
                                        releaseCurrentAlgorithm()
                                    }
                                }
                            }
                        }
                        override fun onNothingSelected(parent: AdapterView<*>?) {}
                    }

                    envSpinner.visibility = View.VISIBLE
                }
            }

            else -> {
                envSpinner.visibility = View.GONE
            }
        }
    }

    /**
     * モデル選択スピナーを現在のアルゴリズムに合わせて更新する。
     * S2T/TTS/LLMのモデル選択や、YOLOX等のTFLite/ONNX(ランタイム)選択もここに統合。
     */
    private fun updateModelSpinner(algorithm: AlgorithmType = currentAlgorithm) {
        var selectedIndex = 0
        val items: Array<String> = when (algorithm) {
            AlgorithmType.POSE_ESTIMATION -> {
                selectedRuntime = "ONNX"
                arrayOf("LightweightHumanPose")
            }
            AlgorithmType.OBJECT_DETECTION -> {
                selectedIndex = when {
                    selectedRuntime == "ONNX" && useDetic -> 3
                    selectedRuntime == "ONNX" && useDetr -> 2
                    selectedRuntime == "ONNX" -> 1
                    else -> 0
                }
                arrayOf("YOLOX-S (TFLite)", "YOLOX-S (ONNX)", "DETR ResNet50 (ONNX)", "Detic Swin-B LVIS (ONNX)")
            }
            AlgorithmType.TRACKING -> {
                selectedIndex = if (selectedRuntime == "ONNX") 1 else 0
                arrayOf("YOLOX-S + ByteTrack (TFLite)", "YOLOX-S + ByteTrack (ONNX)")
            }
            AlgorithmType.CLASSIFICATION -> {
                selectedIndex = when {
                    selectedRuntime == "TFLite" && classificationSample.modelType == TFLiteClassificationModelType.RESNET50 -> 1
                    selectedRuntime == "TFLite" -> 0
                    onnxClassificationSample.modelType == OnnxClassificationModelType.VIT_B16 -> 4
                    onnxClassificationSample.modelType == OnnxClassificationModelType.RESNET50 -> 3
                    else -> 2
                }
                arrayOf(
                    "MobileNetV2 (TFLite)",
                    "ResNet50 (TFLite)",
                    "MobileNetV2 (ONNX)",
                    "ResNet50 (ONNX)",
                    "ViT-B/16 (ONNX)",
                )
            }
            AlgorithmType.TOKENIZE -> arrayOf("Multilingual MiniLMv2 (L12)")
            AlgorithmType.BACKGROUND_REMOVAL -> {
                selectedRuntime = "ONNX"
                arrayOf("U-2-Net")
            }
            AlgorithmType.SPEECH_TO_TEXT -> {
                selectedIndex = SpeechModelType.values().indexOf(selectedSpeechModelType)
                // この端末向けのNPUモデル(.qnn/.neuron)があるモデルはNPUで実行できることを併記する
                SpeechModelType.values().map { type ->
                    SpeechNpuModel.of(type)?.let { "${type.displayName} (${it.backend})" }
                        ?: type.displayName
                }.toTypedArray()
            }
            AlgorithmType.TEXT_TO_SPEECH -> {
                selectedIndex = VoiceModelType.values().indexOf(selectedVoiceModelType)
                // この端末向けのNPUモデル(.qnn/.neuron)があるモデルはNPUで実行できることを併記する
                VoiceModelType.values().map { type ->
                    VoiceNpuModel.of(type)?.let { "${type.displayName} (${it.backend})" }
                        ?: type.displayName
                }.toTypedArray()
            }
            AlgorithmType.LLM -> {
                selectedIndex = LLMModelType.values().indexOf(selectedLLMModelType)
                LLMModelType.values().map { "${it.displayName} (Q4_K_M)" }.toTypedArray()
            }
            AlgorithmType.MULTIMODAL_LLM, AlgorithmType.ALM, AlgorithmType.TOOL_USE -> {
                selectedIndex = LLMModelType.GEMMA_4_MODELS.indexOf(selectedGemma4ModelType)
                LLMModelType.GEMMA_4_MODELS.map { "${it.displayName} (Q4_K_M)" }.toTypedArray()
            }
            AlgorithmType.SPEAKER_VERIFICATION -> {
                selectedRuntime = "ONNX"
                arrayOf("WeSpeaker ResNet34 (VoxCeleb) + Silero VAD v6")
            }
            AlgorithmType.VOICE_FILTER -> {
                selectedRuntime = "ONNX"
                arrayOf("VoiceFilter + dynamic d-vector embedder + Silero VAD v6")
            }
            AlgorithmType.VOICE_AGENT -> arrayOf("Voice Agent")
            AlgorithmType.SETTINGS -> arrayOf("Settings")
        }

        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, items)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        modelSpinner.onItemSelectedListener = null
        modelSpinner.adapter = adapter
        if (selectedIndex in items.indices) {
            modelSpinner.setSelection(selectedIndex, false)
        }
        modelSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                onModelSelected(algorithm, position)
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        when (algorithm) {
            AlgorithmType.LLM -> setupLLMBackendSpinner()
            // 選んだモデルのQNN対応状況で選択肢を決める
            AlgorithmType.MULTIMODAL_LLM, AlgorithmType.ALM, AlgorithmType.TOOL_USE ->
                setupLLMBackendSpinner(selectedGemma4ModelType)
            else -> {}
        }
    }

    /**
     * LLMの実行バックエンド(CPU/NPU)選択スピナーを更新する。
     * NPU(QNN/Neuron)はailia LLMのAPIで取得したSoC名に対応する変換済みモデルがある場合のみ選択できる。
     */
    private fun setupLLMBackendSpinner(modelType: LLMModelType = selectedLLMModelType) {
        val backends = LLMBackend.values().filter {
            it != LLMBackend.NPU || LlmNpu.isAvailable(modelType)
        }
        // 希望のバックエンドが使えないモデル(QNN版のないE4Bなど)ではCPUを自動で選ぶ
        selectedLLMBackend = if (preferredLLMBackend in backends) preferredLLMBackend else backends.first()
        val items = backends.map { backend ->
            when (backend) {
                // 使用するモデルファイルが分かるようにSoC名を併記する
                LLMBackend.NPU -> {
                    // QNNで既定(v1.6.0)以外のフォーマットを選んでいる場合は分かるように併記する
                    val format = QnnSupport.modelFormat
                    val suffix = if (!LlmNpu.isNeuron && format != QnnSupport.QnnModelFormat.V1_6_0) " (${format.displayName})" else ""
                    "${backend.displayName} ${LlmNpu.socName}$suffix"
                }
                else -> backend.displayName
            }
        }.toTypedArray()

        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, items)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        llmEnvSpinner.onItemSelectedListener = null
        llmEnvSpinner.adapter = adapter
        llmEnvSpinner.setSelection(backends.indexOf(selectedLLMBackend).coerceAtLeast(0), false)
        llmGraphSwitchingSwitch.isEnabled = LlmNpu.isQnn(selectedLLMBackend)
        updateLlmGraphSwitchingControls()
        llmEnvSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val newBackend = backends[position]
                if (newBackend != selectedLLMBackend) {
                    selectedLLMBackend = newBackend
                    preferredLLMBackend = newBackend
                    llmGraphSwitchingSwitch.isEnabled = LlmNpu.isQnn(newBackend)
                    updateLlmGraphSwitchingControls()
                    // バックエンド切り替え時は解放のみ(ダウンロードはSend押下時)
                    releaseLLMSamples()
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    /**
     * Speech2Textの実行バックエンド選択スピナーを更新する。
     * ailia SDKの環境(CPU/BLASなど)に加え、ailia SpeechのAPIで取得したSoC名に対応する
     * 変換済みNPUモデルがある場合は "QNN <SoC名>"(.qnn) または "Neuron <SoC名>"(.neuron) を選択肢に追加する。
     * ailia SDKのQNN環境はailia Speechでは使わないため選択肢から外す。
     */
    private fun setupSpeechEnvSpinner() {
        val environments = try {
            if (ailiaEnvironments == null) {
                Ailia.SetTemporaryCachePath(cacheDir.absolutePath)
                ailiaEnvironments = AiliaModel.getEnvironments().filter {
                    isSelectableAiliaEnvironment(it.name)
                }
            }
            ailiaEnvironments!!.filter { !QnnSupport.isQnnEnvironmentName(it.name) }
        } catch (e: Exception) {
            Log.e("AILIA_Main", "Failed to get ailia environments: ${e.message}")
            emptyList()
        }
        val npuModel = SpeechNpuModel.of(selectedSpeechModelType)
        val items = environments.map { "${it.name} (id:${it.id})" }.toMutableList()
        if (npuModel != null) items.add(npuModel.label)
        val npuPosition = if (npuModel != null) items.size - 1 else -1
        // NPU版のないモデルではBLAS(なければCPU)で実行する。VADと話者分離もこの環境で動かす
        val cpuIndex = if (environments.isEmpty()) -1 else preferredBlasThenCpuEnvironmentIndex(environments.map { it.type })
        val currentIndex = environments.indexOfFirst { it.id == selectedEnvId }
        val int8 = speechQuantizationSpinner.quantizationMode == QuantizationMode.INT8
        val cpuSelectionIndex = when {
            int8 -> environments.indexOfFirst { it.id == QuantizationMode.CPU_ENV_ID }
            currentIndex >= 0 && !selectedSpeechUseNpu -> currentIndex
            else -> cpuIndex
        }
        selectedSpeechUseNpu = !int8 && npuModel != null && preferredSpeechUseNpu
        val selection = if (selectedSpeechUseNpu) npuPosition else cpuSelectionIndex
        environments.getOrNull(if (selectedSpeechUseNpu) cpuIndex else selection)?.let { selectedEnvId = it.id }

        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, items)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        speechEnvSpinner.onItemSelectedListener = null
        speechEnvSpinner.adapter = adapter
        if (selection >= 0) speechEnvSpinner.setSelection(selection, false)
        speechGraphSwitchingSwitch.isEnabled = isSpeechGraphSwitchingAvailable()
        speechEnvSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val newUseNpu = position == npuPosition
                val newEnvId = if (newUseNpu) {
                    if (cpuIndex >= 0) environments[cpuIndex].id else selectedEnvId
                } else {
                    environments[position].id
                }
                if (newUseNpu != selectedSpeechUseNpu || newEnvId != selectedEnvId) {
                    selectedSpeechUseNpu = newUseNpu
                    preferredSpeechUseNpu = newUseNpu
                    speechQuantizationSpinner.resetQuantizationIfUnsupported(newEnvId, newUseNpu)
                    selectedEnvId = newEnvId
                    speechGraphSwitchingSwitch.isEnabled = isSpeechGraphSwitchingAvailable()
                    // バックエンド切り替え時は解放のみ(ダウンロードはRun/Record押下時)
                    resetSpeechModel()
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        speechEnvSpinner.visibility = if (items.isEmpty()) View.GONE else View.VISIBLE
    }

    /**
     * Text2Speechの実行バックエンド選択スピナーを更新する。
     * ailia SDKの環境(CPU/BLAS/GPUなど)に加え、ailia VoiceのAPIで取得したSoC名に対応する
     * 変換済みNPUモデルがある場合(GPT-SoVITS V2-Pro)は "QNN <SoC名>" または "Neuron <SoC名>" を選択肢に追加する。
     * NPUを選んだときはdecoderとVITSをNPUで実行し、残りのグラフはBLAS(なければCPU)で実行する。
     */
    private fun setupVoiceEnvSpinner() {
        val environments = try {
            if (ailiaEnvironments == null) {
                Ailia.SetTemporaryCachePath(cacheDir.absolutePath)
                ailiaEnvironments = AiliaModel.getEnvironments().filter {
                    isSelectableAiliaEnvironment(it.name)
                }
            }
            // FP16非対応のSoCではailia SDKのQNN環境を実行できないため選択肢から外す
            ailiaEnvironments!!.filter { !QnnSupport.isQnnEnvironmentName(it.name) || QnnSupport.isFp16Supported() }
        } catch (e: Exception) {
            Log.e("AILIA_Main", "Failed to get ailia environments: ${e.message}")
            emptyList()
        }
        val npuModel = VoiceNpuModel.of(selectedVoiceModelType)
        val items = environments.map { "${it.name} (id:${it.id})" }.toMutableList()
        if (npuModel != null) items.add(npuModel.label)
        val npuPosition = if (npuModel != null) items.size - 1 else -1
        val cpuEnvironments = environments.filter { !QnnSupport.isQnnEnvironmentName(it.name) }
        val cpuIndex = if (cpuEnvironments.isEmpty()) -1 else
            environments.indexOf(cpuEnvironments[preferredBlasThenCpuEnvironmentIndex(cpuEnvironments.map { it.type })])
        val currentIndex = environments.indexOfFirst { it.id == selectedEnvId }
        val supported = selectedVoiceModelType.supportsQuantization
        voiceQuantizationRow.visibility = if (supported) View.VISIBLE else View.GONE
        if (!supported) voiceQuantizationSpinner.setSelection(QuantizationMode.NONE.ordinal)
        val int8 = voiceQuantizationSpinner.quantizationMode == QuantizationMode.INT8
        val cpuSelectionIndex = when {
            int8 -> environments.indexOfFirst { it.id == QuantizationMode.CPU_ENV_ID }
            currentIndex >= 0 && !selectedVoiceUseNpu -> currentIndex
            else -> cpuIndex
        }
        selectedVoiceUseNpu = !int8 && npuModel != null && preferredVoiceUseNpu
        val selection = if (selectedVoiceUseNpu) npuPosition else cpuSelectionIndex
        environments.getOrNull(if (selectedVoiceUseNpu) cpuIndex else selection)?.let { selectedEnvId = it.id }

        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, items)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        voiceEnvSpinner.onItemSelectedListener = null
        voiceEnvSpinner.adapter = adapter
        if (selection >= 0) voiceEnvSpinner.setSelection(selection, false)
        voiceEnvSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val newUseNpu = position == npuPosition
                val newEnvId = if (newUseNpu) {
                    if (cpuIndex >= 0) environments[cpuIndex].id else selectedEnvId
                } else {
                    environments[position].id
                }
                if (newUseNpu != selectedVoiceUseNpu || newEnvId != selectedEnvId) {
                    selectedVoiceUseNpu = newUseNpu
                    preferredVoiceUseNpu = newUseNpu
                    voiceQuantizationSpinner.resetQuantizationIfUnsupported(newEnvId, newUseNpu)
                    selectedEnvId = newEnvId
                    // バックエンド切り替え時は解放のみ(ダウンロードはGenerate押下時)
                    releaseVoiceModel()
                    isInitialized = false
                    isDownloadingModel.set(false)
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        voiceEnvSpinner.visibility = if (items.isEmpty()) View.GONE else View.VISIBLE
    }

    /** Text2Speechのモデルを初期化したcameraExecutorで解放する(QNNは初期化したスレッドで解放する必要がある)。 */
    private fun releaseVoiceModel() = runOnModelThread(cameraExecutor, cameraThread) {
        voiceSample.releaseVoice()
    }

    /** Graph SwitchingはQNNでのみ使えるため、NeuronやCPUを選んでいるときは無効にする。 */
    private fun isSpeechGraphSwitchingAvailable(): Boolean =
        selectedSpeechUseNpu && SpeechNpuModel.of(selectedSpeechModelType)?.isQnn == true

    /** Settingsに表示するダウンロード済みQNNモデルの一覧を更新する。 */
    private fun refreshQnnModelFileLists() {
        fun update(category: ModelDownloader.QnnModelCategory, textView: TextView, button: Button) {
            val files = ModelDownloader.listQnnModelFiles(this, category)
            textView.text = if (files.isEmpty()) {
                "No downloaded NPU models"
            } else {
                files.joinToString("\n") { file ->
                    val partial = if (file.name.endsWith(".download")) " (partial)" else ""
                    "${file.name.removeSuffix(".download")} - ${formatFileSize(file.length())}$partial"
                }
            }
            button.isEnabled = files.isNotEmpty()
        }
        update(ModelDownloader.QnnModelCategory.SPEECH, settingsSpeechQnnFilesTextView, settingsSpeechQnnDeleteButton)
        update(ModelDownloader.QnnModelCategory.LLM, settingsLlmQnnFilesTextView, settingsLlmQnnDeleteButton)
    }

    private fun formatFileSize(bytes: Long): String {
        val mb = bytes / (1024.0 * 1024.0)
        return if (mb >= 1024) String.format(Locale.ROOT, "%.2f GB", mb / 1024) else String.format(Locale.ROOT, "%.0f MB", mb)
    }

    /** 確認ダイアログを出してから、指定した種類のQNNモデルを削除する。 */
    private fun confirmDeleteQnnModels(category: ModelDownloader.QnnModelCategory, title: String) {
        val files = ModelDownloader.listQnnModelFiles(this, category)
        if (files.isEmpty()) return
        val totalSize = formatFileSize(files.sumOf { it.length() })
        AlertDialog.Builder(this)
            .setTitle("Delete $title NPU models?")
            .setMessage(files.joinToString("\n") { it.name } + "\n\nTotal: $totalSize")
            .setPositiveButton("Delete") { _, _ -> deleteQnnModels(category) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun deleteQnnModels(category: ModelDownloader.QnnModelCategory) {
        // 開いているモデルが削除対象のファイルを参照しないよう、モデルのスレッドで解放してから削除する
        val deleteFiles = {
            val failed = ModelDownloader.deleteQnnModelFiles(this, category)
            runOnUiThreadIfActive {
                refreshQnnModelFileLists()
                val message = if (failed.isEmpty()) "Deleted NPU models" else "Failed to delete: ${failed.joinToString { it.name }}"
                Toast.makeText(this, message, Toast.LENGTH_SHORT).show()
            }
        }
        when (category) {
            ModelDownloader.QnnModelCategory.SPEECH -> runOnModelThread(speechExecutor, speechThread) {
                speechSample.releaseSpeech()
                deleteFiles()
            }
            ModelDownloader.QnnModelCategory.LLM -> {
                releaseLLMSamples()
                runOnModelThread(cameraExecutor, cameraThread) {
                    SharedLLM.release()
                    deleteFiles()
                }
            }
        }
    }

    /** LLM系の初期化失敗時の表示。ダウンロードに失敗した場合はその理由を優先して表示する。 */
    private fun llmInitFailedStatus(downloadError: String?): String =
        if (downloadError != null) "Status: Model download failed - $downloadError" else "Status: Initialization failed"

    /**
     * QNNのモデルは初期化したスレッドで解放する。
     * 別スレッドで解放すると、同じプロセスでもう一方(Speech/LLM)がQNN deviceを作るときに
     * QNN_DEVICE_ERROR_INVALID_CONFIG(14001)で失敗するため。
     * 対象のスレッド上ならその場で解放し、それ以外は後続の初期化より先に実行されるよう投入する。
     */
    private fun runOnModelThread(executor: ExecutorService, thread: Thread?, block: () -> Unit) {
        if (Thread.currentThread() === thread) {
            block()
            return
        }
        try {
            executor.execute(block)
        } catch (e: java.util.concurrent.RejectedExecutionException) {
            Log.w("AILIA_Main", "Model thread is shut down, skipped release: ${e.message}")
        }
    }

    /** 録音を止めてSpeech2Textのモデルを解放し、次のRun/Record押下時に初期化し直す。 */
    private fun resetSpeechModel() {
        stopMicRecording(finalize = false)
        releaseSpeechModel()
        isInitialized = false
        isDownloadingModel.set(false)
    }

    /** Speech2Textのモデルを初期化したspeechExecutorで解放する。 */
    private fun releaseSpeechModel() = runOnModelThread(speechExecutor, speechThread) {
        speechSample.releaseSpeech()
    }

    /** LLM/VLM/ALM/Tool Useのモデルを初期化したcameraExecutorで解放する。 */
    private fun releaseLLMModels(block: () -> Unit = {
        llmSample.release()
        multimodalLLMSample.release()
        almSample.release()
        toolUseSample.release()
    }) = runOnModelThread(cameraExecutor, cameraThread, block)

    /** LLM / VLM / ALM / Tool Useで共有しているモデルを閉じる。LLM系以外の画面に移るときに呼ぶ。 */
    private fun releaseSharedLLM() = runOnModelThread(cameraExecutor, cameraThread) {
        SharedLLM.release()
    }

    /**
     * LLM系の画面でGraph Switchingを切り替えたら、その画面の選択として覚えてモデルを開き直す。
     * Graph SwitchingはopenModelFileより前にしか設定できないため。
     */
    private val llmGraphSwitchingListener = CompoundButton.OnCheckedChangeListener { _, checked ->
        llmGraphSwitchingSelections[currentAlgorithm] = checked
        updateLlmGraphSwitchingControls()
        releaseLLMSamples()
    }

    /** 画像・音声を入力するLLM系の画面(VLM/ALM)か。 */
    private fun isLlmMediaScreen(algorithm: AlgorithmType): Boolean =
        algorithm == AlgorithmType.MULTIMODAL_LLM || algorithm == AlgorithmType.ALM

    /** LLM系の画面のGraph Switchingの選択。未操作なら端末と画面の種類ごとの既定値。 */
    private fun llmGraphSwitchingSelection(algorithm: AlgorithmType): Boolean =
        llmGraphSwitchingSelections.getOrPut(algorithm) {
            QnnSupport.defaultLlmQnnGraphSwitching(mediaInput = isLlmMediaScreen(algorithm))
        }

    /**
     * スイッチを表示中の画面の選択に合わせる。既定でオンの画面(sm8475のVLM/ALM)をQNNでオフにした場合は、
     * 画像・音声の入力がメモリ不足で失敗しうることを表示する。
     */
    private fun updateLlmGraphSwitchingControls() {
        if (currentAlgorithm !in LLM_ALGORITHMS) return
        val selected = llmGraphSwitchingSelection(currentAlgorithm)
        if (llmGraphSwitchingSwitch.isChecked != selected) {
            llmGraphSwitchingSwitch.setOnCheckedChangeListener(null)
            llmGraphSwitchingSwitch.isChecked = selected
            llmGraphSwitchingSwitch.setOnCheckedChangeListener(llmGraphSwitchingListener)
        }
        val warn = LlmNpu.isQnn(selectedLLMBackend) && !selected &&
            QnnSupport.defaultLlmQnnGraphSwitching(mediaInput = isLlmMediaScreen(currentAlgorithm))
        llmGraphSwitchingNoteTextView.visibility = if (warn) View.VISIBLE else View.GONE
    }

    /**
     * LLM系のモデルを解放する。バックエンドやMTPの切り替え時に呼び出す。
     * MTPのAssistantはインスタンスを作り直さないと外せないため、次のSend押下時に初期化し直す。
     */
    private fun releaseLLMSamples() {
        releaseLLMModels()
        isInitialized = false
        llmChatContainer.removeAllViews()
        setLLMControlsEnabled(true)
        llmStatusTextView.text = "Status: Press Send to run"
    }

    /** モデル選択スピナーの選択変更を各アルゴリズムに反映する */
    private fun onModelSelected(algorithm: AlgorithmType, position: Int) {
        when (algorithm) {
            AlgorithmType.OBJECT_DETECTION -> {
                val newRuntime = if (position >= 1) "ONNX" else "TFLite"
                val newUseDetr = position == 2
                val newUseDetic = position == 3
                if (newRuntime != selectedRuntime || newUseDetr != useDetr || newUseDetic != useDetic) {
                    selectedRuntime = newRuntime
                    useDetr = newUseDetr
                    useDetic = newUseDetic
                    updateEnvSpinner(algorithm)
                    isInitialized = false
                    isDownloadingModel.set(false)
                    resetRunState()
                    resetVisionDisplayForModelChange()
                    val isImageMode = modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton
                    if (isImageMode) {
                        releaseCurrentAlgorithm()
                        processImageMode()
                    } else {
                        cameraExecutor.execute {
                            releaseCurrentAlgorithm()
                        }
                    }
                }
            }
            AlgorithmType.TRACKING -> {
                val newRuntime = if (position == 1) "ONNX" else "TFLite"
                if (newRuntime != selectedRuntime) {
                    selectedRuntime = newRuntime
                    updateEnvSpinner(algorithm)
                    isInitialized = false
                    isDownloadingModel.set(false)
                    resetRunState()
                    resetVisionDisplayForModelChange()
                    val isImageMode = modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton
                    if (isImageMode) {
                        releaseCurrentAlgorithm()
                        processImageMode()
                    } else {
                        cameraExecutor.execute {
                            releaseCurrentAlgorithm()
                        }
                    }
                }
            }
            AlgorithmType.CLASSIFICATION -> {
                val newRuntime = if (position <= 1) "TFLite" else "ONNX"
                val newTfliteModel = when (position) {
                    1 -> TFLiteClassificationModelType.RESNET50
                    else -> TFLiteClassificationModelType.MOBILENETV2
                }
                val newOnnxModel = when (position) {
                    3 -> OnnxClassificationModelType.RESNET50
                    4 -> OnnxClassificationModelType.VIT_B16
                    else -> OnnxClassificationModelType.MOBILENETV2
                }
                val modelChanged = if (newRuntime == "TFLite") {
                    newTfliteModel != classificationSample.modelType
                } else {
                    newOnnxModel != onnxClassificationSample.modelType
                }
                if (newRuntime != selectedRuntime || modelChanged) {
                    selectedRuntime = newRuntime
                    if (newRuntime == "TFLite") {
                        classificationSample.modelType = newTfliteModel
                    } else {
                        onnxClassificationSample.modelType = newOnnxModel
                    }
                    updateEnvSpinner(algorithm)
                    isInitialized = false
                    isDownloadingModel.set(false)
                    resetRunState()
                    resetVisionDisplayForModelChange()
                    val isImageMode = modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton
                    if (isImageMode) {
                        releaseCurrentAlgorithm()
                        processImageMode()
                    } else {
                        cameraExecutor.execute {
                            releaseCurrentAlgorithm()
                        }
                    }
                }
            }
            AlgorithmType.SPEECH_TO_TEXT -> {
                val newType = SpeechModelType.values()[position]
                if (newType != selectedSpeechModelType) {
                    selectedSpeechModelType = newType
                    // 選んだモデルのQNN対応状況で選択肢を決める
                    setupSpeechEnvSpinner()
                    // Graph Switchingの初期値はモデルごとに異なるため、モデルを変えたら既定値に戻す
                    speechGraphSwitchingSwitch.setOnCheckedChangeListener(null)
                    speechGraphSwitchingSwitch.isChecked = QnnSupport.defaultSpeechQnnGraphSwitching(newType)
                    speechGraphSwitchingSwitch.setOnCheckedChangeListener { _, _ -> resetSpeechModel() }
                    // モデルダウンロードはRun/Record押下時まで遅延する
                    resetSpeechModel()
                    clearTranscript()
                    classificationResultTextView.text = "Speech Result: --"
                }
            }
            AlgorithmType.TEXT_TO_SPEECH -> {
                val newType = VoiceModelType.values()[position]
                if (newType != selectedVoiceModelType) {
                    selectedVoiceModelType = newType
                    // モデル切り替え時は解放のみ(ダウンロードはGenerate押下時)
                    releaseVoiceModel()
                    isInitialized = false
                    // 選んだモデルのNPU対応状況で選択肢を決める
                    setupVoiceEnvSpinner()
                    voiceWaveformView.clear()
                    voiceReplayButton.visibility = View.GONE
                    voiceResultTextView.text = ""
                    voiceInputEditText.setText(newType.defaultText)
                    voiceStatusTextView.text = "Status: Press Generate to synthesize"
                    processingTimeTextView.text = "Processing Time: -- ms"
                }
            }
            AlgorithmType.LLM -> {
                val newType = LLMModelType.values()[position]
                if (newType != selectedLLMModelType) {
                    selectedLLMModelType = newType
                    // モデル切り替え時は解放のみ(ダウンロードはSend押下時)
                    releaseLLMModels { llmSample.release() }
                    isInitialized = false
                    llmChatContainer.removeAllViews()
                    setLLMControlsEnabled(true)
                    llmStatusTextView.text = "Status: Press Send to run"
                    // モデルによってQNNモデルの有無が変わるためバックエンド選択を作り直す
                    setupLLMBackendSpinner()
                }
            }
            AlgorithmType.MULTIMODAL_LLM, AlgorithmType.ALM, AlgorithmType.TOOL_USE -> {
                val newType = LLMModelType.GEMMA_4_MODELS[position]
                if (newType != selectedGemma4ModelType) {
                    selectedGemma4ModelType = newType
                    // モデル切り替え時は解放のみ(ダウンロードはSend押下時)
                    releaseLLMModels {
                        multimodalLLMSample.release()
                        almSample.release()
                        toolUseSample.release()
                    }
                    isInitialized = false
                    llmChatContainer.removeAllViews()
                    setLLMControlsEnabled(true)
                    llmStatusTextView.text = "Status: Press Send to run"
                    setupLLMBackendSpinner(newType)
                }
            }
            else -> {}
        }
    }

    private fun processAlgorithm(
        img: ByteArray,
        bitmap: Bitmap,
        canvas: Canvas,
        w: Int,
        h: Int,
        tokenizerInput: String? = null,
    ): Long {
        val paint = Paint().apply {
            color = Color.WHITE
        }

        val paint2 = Paint().apply {
            style = Paint.Style.STROKE
            color = Color.RED
            strokeWidth = 3f
        }

        val textPaint = Paint().apply {
            color = Color.BLACK
            textSize = 30f
            isAntiAlias = true
        }

        return when (currentAlgorithm) {
            AlgorithmType.POSE_ESTIMATION -> {
                poseEstimatorSample.processPoseEstimation(img, canvas, paint, w, h)
            }

            AlgorithmType.OBJECT_DETECTION -> {
                if (selectedRuntime == "ONNX" && useDetic) {
                    deticSample.processObjectDetection(bitmap, canvas, paint2, textPaint, w, h)
                } else if (selectedRuntime == "ONNX" && useDetr) {
                    detrSample.processObjectDetection(bitmap, canvas, paint2, textPaint, w, h)
                } else if (selectedRuntime == "ONNX") {
                    onnxObjectDetectionSample.processObjectDetection(
                        img, canvas, paint2, textPaint, w, h
                    )
                } else {
                    objectDetectionSample.processObjectDetection(
                        bitmap, canvas, paint2, textPaint, w, h
                    )
                }
            }

            AlgorithmType.CLASSIFICATION -> {
                if (selectedRuntime == "ONNX") {
                    val time = onnxClassificationSample.processClassification(img, w, h)
                    val result = onnxClassificationSample.getLastClassificationResult()
                    runOnUiThreadIfActive {
                        classificationResultTextView.text = "Classification Result:\n$result"
                    }
                    time
                } else {
                    val time = classificationSample.processClassification(bitmap)
                    val result = classificationSample.getLastClassificationResult()
                    runOnUiThreadIfActive {
                        classificationResultTextView.text = "Classification Result:\n$result"
                    }
                    time
                }
            }

            AlgorithmType.BACKGROUND_REMOVAL -> {
                u2netSample.process(bitmap, canvas, w, h)
            }

            AlgorithmType.TOKENIZE -> {
                val inputText = tokenizerInput.orEmpty().ifEmpty { "今日、新しいiPhoneが発売されました" }
                val labels = listOf("スマートフォン", "エンタメ", "スポーツ", "政治", "科学")
                val time = miniLMv2Sample.predict(inputText, labels)
                val result = miniLMv2Sample.getLastResult()
                runOnUiThreadIfActive {
                    tokenizerOutputTextView.text = "Result:\n$result"
                }
                time
            }

            AlgorithmType.TRACKING -> {
                if (selectedRuntime == "ONNX") {
                    val detectionTime = onnxObjectDetectionSample.processObjectDetectionWithoutDrawing(
                        img, w, h, threshold = 0.1f, iou = 1.0f
                    )
                    val detectionResults = onnxObjectDetectionSample.getDetectionResults()
                    val trackingTime = trackerSample.processTrackingWithDetections(
                        canvas, paint2, w, h, detectionResults
                    )
                    val trackingInfo = trackerSample.getLastTrackingResult()
                    runOnUiThreadIfActive {
                        trackingResultTextView.text = "Tracking Results: $trackingInfo"
                    }
                    detectionTime + trackingTime
                } else {
                    // First run object detection to get detection results without drawing
                    val detectionTime = objectDetectionSample.processObjectDetectionWithoutDrawing(
                        bitmap, threshold = 0.1f, iou = 1.0f
                    )
                    val detectionResults = objectDetectionSample.getDetectionResults()
                    // Then run tracking with the detection results and draw the tracking results
                    val trackingTime = trackerSample.processTrackingWithDetections(
                        canvas, paint2, w, h, detectionResults
                    )
                    val trackingInfo = trackerSample.getLastTrackingResult()
                    runOnUiThreadIfActive {
                        trackingResultTextView.text = "Tracking Results: $trackingInfo"
                    }
                    detectionTime + trackingTime
                }
            }

            AlgorithmType.SPEECH_TO_TEXT -> {
                // Speech is handled asynchronously via the Run/Record buttons
                0
            }

            AlgorithmType.TEXT_TO_SPEECH -> {
                // Voice is handled asynchronously via the generate button
                0
            }

            AlgorithmType.LLM, AlgorithmType.MULTIMODAL_LLM, AlgorithmType.ALM,
            AlgorithmType.TOOL_USE -> {
                // LLM modes are handled asynchronously via the send button
                0
            }

            AlgorithmType.SPEAKER_VERIFICATION, AlgorithmType.VOICE_FILTER -> {
                // Speaker audio tools are handled asynchronously via their WAV/Mic controls.
                0
            }

            // Settings has no model to run.
            AlgorithmType.SETTINGS, AlgorithmType.VOICE_AGENT -> 0
        }
    }

    /** updateUIVisibilityで管理するView。可視性の初期値はすべてGONEにする。 */
    private fun managedAlgorithmViews(): List<View> = listOf(
        voiceAgentSetup,
        modeRadioGroup,
        imageView,
        cameraPreviewView,
        resultScrollView,
        classificationResultTextView,
        tokenizerInputLabel,
        tokenizerInputEditText,
        tokenizerOutputLabel,
        tokenizerOutputTextView,
        trackingResultTextView,
        transcriptTextView,
        multimodalImageView,
        llmInputBar,
        llmInputEditText,
        llmSendButton,
        llmOutputLabel,
        llmChatContainer,
        llmStatusTextView,
        llmEnvSpinner,
        llmMtpSwitch,
        llmGraphSwitchingSwitch,
        llmGraphSwitchingNoteTextView,
        speechGraphSwitchingSwitch,
        speechQuantizationRow,
        voiceQuantizationRow,
        settingsDebugLabel,
        settingsQnnFormatLabel,
        settingsQnnFormatRadioGroup,
        settingsQnnFormatNoteTextView,
        settingsDeleteQnnLabel,
        settingsSpeechQnnLabel,
        settingsSpeechQnnFilesTextView,
        settingsSpeechQnnDeleteButton,
        settingsLlmQnnLabel,
        settingsLlmQnnFilesTextView,
        settingsLlmQnnDeleteButton,
        toolUseThinkingSwitch,
        llmBenchmarkButton,
        almInputModeRadioGroup,
        almRecordButton,
        almInputNameTextView,
        almWaveformView,
        voiceInputEditText,
        voiceStatusTextView,
        voiceGenerateButton,
        voiceEnvSpinner,
        voiceResultTextView,
        speechLanguageLabel,
        speechLanguageSpinner,
        speechModeRadioGroup,
        diarizationCheckBox,
        liveModeCheckBox,
        speechRunButton,
        micRecordButton,
        speechEnvSpinner,
        waveformView,
        waveformInfoTextView,
        voiceWaveformView,
        voiceReplayButton,
        speakerProfileLabel,
        speakerProfileSpinner,
        speakerInputModeRadioGroup,
        speakerVerifyButton,
        speakerInputWavNameTextView,
        speakerRecordedActionButton,
        speakerRegisterButton,
        speakerReferencePlayButton,
        speakerWaveformView,
        speakerInputPlayButton,
        speakerStatusTextView,
        speakerResultTextView,
        voiceFilterInputWaveformLabel,
        voiceFilterPlayInputButton,
        voiceFilterOutputWaveformLabel,
        voiceFilterOutputWaveformView,
        voiceFilterPlayOutputButton,
    )

    /** アルゴリズムごとに表示するView集合。共通レイアウトは同じ集合を共有する。 */
    private fun visibleViewsByAlgorithm(isCameraMode: Boolean): Map<AlgorithmType, Set<View>> {
        val visionViews = mutableSetOf<View>(modeRadioGroup, imageView)
        if (isCameraMode) {
            visionViews.add(cameraPreviewView)
        }
        val classificationViews = visionViews + setOf<View>(
            resultScrollView,
            classificationResultTextView,
        )

        val tokenizeViews = setOf<View>(
            resultScrollView,
            tokenizerInputLabel,
            tokenizerInputEditText,
            tokenizerOutputLabel,
            tokenizerOutputTextView,
        )

        val isMicMode = speechModeRadioGroup.checkedRadioButtonId == R.id.micRadioButton
        val speechViews = mutableSetOf<View>(
            resultScrollView,
            classificationResultTextView,
            transcriptTextView,
            speechModeRadioGroup,
            diarizationCheckBox,
            speechEnvSpinner,
            speechQuantizationRow,
            speechGraphSwitchingSwitch,
        )
        if (isMicMode) {
            speechViews.addAll(
                listOf(
                    speechLanguageLabel,
                    speechLanguageSpinner,
                    liveModeCheckBox,
                    micRecordButton,
                    waveformView,
                    waveformInfoTextView,
                )
            )
        } else {
            speechViews.add(speechRunButton)
        }

        val llmViews = setOf<View>(
            resultScrollView,
            llmInputBar,
            llmInputEditText,
            llmSendButton,
            llmOutputLabel,
            llmChatContainer,
            llmStatusTextView,
            llmEnvSpinner,
            llmMtpSwitch,
            llmGraphSwitchingSwitch,
        )

        // PPS計測用の貼り付けボタンはテキストのLLM画面だけに表示する
        val textLlmViews = llmViews + setOf<View>(llmBenchmarkButton)

        val multimodalViews = llmViews.toMutableSet().apply {
            add(modeRadioGroup)
            add(multimodalImageView)
            if (isCameraMode) {
                add(cameraPreviewView)
            }
        }

        // 録音ボタンとファイル名の表示はupdateAlmInputVisibility()が入力ソースに応じて切り替える
        val almViews = llmViews.toMutableSet().apply {
            add(almInputModeRadioGroup)
            add(almInputNameTextView)
            add(almWaveformView)
            add(almRecordButton)
        }

        val voiceViews = mutableSetOf<View>(
            resultScrollView,
            voiceInputEditText,
            voiceStatusTextView,
            voiceGenerateButton,
            voiceEnvSpinner,
            voiceResultTextView,
            voiceWaveformView,
        )

        if (selectedVoiceModelType.supportsQuantization) voiceViews.add(voiceQuantizationRow)

        val speakerAudioViews = setOf<View>(
            resultScrollView,
            speakerProfileLabel,
            speakerProfileSpinner,
            speakerInputModeRadioGroup,
            speakerVerifyButton,
            speakerRegisterButton,
            speakerReferencePlayButton,
            speakerWaveformView,
            speakerStatusTextView,
            speakerResultTextView,
        )

        val speakerVerificationViews = speakerAudioViews + setOf<View>(
            speakerInputWavNameTextView,
            speakerRecordedActionButton,
            speakerInputPlayButton,
        )

        val voiceFilterViews = speakerAudioViews + setOf<View>(
            speakerRecordedActionButton,
            voiceFilterInputWaveformLabel,
            voiceFilterPlayInputButton,
            voiceFilterOutputWaveformLabel,
            voiceFilterOutputWaveformView,
            voiceFilterPlayOutputButton,
        )

        return mapOf(
            AlgorithmType.POSE_ESTIMATION to visionViews,
            AlgorithmType.OBJECT_DETECTION to visionViews,
            AlgorithmType.TRACKING to visionViews,
            AlgorithmType.TOKENIZE to tokenizeViews,
            AlgorithmType.CLASSIFICATION to classificationViews,
            AlgorithmType.BACKGROUND_REMOVAL to visionViews,
            AlgorithmType.SPEECH_TO_TEXT to speechViews,
            AlgorithmType.TEXT_TO_SPEECH to voiceViews,
            AlgorithmType.LLM to textLlmViews,
            AlgorithmType.MULTIMODAL_LLM to multimodalViews,
            AlgorithmType.ALM to almViews,
            AlgorithmType.TOOL_USE to llmViews + setOf<View>(toolUseThinkingSwitch),
            AlgorithmType.VOICE_AGENT to setOf(voiceAgentSetup),
            AlgorithmType.SPEAKER_VERIFICATION to speakerVerificationViews,
            AlgorithmType.VOICE_FILTER to voiceFilterViews,
            AlgorithmType.SETTINGS to setOf<View>(
                resultScrollView,
                settingsDebugLabel,
                settingsQnnFormatLabel,
                settingsQnnFormatRadioGroup,
                settingsQnnFormatNoteTextView,
                settingsDeleteQnnLabel,
                settingsSpeechQnnLabel,
                settingsSpeechQnnFilesTextView,
                settingsSpeechQnnDeleteButton,
                settingsLlmQnnLabel,
                settingsLlmQnnFilesTextView,
                settingsLlmQnnDeleteButton,
            ),
        )
    }

    private fun updateUIVisibility() {
        // 画面を切り替えたら、前の画面でスクロールを止めていても追随し直す
        followScrollToBottom = true
        val isCameraMode = modeRadioGroup.checkedRadioButtonId == R.id.cameraRadioButton
        val visibleViews = visibleViewsByAlgorithm(isCameraMode).getValue(currentAlgorithm)
        managedAlgorithmViews().forEach { view ->
            view.visibility = if (view in visibleViews) View.VISIBLE else View.GONE
        }
        updateLlmGraphSwitchingControls()

        // LLM/VLM/ALMはStatusにPrefill/Decodeの計測結果を出すため、Processing Timeは表示しない
        val isChatAlgorithm = currentAlgorithm == AlgorithmType.LLM ||
            currentAlgorithm == AlgorithmType.MULTIMODAL_LLM ||
            currentAlgorithm == AlgorithmType.ALM ||
            currentAlgorithm == AlgorithmType.TOOL_USE
        val isSettings = currentAlgorithm == AlgorithmType.SETTINGS
        val isVoiceAgent = currentAlgorithm == AlgorithmType.VOICE_AGENT
        processingTimeTextView.visibility = if (isChatAlgorithm || isSettings || isVoiceAgent) View.GONE else View.VISIBLE
        // Settingsは選ぶモデルがないため、モデル選択を隠す
        modelSpinner.visibility = if (isSettings || isVoiceAgent) View.GONE else View.VISIBLE

        // 表示切り替え時に必要なアルゴリズム固有の初期状態を設定する。
        when (currentAlgorithm) {
            AlgorithmType.SPEECH_TO_TEXT -> {
                classificationResultTextView.text = "Speech Result: --"
            }

            AlgorithmType.SETTINGS -> refreshQnnModelFileLists()

            AlgorithmType.LLM -> {
                llmInputEditText.setText("Hello!")
                llmChatContainer.removeAllViews()
                llmStatusTextView.text = "Status: Press Send to run"
                setLLMControlsEnabled(true)
            }

            AlgorithmType.MULTIMODAL_LLM -> {
                llmInputEditText.setText("What is in this image?")
                llmChatContainer.removeAllViews()
                llmStatusTextView.text = "Status: Press Send to run"
                setLLMControlsEnabled(true)
            }

            AlgorithmType.ALM -> {
                llmInputEditText.setText(ALM_DEFAULT_PROMPT)
                llmChatContainer.removeAllViews()
                llmStatusTextView.text = "Status: Press Send to run"
                setLLMControlsEnabled(true)
                updateAlmInputVisibility()
            }

            AlgorithmType.TOOL_USE -> {
                llmInputEditText.setText(AiliaToolUseSample.DEFAULT_PROMPT)
                llmChatContainer.removeAllViews()
                llmStatusTextView.text = "Status: Press Send to run"
                setLLMControlsEnabled(true)
            }

            AlgorithmType.TEXT_TO_SPEECH -> {
                voiceWaveformView.clear()
                voiceGenerateButton.isEnabled = true
                voiceResultTextView.text = ""
                voiceStatusTextView.text = "Status: Press Generate to synthesize"
            }

            AlgorithmType.SPEAKER_VERIFICATION -> {
                speakerStatusTextView.text = "Status: Ready"
                speakerResultTextView.text = "Distance: --"
                updateSpeakerInputVisibility()
            }

            AlgorithmType.VOICE_FILTER -> {
                speakerStatusTextView.text = "Status: Ready"
                speakerResultTextView.text = "Filter result: --"
                updateVoiceFilterInputVisibility()
            }

            else -> Unit
        }

        imageView.scaleType = if (isCameraMode) {
            ImageView.ScaleType.CENTER_CROP
        } else {
            ImageView.ScaleType.FIT_CENTER
        }

        cameraSpinner.visibility =
            if (modeRadioGroup.visibility == View.VISIBLE && isCameraMode) {
                View.VISIBLE
            } else {
                View.GONE
            }
        visionRunButton.visibility =
            if (needsVisionRunButton()) View.VISIBLE else View.GONE
    }

    /** AiliaLLMを共有する画面。 */
    private val LLM_ALGORITHMS = setOf(
        AlgorithmType.LLM,
        AlgorithmType.MULTIMODAL_LLM,
        AlgorithmType.ALM,
        AlgorithmType.TOOL_USE,
    )

    private fun switchAlgorithm(newAlgorithm: AlgorithmType) {
        if (isProcessing.get()) {
            Log.i(
                "AILIA_Main",
                "Processing active, queuing algorithm switch to ${newAlgorithm.name}"
            )
            pendingAlgorithmSwitch = newAlgorithm
            return
        }

        executeAlgorithmSwitch(newAlgorithm)
    }

    private fun executeAlgorithmSwitch(newAlgorithm: AlgorithmType) {
        voiceAgentController?.stop()
        // LLM系の画面どうしの切り替えでは、共有しているモデルを閉じずに使い回す
        releaseCurrentAlgorithm(keepSharedLLM = newAlgorithm in LLM_ALGORITHMS)
        currentAlgorithm = newAlgorithm
        isInitialized = false
        isDownloadingModel.set(false)
        resetRunState()
        // アルゴリズム切り替え時も、前モデルが描画した画像を残さない。
        resetVisionDisplayForModelChange()
        // アルゴリズム切り替え時に波形表示をリセット
        hideModelDownloadProgress()
        waveformView.clear()
        voiceWaveformView.clear()
        speakerWaveformView.clear()
        voiceFilterOutputWaveformView.clear()
        almWaveformView.clear()
        almAudioPath = null
        weSpeakerSample.stopPlayback()
        speakerPlayback = null
        voiceFilterSample.stopPlayback()
        voiceFilterPlayback = null
        latestVoiceFilterResult = null
        waveformInfoTextView.text = ""
        clearTranscript()
        updateModelSpinner()
        updateUIVisibility()

        // STT/TTSはImage/Cameraモードの選択状態に関わらずUIセットアップが必要
        // (processImageModeはImageモード時しか呼ばれないため、ここで登録する)
        when (newAlgorithm) {
            AlgorithmType.SPEECH_TO_TEXT -> {
                setupSpeechLanguageSpinner()
                setupSpeechModeRadioGroup()
                setupDiarizationCheckBox()
                setupLiveModeCheckBox()
                setupSpeechRunButton()
                setupMicRecordButton()
                // transcribeを呼ぶたびに処理時間表示を更新する
                speechSample.transcribeTimeListener = { timeMs ->
                    runOnUiThreadIfActive {
                        if (currentAlgorithm == AlgorithmType.SPEECH_TO_TEXT) {
                            processingTimeTextView.text = "Processing Time: $timeMs ms"
                        }
                    }
                }
            }
            AlgorithmType.TEXT_TO_SPEECH -> {
                setupVoiceGenerateButton()
                setupVoiceReplayButton()
                voiceInputEditText.setText(selectedVoiceModelType.defaultText)
            }
            AlgorithmType.LLM -> {
                setupLLMSendButton()
            }
            AlgorithmType.MULTIMODAL_LLM -> {
                setupMultimodalLLMSendButton()
            }
            AlgorithmType.ALM -> {
                setupALMControls()
            }
            AlgorithmType.TOOL_USE -> {
                setupToolUseSendButton()
            }
            AlgorithmType.VOICE_AGENT -> {
                stopCamera()
                if (voiceAgentController == null) {
                    voiceAgentController = VoiceAgentController(this, cameraExecutor,
                        requestMicrophone = {
                            ActivityCompat.requestPermissions(this,
                                arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_CODE_VOICE_AGENT_PERMISSION)
                        },
                        requestCamera = {
                            ActivityCompat.requestPermissions(this,
                                arrayOf(Manifest.permission.CAMERA), REQUEST_CODE_VOICE_AGENT_CAMERA_PERMISSION)
                        },
                        showSession = { active ->
                            rootScrollView.visibility = if (active) View.GONE else View.VISIBLE
                            findViewById<View>(R.id.voiceAgentSession).visibility = if (active) View.VISIBLE else View.GONE
                            if (active || currentAlgorithm == AlgorithmType.VOICE_AGENT) processingTimeTextView.visibility = View.GONE
                            ViewCompat.requestApplyInsets(findViewById(R.id.rootLayout))
                        })
                }
            }
            AlgorithmType.SPEAKER_VERIFICATION -> {
                setupSpeakerVerificationControls()
            }
            AlgorithmType.VOICE_FILTER -> {
                setupVoiceFilterControls()
            }
            else -> {}
        }

        if (modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton) {
            processImageMode()
        }
    }

    private fun releaseCurrentAlgorithm(includeSpeech: Boolean = true, keepSharedLLM: Boolean = false) {
        try {
            stopMicRecording(finalize = false)
            poseEstimatorSample.releasePoseEstimator()
            objectDetectionSample.releaseObjectDetection()
            classificationSample.releaseClassification()
            onnxObjectDetectionSample.releaseObjectDetection()
            onnxClassificationSample.releaseClassification()
            u2netSample.release()
            detrSample.release()
            deticSample.release()
            miniLMv2Sample.release()
            trackerSample.releaseTracker()
            if (includeSpeech) releaseSpeechModel()
            if (includeSpeech) weSpeakerSample.release()
            if (includeSpeech) voiceFilterSample.release()
            releaseVoiceModel()
            almRecorder.cancelRecording()
            releaseLLMModels()
            if (!keepSharedLLM) releaseSharedLLM()
        } catch (e: Exception) {
            Log.e("AILIA_Error", "Error releasing algorithms: ${e.message}")
        }
    }

    private fun switchToImageMode() {
        if (isProcessing.get()) {
            Log.i("AILIA_Main", "Processing active, queuing mode switch to Image")
            pendingModeSwitch = R.id.imageRadioButton
            return
        }

        executeModeSwitch(R.id.imageRadioButton)
    }

    private fun switchToCameraMode() {
        if (isProcessing.get()) {
            Log.i("AILIA_Main", "Processing active, queuing mode switch to Camera")
            pendingModeSwitch = R.id.cameraRadioButton
            return
        }

        executeModeSwitch(R.id.cameraRadioButton)
    }

    private fun executeModeSwitch(modeId: Int) {
        // モード切り替え時はRun押下からやり直す
        resetRunState()
        // VLMのカメラ映像の固定を解除し、Cameraに戻したときに更新を再開する
        vlmCameraFrameFrozen = false
        // VLMは最初の質問だけ画像を送るため、画像とカメラを切り替えたら会話をやり直す
        if (currentAlgorithm == AlgorithmType.MULTIMODAL_LLM) resetMultimodalChat(multimodalLLMSample)
        when (modeId) {
            R.id.imageRadioButton -> {
                updateUIVisibility()
                stopCamera()
                processImageMode()
            }

            R.id.cameraRadioButton -> {
                if (hasPermission(Manifest.permission.CAMERA)) {
                    updateUIVisibility()
                    imageView.setImageBitmap(null)
                    startCamera()
                } else {
                    Toast.makeText(this, "Camera permission required", Toast.LENGTH_SHORT).show()
                    ActivityCompat.requestPermissions(
                        this,
                        arrayOf(Manifest.permission.CAMERA),
                        REQUEST_CODE_CAMERA_PERMISSION,
                    )
                    modeRadioGroup.check(R.id.imageRadioButton)
                }
            }
        }
    }

    /**
     * モデルのダウンロード、初期化、進捗・結果表示を共通の非同期フローで実行する。
     * ダウンロード済みの場合も同じ経路で初期化し、成功後にonReadyをUIスレッドで呼ぶ。
     */
    private fun initializeDownloadedModelAsync(
        logName: String,
        download: (ModelDownloadListener) -> Boolean,
        initialize: () -> Boolean,
        onReady: () -> Unit = {
            if (modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton) {
                processImageMode()
            }
        }
    ) {
        val operationId = beginModelOperation() ?: return
        runOnUiThreadIfActive {
            if (isCurrentOperation(operationId)) {
                processingTimeTextView.text = "Processing Time: -- ms"
            }
        }
        Log.i("AILIA_Main", "$logName: submitting download/init task")

        cameraExecutor.execute {
            var initializationSucceeded = false
            try {
                val downloaded = download(object : ModelDownloadListener {
                    override fun onProgress(
                        fileName: String,
                        bytesDownloaded: Long,
                        totalBytes: Long
                    ) {
                        Log.d("AILIA_Main", "$logName: downloading $fileName")
                        if (!isCurrentOperation(operationId)) return
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            showModelDownloadProgress(fileName, bytesDownloaded, totalBytes)
                        }
                    }

                    override fun onComplete() = Unit

                    override fun onError(error: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            processingTimeTextView.text = "Download error: $error"
                            hideModelDownloadProgress()
                        }
                    }
                })
                Log.i("AILIA_Main", "$logName: download result=$downloaded")
                if (!downloaded) return@execute

                initializationSucceeded = initialize()
                Log.i("AILIA_Main", "$logName: initialization result=$initializationSucceeded")
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    isInitialized = initializationSucceeded
                    if (initializationSucceeded) {
                        processingTimeTextView.text = "Processing Time: -- ms"
                    } else {
                        processingTimeTextView.text = "Initialization failed"
                    }
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "$logName: download/init error", e)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    processingTimeTextView.text = "Error: ${e.message}"
                }
            } finally {
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    hideModelDownloadProgress()
                    finishModelOperation(operationId)
                    if (initializationSucceeded) onReady()
                }
            }
        }
    }

    private fun initializeAilia() {
        try {
            when (currentAlgorithm) {
                AlgorithmType.POSE_ESTIMATION -> {
                    initializeDownloadedModelAsync(
                        logName = "Lightweight Human Pose",
                        download = { poseEstimatorSample.downloadModel(it) },
                        initialize = { poseEstimatorSample.initializePoseEstimator(selectedEnvId) },
                    )
                    return
                }

                AlgorithmType.OBJECT_DETECTION -> {
                    if (selectedRuntime == "ONNX" && useDetic) {
                        initializeDownloadedModelAsync(
                            logName = "Detic",
                            download = { deticSample.downloadModel(it) },
                            initialize = { deticSample.initialize(selectedEnvId) }
                        )
                        return
                    } else if (selectedRuntime == "ONNX" && useDetr) {
                        initializeDownloadedModelAsync(
                            logName = "DETR",
                            download = { detrSample.downloadModel(it) },
                            initialize = { detrSample.initialize(selectedEnvId) }
                        )
                        return
                    } else if (selectedRuntime == "ONNX") {
                        initializeDownloadedModelAsync(
                            logName = "ONNX ObjDet",
                            download = { onnxObjectDetectionSample.downloadModel(it) },
                            initialize = {
                                onnxObjectDetectionSample.initializeObjectDetection(selectedEnvId)
                            }
                        )
                        return
                    } else {
                        initializeDownloadedModelAsync(
                            logName = "TFLite YOLOX-S",
                            download = { objectDetectionSample.downloadModel(it) },
                            initialize = {
                                objectDetectionSample.initializeFromFile(env = selectedEnvId)
                            },
                        )
                        return
                    }
                }

                AlgorithmType.CLASSIFICATION -> {
                    if (selectedRuntime == "ONNX") {
                        initializeDownloadedModelAsync(
                            logName = "ONNX Classification",
                            download = { onnxClassificationSample.downloadModel(it) },
                            initialize = {
                                onnxClassificationSample.initializeClassification(selectedEnvId)
                            }
                        )
                        return
                    } else {
                        initializeDownloadedModelAsync(
                            logName = "TFLite ${classificationSample.modelType.displayName}",
                            download = { classificationSample.downloadModel(it) },
                            initialize = {
                                classificationSample.initializeFromFile(env = selectedEnvId)
                            },
                        )
                        return
                    }
                }

                AlgorithmType.TOKENIZE -> {
                    initializeDownloadedModelAsync(
                        logName = "MiniLMv2",
                        download = { miniLMv2Sample.downloadModel(it) },
                        initialize = { miniLMv2Sample.initialize(selectedEnvId) },
                        onReady = { processImageMode() }
                    )
                    return
                }

                AlgorithmType.TRACKING -> {
                    if (selectedRuntime == "ONNX") {
                        initializeDownloadedModelAsync(
                            logName = "ONNX Tracking",
                            download = { onnxObjectDetectionSample.downloadModel(it) },
                            initialize = {
                                val detectorSuccess =
                                    onnxObjectDetectionSample.initializeObjectDetection(selectedEnvId)
                                detectorSuccess && trackerSample.initializeTracker()
                            }
                        )
                        return
                    } else {
                        initializeDownloadedModelAsync(
                            logName = "TFLite Tracking",
                            download = { objectDetectionSample.downloadModel(it) },
                            initialize = {
                                val detectorSuccess =
                                    objectDetectionSample.initializeFromFile(env = selectedEnvId)
                                detectorSuccess && trackerSample.initializeTracker()
                            },
                        )
                        return
                    }
                }

                AlgorithmType.BACKGROUND_REMOVAL -> {
                    initializeDownloadedModelAsync(
                        logName = "U2Net",
                        download = { u2netSample.downloadModel(it) },
                        initialize = { u2netSample.initialize(selectedEnvId) }
                    )
                    return
                }

                AlgorithmType.SPEECH_TO_TEXT -> {
                    // モデルダウンロードはRun/Record押下時(ensureSpeechReady)まで遅延する
                    return
                }

                AlgorithmType.SPEAKER_VERIFICATION -> {
                    // モデルダウンロードはVerify/Register押下時まで遅延する
                    return
                }

                AlgorithmType.VOICE_FILTER -> {
                    // モデルダウンロードはFilter/Register押下時まで遅延する
                    return
                }

                AlgorithmType.SETTINGS, AlgorithmType.VOICE_AGENT -> {
                    // 設定画面は読み込むモデルがない
                    return
                }

                AlgorithmType.TEXT_TO_SPEECH -> {
                    // モデルダウンロードはGenerate押下時(setupVoiceGenerateButton)まで遅延する
                    return
                }

                AlgorithmType.LLM, AlgorithmType.MULTIMODAL_LLM, AlgorithmType.ALM,
                AlgorithmType.TOOL_USE -> {
                    // モデルダウンロードはSend押下時(initialize*Async)まで遅延する
                    return
                }
            }
        } catch (e: Exception) {
            Log.e(
                "AILIA_Error",
                "Error initializing algorithm ${currentAlgorithm.name}: ${e.message}"
            )
        }
    }

    /** チャット吹き出しの最大幅(画面幅の75%)。 */
    private fun chatBubbleMaxWidth(): Int = (resources.displayMetrics.widthPixels * 0.75f).toInt()

    /** チャット吹き出しを追加する(ユーザー右寄せ/AI左寄せ) */
    private fun addChatBubble(message: String, isUser: Boolean): TextView {
        val bubble = TextView(this)
        bubble.text = message
        bubble.setTextColor(Color.BLACK)
        bubble.textSize = 14f
        bubble.setBackgroundResource(if (isUser) R.drawable.chat_bubble_user else R.drawable.chat_bubble_assistant)
        val pad = (10 * resources.displayMetrics.density).toInt()
        bubble.setPadding(pad, pad, pad, pad)
        bubble.maxWidth = chatBubbleMaxWidth()
        val params = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.WRAP_CONTENT,
            LinearLayout.LayoutParams.WRAP_CONTENT
        )
        val margin = (4 * resources.displayMetrics.density).toInt()
        params.setMargins(margin, margin, margin, margin)
        params.gravity = if (isUser) android.view.Gravity.END else android.view.Gravity.START
        llmChatContainer.addView(bubble, params)
        scrollResultToBottom()
        return bubble
    }

    /**
     * 一番下まで自動でスクロールするか。生成中にユーザーが上へスクロールしたら止め、
     * 一番下まで戻したら再開する。送信時と画面切り替え時は再び追随させる。
     */
    private var followScrollToBottom = true

    /** 自動スクロールの追随をやめる「一番下」からの距離。 */
    private val followScrollThresholdPx by lazy { (32 * resources.displayMetrics.density).toInt() }

    /** 一番下へのスクロールを次の描画前に予約済みか。トークンごとに予約が積み重ならないようにする。 */
    private var scrollToBottomPending = false

    /** 追随中なら一番下までスクロールする。 */
    private fun scrollResultToBottom() {
        if (!followScrollToBottom || scrollToBottomPending) return
        scrollToBottomPending = true
        // 追加したテキストのレイアウトが終わってから移動しないと、一番下に届かず
        // ユーザーが上へスクロールしたと誤判定するため、描画の直前に移動する
        rootScrollView.viewTreeObserver.addOnPreDrawListener(object : android.view.ViewTreeObserver.OnPreDrawListener {
            override fun onPreDraw(): Boolean {
                rootScrollView.viewTreeObserver.removeOnPreDrawListener(this)
                scrollToBottomPending = false
                if (!followScrollToBottom) return true
                // fullScrollはスムーズスクロールになり、途中の位置をユーザー操作と区別できないため一度に移動する
                val content = rootScrollView.getChildAt(0) ?: return true
                val bottom = content.bottom + rootScrollView.paddingBottom - rootScrollView.height
                rootScrollView.scrollTo(0, bottom.coerceAtLeast(0))
                return true
            }
        })
        rootScrollView.invalidate()
    }

    /** 追随を再開して一番下までスクロールする。送信時など、新しい出力を見せたいときに使う。 */
    private fun startFollowingScroll() {
        followScrollToBottom = true
        scrollResultToBottom()
    }

    /**
     * スクロール位置が変わったら、一番下付近にいるかで追随の有無を決める。
     * トークンの追加では位置が変わらず、自動スクロールは一番下へ一度に移動するため、
     * 一番下から離れるのはユーザーが上へスクロールしたときだけになる。
     */
    private fun setupFollowScroll() {
        rootScrollView.viewTreeObserver.addOnScrollChangedListener {
            val content = rootScrollView.getChildAt(0) ?: return@addOnScrollChangedListener
            val distanceToBottom = content.bottom + rootScrollView.paddingBottom -
                (rootScrollView.scrollY + rootScrollView.height)
            followScrollToBottom = distanceToBottom <= followScrollThresholdPx
        }
    }

    /** モデルダウンロードの進捗を画面下部の共通ProgressBarへ表示する。 */
    private fun showModelDownloadProgress(
        fileName: String? = null,
        bytesDownloaded: Long = 0,
        totalBytes: Long = 0,
    ) {
        // 進捗は画面下部にあり、VLMなどでは画面外に隠れるため、表示を始めたときだけ一番下までスクロールする
        val startedShowing = modelDownloadProgressBar.visibility != View.VISIBLE
        modelDownloadProgressTextView.text =
            formatDownloadProgress(fileName, bytesDownloaded, totalBytes)
        modelDownloadProgressTextView.visibility = View.VISIBLE
        modelDownloadProgressBar.visibility = View.VISIBLE
        if (startedShowing) scrollResultToBottom()
        if (totalBytes > 0) {
            modelDownloadProgressBar.isIndeterminate = false
            modelDownloadProgressBar.progress =
                ((bytesDownloaded * 100 / totalBytes).coerceIn(0, 100)).toInt()
        } else {
            modelDownloadProgressBar.isIndeterminate = true
        }
    }

    private fun hideModelDownloadProgress() {
        modelDownloadProgressTextView.text = ""
        modelDownloadProgressTextView.visibility = View.GONE
        modelDownloadProgressBar.visibility = View.GONE
        modelDownloadProgressBar.isIndeterminate = false
        modelDownloadProgressBar.progress = 0
    }

    /** Prevents model/environment changes while a native model is being initialized or used. */
    private fun beginModelOperation(): Long? {
        if (!isDownloadingModel.compareAndSet(false, true)) return null
        val operationId = operationGeneration.incrementAndGet()
        if (android.os.Looper.myLooper() == android.os.Looper.getMainLooper()) {
            setModelOperationControlsEnabled(false)
        } else {
            runOnUiThreadIfActive {
                if (isCurrentOperation(operationId)) setModelOperationControlsEnabled(false)
            }
        }
        return operationId
    }

    private fun isCurrentOperation(operationId: Long): Boolean =
        !activityDestroyed.get() && operationGeneration.get() == operationId

    private fun finishModelOperation(operationId: Long) {
        if (!isCurrentOperation(operationId)) return
        isDownloadingModel.set(false)
        setModelOperationControlsEnabled(true)
    }

    /**
     * LLM / VLM / ALM画面のSendと2048 tokボタンの有効・無効をまとめて切り替える。
     * ダウンロード中や生成中に再度押されると、モデルの再初期化や会話履歴の破壊が起きるため、
     * モデル操作の開始から終了までは押せないようにする。
     */
    private fun setLLMControlsEnabled(enabled: Boolean) {
        // 生成中はStopとして押せる必要があるため、Sendボタンだけは無効化しない
        llmSendButton.isEnabled = enabled || llmGenerating
        llmBenchmarkButton.isEnabled = enabled
    }

    /** 生成中はSendボタンをStopボタンに切り替える。 */
    private fun setLLMGenerating(generating: Boolean) {
        llmGenerating = generating
        if (!generating) llmStopRequested = false
        llmSendButton.setIconResource(
            if (generating) R.drawable.ic_stop else R.drawable.ic_send
        )
        llmSendButton.contentDescription = if (generating) "Stop" else "Send"
        llmSendButton.isEnabled = generating || !isDownloadingModel.get()
    }

    /** Stopボタンで生成中の推論を止める。 */
    private fun stopLLMGeneration() {
        llmStopRequested = true
        llmSendButton.isEnabled = false
        llmStatusTextView.text = "Status: Stopping..."
        when (currentAlgorithm) {
            AlgorithmType.LLM -> llmSample.cancelGeneration()
            AlgorithmType.MULTIMODAL_LLM -> multimodalLLMSample.cancelGeneration()
            AlgorithmType.ALM -> almSample.cancelGeneration()
            AlgorithmType.TOOL_USE -> toolUseSample.cancelGeneration()
            else -> {}
        }
    }

    /**
     * VLM / ALMの会話履歴とチャット表示をリセットする。
     * メディアは会話の最初の質問だけで送るため、次の質問で新しい入力を送り直す。
     */
    private fun resetMultimodalChat(sample: AiliaMultimodalLLMSample) {
        sample.clearHistory()
        llmChatContainer.removeAllViews()
        llmStatusTextView.text = "Status: Press Send to run"
    }

    /**
     * VLMのカメラ映像をチャット開始時のフレームで止める。
     * カメラを止めるとプレビューは最後のフレームのまま残り、Image/Cameraの切り替えでstartCameraし直す。
     */
    private fun freezeVlmCameraFrame() {
        vlmCameraFrameFrozen = true
        stopCamera()
    }

    /** VLM / ALMの完了時のステータス。MTPの有無とTTFT / TPSを表示する。 */
    private fun multimodalCompleteStatus(sample: AiliaMultimodalLLMSample): String {
        val mtp = if (sample.isMtpActive) " (MTP)" else ""
        val performance = sample.lastPerformance ?: return "Status: Complete$mtp"
        return "Status: Complete$mtp - ${performance.summary()}"
    }

    /** Stopで止めた場合はエラーではなく停止として表示する。 */
    private fun llmErrorStatus(error: String): String =
        if (llmStopRequested) "Status: Stopped" else "Status: Error - $error"

    private fun setModelOperationControlsEnabled(enabled: Boolean) {
        // ALMは録音中もSendを押せないようにする
        setLLMControlsEnabled(enabled && !almRecorder.isRecording)
        // 生成中にバックエンドや入力ソースを変えるとモデルを解放してしまうため止める
        llmEnvSpinner.isEnabled = enabled
        llmMtpSwitch.isEnabled = enabled
        llmGraphSwitchingSwitch.isEnabled = enabled && LlmNpu.isQnn(selectedLLMBackend)
        speechGraphSwitchingSwitch.isEnabled = enabled && isSpeechGraphSwitchingAvailable()
        toolUseThinkingSwitch.isEnabled = enabled
        almRecordButton.isEnabled = enabled
        almInputModeRadioGroup.isEnabled = enabled
        for (index in 0 until almInputModeRadioGroup.childCount) {
            almInputModeRadioGroup.getChildAt(index).isEnabled = enabled
        }
        algorithmSpinner.isEnabled = enabled
        modelSpinner.isEnabled = enabled
        envSpinner.isEnabled = enabled
        voiceEnvSpinner.isEnabled = enabled
        speechEnvSpinner.isEnabled = enabled
        speechQuantizationSpinner.isEnabled = enabled
        voiceQuantizationSpinner.isEnabled = enabled
        modeRadioGroup.isEnabled = enabled
        for (index in 0 until modeRadioGroup.childCount) {
            modeRadioGroup.getChildAt(index).isEnabled = enabled
        }
        speechModeRadioGroup.isEnabled = enabled
        speechLanguageSpinner.isEnabled = enabled
        diarizationCheckBox.isEnabled = enabled
        liveModeCheckBox.isEnabled = enabled
        visionRunButton.isEnabled = enabled
        speakerProfileSpinner.isEnabled = enabled
        speakerInputModeRadioGroup.isEnabled = enabled
        for (index in 0 until speakerInputModeRadioGroup.childCount) {
            speakerInputModeRadioGroup.getChildAt(index).isEnabled = enabled
        }
        speakerVerifyButton.isEnabled = enabled
        speakerRecordedActionButton.isEnabled = enabled && when (currentAlgorithm) {
            AlgorithmType.SPEAKER_VERIFICATION ->
                speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerMicRadioButton &&
                    lastSpeakerMicAudio != null
            AlgorithmType.VOICE_FILTER ->
                speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerMicRadioButton &&
                    lastVoiceFilterMicAudio != null
            else -> false
        }
        speakerRegisterButton.isEnabled = enabled
        when (currentAlgorithm) {
            AlgorithmType.SPEAKER_VERIFICATION -> updateSpeakerPlaybackButtons(enabled)
            AlgorithmType.VOICE_FILTER -> updateVoiceFilterPlaybackButtons(enabled)
            else -> Unit
        }
    }

    private fun runOnUiThreadIfActive(action: () -> Unit) {
        if (activityDestroyed.get()) return
        runOnUiThread {
            if (!activityDestroyed.get()) action()
        }
    }

    private fun setupLLMSendButton() {
        setupLLMBenchmarkButton()
        llmSendButton.setOnClickListener {
            if (llmGenerating) {
                stopLLMGeneration()
                return@setOnClickListener
            }
            val userInput = llmInputEditText.text.toString().trim()
            if (userInput.isEmpty()) {
                llmStatusTextView.text = "Status: Please enter a message"
                return@setOnClickListener
            }
            performLLMChat(userInput)
        }
    }

    /**
     * Prefill(PPS)計測用に、ailia.aiのアイリア紹介文から作った評価テキストを入力欄へ貼り付ける。
     * モデルが初期化済みならモデルのトークナイザで正確に2048トークンへ合わせる。
     */
    private fun setupLLMBenchmarkButton() {
        llmBenchmarkButton.setOnClickListener {
            setLLMControlsEnabled(false)
            llmStatusTextView.text = "Status: Building benchmark prompt..."
            cameraExecutor.execute {
                val result = try {
                    llmSample.buildBenchmarkPrompt(
                        this@MainActivity,
                        BenchmarkPrompt.DEFAULT_TARGET_TOKENS,
                    )
                } catch (e: Exception) {
                    Log.e("AILIA_Main", "Failed to build benchmark prompt", e)
                    null
                }
                runOnUiThreadIfActive {
                    setLLMGenerating(false)
                    setLLMControlsEnabled(true)
                    if (result == null) {
                        llmStatusTextView.text = "Status: Failed to build benchmark prompt"
                        return@runOnUiThreadIfActive
                    }
                    // 会話履歴が残っているとPrefillの対象が評価テキストだけでなくなるため、
                    // 計測条件をそろえるために履歴と吹き出しをクリアする
                    llmSample.clearHistory()
                    llmChatContainer.removeAllViews()
                    llmInputEditText.setText(result.text)
                    val accuracy = if (result.exact) "tokens" else "tokens (estimated)"
                    llmStatusTextView.text =
                        "Status: Pasted ${result.tokens} $accuracy (history cleared). " +
                            "Press Send to measure prefill"
                }
            }
        }
    }

    private fun performLLMChat(userInput: String) {
        val operationId = beginModelOperation() ?: return
        val needsInitialization = !isInitialized
        val modelType = selectedLLMModelType
        val backend = selectedLLMBackend
        val mtpEnabled = llmMtpSwitch.isChecked
        val graphSwitching = llmGraphSwitchingSwitch.isChecked
        setLLMControlsEnabled(false)
        processingTimeTextView.text = "Processing Time: -- ms"
        llmStatusTextView.text = if (needsInitialization) "Status: Initializing..." else "Status: Generating..."
        // チャット風表示: 履歴は消さず、ユーザー発言とAI応答の吹き出しを追加する
        addChatBubble(userInput, isUser = true)
        val assistantBubble = addChatBubble("", isUser = false)
        // Statusは吹き出しの下にあるため、送信直後にも一番下までスクロールして見えるようにする
        startFollowingScroll()
        llmInputEditText.setText("")

        cameraExecutor.execute {
            try {
                val initialized = if (needsInitialization) {
                    llmSample.modelType = modelType
                    llmSample.backend = backend
                    llmSample.mtpEnabled = mtpEnabled
                    llmSample.qnnGraphSwitching = graphSwitching
                    llmSample.initialize(this@MainActivity, object : ModelDownloader.DownloadListener {
                        override fun onProgress(bytesDownloaded: Long, totalBytes: Long) {
                            if (!isCurrentOperation(operationId)) return
                            runOnUiThreadIfActive {
                                if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                // 本体とMTPのAssistantを順にダウンロードするため、現在のファイル名を表示する
                                showModelDownloadProgress(
                                    llmSample.downloadingFileName ?: llmSample.modelFileName(),
                                    bytesDownloaded,
                                    totalBytes,
                                )
                            }
                        }

                        override fun onComplete(file: File) = Unit

                        override fun onError(error: String) {
                            runOnUiThreadIfActive {
                                if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                llmStatusTextView.text = "Status: Download error - $error"
                            }
                        }
                    })
                } else {
                    true
                }

                if (!initialized || !isCurrentOperation(operationId)) {
                    runOnUiThreadIfActive {
                        if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                        isInitialized = false
                        setLLMGenerating(false)
                        llmStatusTextView.text = llmInitFailedStatus(llmSample.downloadError)
                        hideModelDownloadProgress()
                        setLLMControlsEnabled(true)
                        finishModelOperation(operationId)
                    }
                    return@execute
                }

                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    llmStatusTextView.text = "Status: Generating..."
                    setLLMGenerating(true)
                }
                val processingTime = llmSample.chat(userInput, object : AiliaLLMSample.LLMListener {
                    override fun onToken(token: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            assistantBubble.append(token)
                            scrollResultToBottom()
                        }
                    }

                    override fun onComplete(fullResponse: String) = Unit

                    override fun onError(error: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            llmStatusTextView.text = llmErrorStatus(error)
                        }
                    }
                })
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    isInitialized = true
                    setLLMGenerating(false)
                    setLLMControlsEnabled(true)
                    hideModelDownloadProgress()
                    if (processingTime >= 0) {
                        val performance = llmSample.lastPerformance
                        llmStatusTextView.text = if (performance != null) {
                            "Status: Complete${if (llmSample.isMtpActive) " (MTP)" else ""} - ${performance.summary()}"
                        } else {
                            "Status: Complete"
                        }
                        processingTimeTextView.text = "Processing Time: ${processingTime}ms"
                    }
                    finishModelOperation(operationId)
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "LLM request failed", e)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    setLLMGenerating(false)
                    setLLMControlsEnabled(true)
                    hideModelDownloadProgress()
                    llmStatusTextView.text = llmErrorStatus(e.message ?: "unknown")
                    finishModelOperation(operationId)
                }
            }
        }
    }

    private fun setupToolUseSendButton() {
        llmSendButton.setOnClickListener {
            if (llmGenerating) {
                stopLLMGeneration()
                return@setOnClickListener
            }
            val userInput = llmInputEditText.text.toString().trim()
            if (userInput.isEmpty()) {
                llmStatusTextView.text = "Status: Please enter a message"
                return@setOnClickListener
            }
            performToolUseChat(userInput)
        }
    }

    /**
     * Tool Useのチャット。ツール呼び出しはLLMの応答とは別の吹き出しで表示し、
     * ツール実行後の再生成は新しいassistantの吹き出しに流す。
     */
    private fun performToolUseChat(userInput: String) {
        val operationId = beginModelOperation() ?: return
        val needsInitialization = !isInitialized
        val backend = selectedLLMBackend
        val modelType = selectedGemma4ModelType
        val mtpEnabled = llmMtpSwitch.isChecked
        val graphSwitching = llmGraphSwitchingSwitch.isChecked
        val thinking = toolUseThinkingSwitch.isChecked
        val generatingStatus = "Status: Generating... (Thinking: ${if (thinking) "ON" else "OFF"})"
        setLLMControlsEnabled(false)
        llmStatusTextView.text = if (needsInitialization) "Status: Initializing..." else generatingStatus
        addChatBubble(userInput, isUser = true)
        // UIスレッドからのみ参照する。ツール実行後のターンでは新しい吹き出しに差し替える。
        var assistantBubble = addChatBubble("", isUser = false)
        startFollowingScroll()
        llmInputEditText.setText("")

        cameraExecutor.execute {
            try {
                val initialized = if (needsInitialization) {
                    toolUseSample.backend = backend
                    toolUseSample.modelType = modelType
                    toolUseSample.mtpEnabled = mtpEnabled
                    toolUseSample.qnnGraphSwitching = graphSwitching
                    toolUseSample.initialize(this@MainActivity, object : ModelDownloader.DownloadListener {
                        override fun onProgress(bytesDownloaded: Long, totalBytes: Long) {
                            if (!isCurrentOperation(operationId)) return
                            runOnUiThreadIfActive {
                                if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                showModelDownloadProgress(
                                    toolUseSample.downloadingFileName ?: toolUseSample.modelFileName(),
                                    bytesDownloaded,
                                    totalBytes,
                                )
                            }
                        }

                        override fun onComplete(file: File) = Unit

                        override fun onError(error: String) {
                            runOnUiThreadIfActive {
                                if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                llmStatusTextView.text = "Status: Download error - $error"
                            }
                        }
                    })
                } else {
                    true
                }

                if (!initialized || !isCurrentOperation(operationId)) {
                    runOnUiThreadIfActive {
                        if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                        isInitialized = false
                        setLLMGenerating(false)
                        llmStatusTextView.text = llmInitFailedStatus(toolUseSample.downloadError)
                        hideModelDownloadProgress()
                        setLLMControlsEnabled(true)
                        finishModelOperation(operationId)
                    }
                    return@execute
                }

                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    hideModelDownloadProgress()
                    llmStatusTextView.text = generatingStatus
                    setLLMGenerating(true)
                }
                var turnCount = 0
                val processingTime = toolUseSample.chat(userInput, thinking, object : AiliaToolUseSample.ToolUseListener {
                    override fun onDownloadProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) = Unit

                    override fun onStatus(status: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            llmStatusTextView.text = "Status: $status"
                        }
                    }

                    override fun onTurnStart() {
                        val firstTurn = turnCount++ == 0
                        if (firstTurn) return
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            llmStatusTextView.text = generatingStatus
                            assistantBubble = addChatBubble("", isUser = false)
                            scrollResultToBottom()
                        }
                    }

                    override fun onToken(token: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            assistantBubble.append(token)
                            scrollResultToBottom()
                        }
                    }

                    override fun onTurnComplete(content: String, reasoning: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            // 生のプレビューには制御トークンやツール呼び出し構文が含まれるため、
                            // SDKが解析した推論過程と本文に置き換える
                            val text = listOf(
                                reasoning.trim().takeIf { it.isNotEmpty() }?.let { "\uD83D\uDCAD $it" },
                                content.trim().takeIf { it.isNotEmpty() },
                            ).filterNotNull().joinToString("\n\n")
                            if (text.isEmpty()) {
                                // ツール呼び出しだけのターンは、次のツール吹き出しで表示する
                                llmChatContainer.removeView(assistantBubble)
                            } else {
                                assistantBubble.text = text
                            }
                            scrollResultToBottom()
                        }
                    }

                    override fun onToolCall(name: String, arguments: String, result: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            addChatBubble("\uD83D\uDD27 $name($arguments)\n\u2192 $result", isUser = false)
                            scrollResultToBottom()
                        }
                    }

                    override fun onComplete(fullResponse: String) = Unit

                    override fun onError(error: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            llmStatusTextView.text = llmErrorStatus(error)
                        }
                    }
                })
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    isInitialized = true
                    setLLMGenerating(false)
                    setLLMControlsEnabled(true)
                    hideModelDownloadProgress()
                    if (processingTime >= 0) {
                        llmStatusTextView.text =
                            "Status: Complete (${processingTime} ms) - ${toolUseSample.airConditionerStatus()}"
                    }
                    scrollResultToBottom()
                    finishModelOperation(operationId)
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "Tool use request failed", e)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    setLLMGenerating(false)
                    setLLMControlsEnabled(true)
                    hideModelDownloadProgress()
                    llmStatusTextView.text = llmErrorStatus(e.message ?: "unknown")
                    finishModelOperation(operationId)
                }
            }
        }
    }

    private fun setupMultimodalLLMSendButton() {
        llmSendButton.setOnClickListener {
            if (llmGenerating) {
                stopLLMGeneration()
                return@setOnClickListener
            }
            val userInput = llmInputEditText.text.toString().trim()
            if (userInput.isEmpty()) {
                llmStatusTextView.text = "Status: Please enter a question about the image"
                return@setOnClickListener
            }
            performMultimodalChat(userInput)
        }
    }

    private fun performMultimodalChat(userInput: String) {
            val operationId = beginModelOperation() ?: return
            val needsInitialization = !isInitialized
            val backend = selectedLLMBackend
            val modelType = selectedGemma4ModelType
            val mtpEnabled = llmMtpSwitch.isChecked
            val graphSwitching = llmGraphSwitchingSwitch.isChecked
            setLLMControlsEnabled(false)
            processingTimeTextView.text = "Processing Time: -- ms"
            llmStatusTextView.text = if (needsInitialization) "Status: Initializing..." else "Status: Generating..."
            // チャット風表示: 履歴は消さず、ユーザー発言とAI応答の吹き出しを追加する
            addChatBubble(userInput, isUser = true)
            val assistantBubble = addChatBubble("", isUser = false)
        // Statusは吹き出しの下にあるため、送信直後にも一番下までスクロールして見えるようにする
        startFollowingScroll()
            llmInputEditText.setText("")

            val isCameraMode = modeRadioGroup.checkedRadioButtonId == R.id.cameraRadioButton
            // チャットを始めたときのカメラ映像で確定し、以降はImage/Cameraを切り替えるまで更新しない
            if (isCameraMode && !vlmCameraFrameFrozen && latestCameraBitmap != null) {
                freezeVlmCameraFrame()
            }
            val cameraFrame = if (isCameraMode) latestCameraBitmap?.copy(Bitmap.Config.ARGB_8888, false) else null

            cameraExecutor.execute {
                try {
                    val imagePath = cameraFrame?.let { bitmap ->
                        try {
                            val file = File(cacheDir, "camera_frame.png")
                            FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
                            file.absolutePath
                        } finally {
                            bitmap.recycle()
                        }
                    }
                    val listener = object : AiliaMultimodalLLMSample.MultimodalLLMListener {
                        override fun onDownloadProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) {
                            if (!isCurrentOperation(operationId)) return
                            runOnUiThreadIfActive {
                                if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                showModelDownloadProgress(fileName, bytesDownloaded, totalBytes)
                            }
                        }

                        override fun onStatus(status: String) {
                            runOnUiThreadIfActive {
                                if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                llmStatusTextView.text = "Status: $status"
                            }
                        }

                        override fun onToken(token: String) {
                            runOnUiThreadIfActive {
                                if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                assistantBubble.append(token)
                                scrollResultToBottom()
                            }
                        }

                        override fun onComplete(fullResponse: String) = Unit

                        override fun onError(error: String) {
                            runOnUiThreadIfActive {
                                if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                llmStatusTextView.text = llmErrorStatus(error)
                            }
                        }
                    }

                    val initialized = if (needsInitialization) {
                        multimodalLLMSample.backend = backend
                        multimodalLLMSample.modelType = modelType
                        multimodalLLMSample.mtpEnabled = mtpEnabled
                        multimodalLLMSample.qnnGraphSwitching = graphSwitching
                        multimodalLLMSample.initialize(this@MainActivity, listener)
                    } else {
                        true
                    }
                    if (!initialized || !isCurrentOperation(operationId)) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            isInitialized = false
                            llmStatusTextView.text = llmInitFailedStatus(multimodalLLMSample.downloadError)
                            setLLMGenerating(false)
                            setLLMControlsEnabled(true)
                            hideModelDownloadProgress()
                            finishModelOperation(operationId)
                        }
                        return@execute
                    }

                    runOnUiThreadIfActive {
                        if (isCurrentOperation(operationId)) setLLMGenerating(true)
                    }
                    val processingTime = multimodalLLMSample.chatWithImage(imagePath, userInput, listener)
                    runOnUiThreadIfActive {
                        if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                        isInitialized = true
                        setLLMGenerating(false)
                        setLLMControlsEnabled(true)
                        hideModelDownloadProgress()
                        if (processingTime >= 0) {
                            llmStatusTextView.text = multimodalCompleteStatus(multimodalLLMSample)
                            processingTimeTextView.text = "Processing Time: ${processingTime}ms"
                        }
                        if (needsInitialization) loadSampleImageForMultimodal()
                        finishModelOperation(operationId)
                    }
                } catch (e: Exception) {
                    Log.e("AILIA_Main", "Multimodal LLM request failed", e)
                    cameraFrame?.takeUnless(Bitmap::isRecycled)?.recycle()
                    runOnUiThreadIfActive {
                        if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                        setLLMGenerating(false)
                        setLLMControlsEnabled(true)
                        hideModelDownloadProgress()
                        llmStatusTextView.text = llmErrorStatus(e.message ?: "unknown")
                        finishModelOperation(operationId)
                    }
                }
            }
    }

    /** ALM(音声入力)の入力ソース切り替えと録音ボタンを設定する。 */
    private fun setupALMControls() {
        llmSendButton.setOnClickListener {
            if (llmGenerating) {
                stopLLMGeneration()
                return@setOnClickListener
            }
            val userInput = llmInputEditText.text.toString().trim()
            if (userInput.isEmpty()) {
                llmStatusTextView.text = "Status: Please enter a prompt about the audio"
                return@setOnClickListener
            }
            performALMChat(userInput)
        }

        almInputModeRadioGroup.setOnCheckedChangeListener { _, _ ->
            if (almRecorder.isRecording) almRecorder.cancelRecording()
            almAudioPath = null
            almWaveformView.clear()
            // ALMは最初の質問だけ音声を送るため、WavとMicを切り替えたら会話をやり直す
            resetMultimodalChat(almSample)
            updateAlmInputVisibility()
        }

        almRecordButton.setOnClickListener {
            if (almRecorder.isRecording) {
                almRecorder.stopRecording()
            } else {
                startAlmRecording()
            }
        }

        updateAlmInputVisibility()
    }

    /** 入力ソース(Wav/Mic)に応じて録音ボタンと波形表示を切り替える。 */
    private fun updateAlmInputVisibility() {
        if (currentAlgorithm != AlgorithmType.ALM) return
        val wavMode = almInputModeRadioGroup.checkedRadioButtonId == R.id.almWavRadioButton
        almRecordButton.visibility = if (wavMode) View.GONE else View.VISIBLE
        almRecordButton.text = if (almRecorder.isRecording) "Stop" else "Record"
        setLLMControlsEnabled(!almRecorder.isRecording && !isDownloadingModel.get())

        if (wavMode) {
            // Wav入力は同梱のサンプル音声を使う
            val samplePath = almAudioPath ?: prepareAlmSampleAudio()
            almAudioPath = samplePath
            almInputNameTextView.text = if (samplePath != null) "Input: demo.wav" else "Input: --"
            if (samplePath != null) showAlmWaveform(samplePath)
        } else {
            almInputNameTextView.text = when {
                almRecorder.isRecording -> "Recording... (max ${WavRecorder.MAX_RECORDING_SECONDS}s)"
                almAudioPath != null -> "Input: recorded audio"
                else -> "Press Record to capture audio"
            }
        }
    }

    /** 同梱のdemo.wavをキャッシュへ書き出し、AiliaLLMに渡せるパスを返す。 */
    private fun prepareAlmSampleAudio(): String? = try {
        val file = File(cacheDir, ALM_SAMPLE_AUDIO_FILE)
        if (!file.isFile || file.length() <= 0) {
            resources.openRawResource(R.raw.demo).use { input ->
                FileOutputStream(file).use { output -> input.copyTo(output) }
            }
        }
        file.absolutePath
    } catch (e: Exception) {
        Log.e("AILIA_Main", "Failed to prepare ALM sample audio", e)
        null
    }

    private fun showAlmWaveform(path: String) {
        try {
            val wav = FileInputStream(File(path)).use { AudioUtil().loadRawAudio(it) }
            almWaveformView.showAudio(wav.audioData, wav.channels)
        } catch (e: Exception) {
            Log.e("AILIA_Main", "Failed to show ALM waveform: ${e.message}")
            almWaveformView.clear()
        }
    }

    private fun startAlmRecording() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingAudioAction = PendingAudioAction.ALM
            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                REQUEST_CODE_AUDIO_PERMISSION,
            )
            return
        }
        pendingAudioAction = null
        almAudioPath = null
        almWaveformView.clear()

        val started = almRecorder.startRecording(
            File(cacheDir, ALM_RECORDED_AUDIO_FILE),
            object : WavRecorder.RecordingListener {
                override fun onWaveform(chunk: FloatArray, sampleRate: Int) {
                    val blocks = WaveformView.peakBlocks(chunk, chunk.size, sampleRate)
                    runOnUiThreadIfActive { almWaveformView.push(blocks) }
                }

                override fun onCompleted(file: File, audio: FloatArray, sampleRate: Int) {
                    runOnUiThreadIfActive {
                        almAudioPath = file.absolutePath
                        almWaveformView.showAudio(audio)
                        updateAlmInputVisibility()
                        // 新しい録音は次の質問で送り直すため、会話をやり直す
                        resetMultimodalChat(almSample)
                    }
                }

                override fun onError(error: String) {
                    runOnUiThreadIfActive {
                        llmStatusTextView.text = "Status: Recording error - $error"
                        updateAlmInputVisibility()
                    }
                }
            },
        )
        if (started) {
            llmStatusTextView.text = "Status: Recording..."
        }
        updateAlmInputVisibility()
    }

    private fun performALMChat(userInput: String) {
        val audioPath = almAudioPath
        if (audioPath == null) {
            llmStatusTextView.text = "Status: No audio input. Press Record first."
            return
        }
        val operationId = beginModelOperation() ?: return
        val needsInitialization = !isInitialized
        val backend = selectedLLMBackend
        val modelType = selectedGemma4ModelType
        val mtpEnabled = llmMtpSwitch.isChecked
        val graphSwitching = llmGraphSwitchingSwitch.isChecked
        setLLMControlsEnabled(false)
        processingTimeTextView.text = "Processing Time: -- ms"
        llmStatusTextView.text = if (needsInitialization) "Status: Initializing..." else "Status: Generating..."
        addChatBubble(userInput, isUser = true)
        val assistantBubble = addChatBubble("", isUser = false)
        // Statusは吹き出しの下にあるため、送信直後にも一番下までスクロールして見えるようにする
        startFollowingScroll()
        llmInputEditText.setText("")

        cameraExecutor.execute {
            try {
                val listener = object : AiliaMultimodalLLMSample.MultimodalLLMListener {
                    override fun onDownloadProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) {
                        if (!isCurrentOperation(operationId)) return
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            showModelDownloadProgress(fileName, bytesDownloaded, totalBytes)
                        }
                    }

                    override fun onStatus(status: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            llmStatusTextView.text = "Status: $status"
                        }
                    }

                    override fun onToken(token: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            assistantBubble.append(token)
                            scrollResultToBottom()
                        }
                    }

                    override fun onComplete(fullResponse: String) = Unit

                    override fun onError(error: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            llmStatusTextView.text = llmErrorStatus(error)
                        }
                    }
                }

                val initialized = if (needsInitialization) {
                    almSample.backend = backend
                    almSample.modelType = modelType
                    almSample.mtpEnabled = mtpEnabled
                    almSample.qnnGraphSwitching = graphSwitching
                    almSample.initialize(this@MainActivity, listener)
                } else {
                    true
                }
                if (!initialized || !isCurrentOperation(operationId)) {
                    runOnUiThreadIfActive {
                        if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                        isInitialized = false
                        setLLMGenerating(false)
                        llmStatusTextView.text = llmInitFailedStatus(almSample.downloadError)
                        setLLMControlsEnabled(true)
                        hideModelDownloadProgress()
                        finishModelOperation(operationId)
                    }
                    return@execute
                }

                runOnUiThreadIfActive {
                    if (isCurrentOperation(operationId)) setLLMGenerating(true)
                }
                val processingTime = almSample.chatWithMedia(audioPath, userInput, listener)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    isInitialized = true
                    setLLMGenerating(false)
                    setLLMControlsEnabled(true)
                    hideModelDownloadProgress()
                    if (processingTime >= 0) {
                        llmStatusTextView.text = multimodalCompleteStatus(almSample)
                        processingTimeTextView.text = "Processing Time: ${processingTime}ms"
                    }
                    finishModelOperation(operationId)
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "ALM request failed", e)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    setLLMGenerating(false)
                    setLLMControlsEnabled(true)
                    hideModelDownloadProgress()
                    llmStatusTextView.text = llmErrorStatus(e.message ?: "unknown")
                    finishModelOperation(operationId)
                }
            }
        }
    }

    private fun loadSampleImageForMultimodal() {
        val isImageMode = modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton
        if (!isImageMode) return  // Camera mode: don't load sample image
        val imagePath = multimodalLLMSample.getSampleMediaPath()
        if (imagePath != null) {
            val bitmap = android.graphics.BitmapFactory.decodeFile(imagePath)
            if (bitmap != null) {
                multimodalImageView.setImageBitmap(bitmap)
            }
        }
    }

    private fun setupVoiceReplayButton() {
        voiceReplayButton.setOnClickListener {
            val audio = voiceSample.lastAudioData ?: return@setOnClickListener
            voiceSample.playAudio(audio, voiceSample.lastAudioChannels, voiceSample.lastAudioSampleRate)
            voiceWaveformView.startPlayback(audio, voiceSample.lastAudioChannels, voiceSample.lastAudioSampleRate)
        }
    }

    private fun setupVoiceGenerateButton() {
        voiceGenerateButton.setOnClickListener {
            val inputText = voiceInputEditText.text.toString().trim()
            if (inputText.isEmpty()) {
                voiceStatusTextView.text = "Status: Please enter text to speak"
                return@setOnClickListener
            }
            val operationId = beginModelOperation() ?: return@setOnClickListener
            val needsInitialization = !isInitialized
            val modelType = selectedVoiceModelType
            val quantization = voiceQuantizationSpinner.quantizationMode
            val envId = selectedEnvId
            val npuModel = if (selectedVoiceUseNpu) VoiceNpuModel.of(modelType) else null
            voiceGenerateButton.isEnabled = false
            voiceResultTextView.text = ""
            voiceWaveformView.clear()
            voiceStatusTextView.text =
                if (needsInitialization) "Status: Initializing..." else "Status: Generating..."
            processingTimeTextView.text = "Processing Time: -- ms"

            cameraExecutor.execute {
                try {
                    // モデルダウンロード+初期化はGenerate押下時に行う
                    val initialized = if (needsInitialization) {
                        voiceSample.modelType = modelType
                        voiceSample.quantizationMode = quantization
                        voiceSample.npuModel = npuModel
                        voiceSample.initializeVoice(envId = envId, listener = object : ModelDownloadListener {
                            override fun onProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) {
                                if (!isCurrentOperation(operationId)) return
                                runOnUiThreadIfActive {
                                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                    showModelDownloadProgress(fileName, bytesDownloaded, totalBytes)
                                }
                            }

                            override fun onComplete() = Unit

                            override fun onError(error: String) {
                                runOnUiThreadIfActive {
                                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                                    voiceStatusTextView.text = "Status: Error - $error"
                                }
                            }
                        }) && run {
                            // 参照音声は初期化直後に一度だけ設定し、以降のGenerateで再利用する
                            val refAudio = AudioUtil().loadRawAudio(resources.openRawResource(R.raw.reference_audio_girl))
                            voiceSample.setReferenceAudio(
                                refAudio.audioData,
                                refAudio.channels,
                                refAudio.sampleRate,
                                "水をマレーシアから買わなくてはならない。",
                                "ja",
                            )
                        }
                    } else {
                        true
                    }
                    if (!initialized || !isCurrentOperation(operationId)) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            isInitialized = false
                            voiceGenerateButton.isEnabled = true
                            voiceStatusTextView.text = "Status: Initialization failed"
                            hideModelDownloadProgress()
                            finishModelOperation(operationId)
                        }
                        return@execute
                    }
                    runOnUiThreadIfActive {
                        if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                        voiceStatusTextView.text = "Status: Generating..."
                        hideModelDownloadProgress()
                    }

                    // 入力テキストの日英を判定してG2Pの言語を切り替える
                    val textLang = AiliaVoiceSample.detectLanguage(inputText)
                    val inferenceTime = voiceSample.synthesizeText(inputText, textLang)
                    runOnUiThreadIfActive {
                        if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                        isInitialized = true
                        voiceGenerateButton.isEnabled = true
                        if (inferenceTime >= 0) {
                            voiceStatusTextView.text = "Status: Complete"
                            voiceResultTextView.text = "${modelType.displayName} Generated"
                            val firstAudioTime = voiceSample.lastFirstAudioTimeMs
                            processingTimeTextView.text = if (firstAudioTime >= 0) {
                                // ストリーミングは生成しながら再生するので、最初の音声までの時間も表示する
                                "Processing Time: ${inferenceTime}ms (First audio: ${firstAudioTime}ms)"
                            } else {
                                "Processing Time: ${inferenceTime}ms"
                            }
                            scrollResultToBottom()
                        } else {
                            voiceStatusTextView.text = "Status: Generation failed"
                        }
                        // 合成音声の波形を再生位置に追従して表示する
                        voiceSample.lastAudioData?.let { audio ->
                            if (voiceSample.lastFirstAudioTimeMs >= 0) {
                                // ストリーミングは生成中に再生が始まっているので、波形のみを表示する
                                voiceWaveformView.showAudio(audio, voiceSample.lastAudioChannels)
                            } else {
                                voiceWaveformView.startPlayback(audio, voiceSample.lastAudioChannels, voiceSample.lastAudioSampleRate)
                            }
                            voiceReplayButton.visibility = View.VISIBLE
                        }
                        finishModelOperation(operationId)
                    }
                } catch (e: Exception) {
                    Log.e("AILIA_Main", "Voice request failed", e)
                    runOnUiThreadIfActive {
                        if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                        voiceGenerateButton.isEnabled = true
                        hideModelDownloadProgress()
                        voiceStatusTextView.text = "Status: Error - ${e.message}"
                        finishModelOperation(operationId)
                    }
                }
            }
        }
    }

    private fun setupSpeechLanguageSpinner() {
        val languages = arrayOf("ja", "en", "auto")
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, languages)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        speechLanguageSpinner.adapter = adapter

        val currentIndex = languages.indexOf(selectedSpeechLanguage)
        if (currentIndex >= 0) {
            speechLanguageSpinner.setSelection(currentIndex)
        }

        speechLanguageSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                val newLanguage = languages[position]
                if (newLanguage != selectedSpeechLanguage) {
                    selectedSpeechLanguage = newLanguage
                    speechSample.language = newLanguage
                    // 言語変更のため要再初期化(ダウンロードはRun/Record押下時)
                    if (currentAlgorithm == AlgorithmType.SPEECH_TO_TEXT) {
                        stopMicRecording(finalize = false)
                        releaseSpeechModel()
                        isInitialized = false
                        isDownloadingModel.set(false)
                        clearTranscript()
                        classificationResultTextView.text = "Speech Result: --"
                    }
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    private fun setupSpeechModeRadioGroup() {
        speechModeRadioGroup.setOnCheckedChangeListener { _, checkedId ->
            when (checkedId) {
                R.id.wavRadioButton -> {
                    speechRunButton.visibility = View.VISIBLE
                    micRecordButton.visibility = View.GONE
                    waveformView.visibility = View.GONE
                    waveformInfoTextView.visibility = View.GONE
                    liveModeCheckBox.visibility = View.GONE
                    speechLanguageLabel.visibility = View.GONE
                    speechLanguageSpinner.visibility = View.GONE
                    stopMicRecording(finalize = false)
                    // liveモード設定が変わるため要再初期化(ダウンロードはRun押下時)
                    releaseSpeechModel()
                    isInitialized = false
                    isDownloadingModel.set(false)
                    clearTranscript()
                    classificationResultTextView.text = "Speech Result: --"
                }
                R.id.micRadioButton -> {
                    speechRunButton.visibility = View.GONE
                    micRecordButton.visibility = View.VISIBLE
                    waveformView.visibility = View.VISIBLE
                    waveformView.clear()
                    waveformInfoTextView.visibility = View.VISIBLE
                    waveformInfoTextView.text = ""
                    liveModeCheckBox.visibility = View.VISIBLE
                    speechLanguageLabel.visibility = View.VISIBLE
                    speechLanguageSpinner.visibility = View.VISIBLE
                    // liveモード設定が変わるため要再初期化(ダウンロードはRecord押下時)
                    releaseSpeechModel()
                    isInitialized = false
                    isDownloadingModel.set(false)
                    clearTranscript()
                    classificationResultTextView.text = "Speech Result: (tap Record)"
                }
            }
        }
    }

    private fun setupDiarizationCheckBox() {
        diarizationCheckBox.setOnCheckedChangeListener { _, _ ->
            resetSpeechForOptionChange()
        }
    }

    private fun setupLiveModeCheckBox() {
        liveModeCheckBox.setOnCheckedChangeListener { _, _ ->
            resetSpeechForOptionChange()
        }
    }

    /** 音声認識オプション変更後、次回のRun/Recordで設定を反映する。 */
    private fun resetSpeechForOptionChange() {
        stopMicRecording(finalize = false)
        releaseSpeechModel()
        isInitialized = false
        isDownloadingModel.set(false)
        clearTranscript()
        classificationResultTextView.text = "Speech Result: --"
    }

    /** 議事録風トランスクリプトに行を追記して表示を更新する(UIスレッドで呼ぶこと) */
    private fun appendTranscriptLines(lines: List<String>) {
        if (lines.isEmpty()) return
        speechTranscript.addAll(lines)
        updateTranscriptDisplay()
    }

    /** 確定済み行の末尾にIntermediate結果を一時表示する。次の結果で同じ行を置き換える。 */
    private fun showIntermediateTranscript(text: String) {
        speechIntermediateText = text.trim().takeIf { it.isNotEmpty() }
        updateTranscriptDisplay()
    }

    private fun updateTranscriptDisplay() {
        val displayLines = speechTranscript.toMutableList()
        speechIntermediateText?.let { displayLines.add("$it...") }
        transcriptTextView.text = displayLines.joinToString("\n")
        scrollResultToBottom()
    }

    private fun clearTranscript() {
        speechTranscript.clear()
        speechIntermediateText = null
        transcriptTextView.text = ""
    }

    private fun setupSpeakerVerificationControls() {
        speakerProfileLabel.text = "Reference speaker:"
        speakerRegisterButton.text = "Add Speaker"
        speakerResultTextView.text = "Distance: --"
        speakerProfileSpinner.onItemSelectedListener = null
        refreshSpeakerProfiles()
        speakerProfileSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                stopSpeakerPlayback(status = null)
                updateSpeakerPlaybackButtons()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {
                stopSpeakerPlayback(status = null)
                updateSpeakerPlaybackButtons()
            }
        }
        speakerInputModeRadioGroup.setOnCheckedChangeListener { _, _ ->
            stopSpeakerPlayback(status = null)
            if (weSpeakerSample.isRecording) {
                weSpeakerSample.cancelRecording()
                resetSpeakerRecordingUi()
            }
            updateSpeakerInputVisibility()
        }
        speakerVerifyButton.setOnClickListener {
            if (weSpeakerSample.isRecording) {
                if (speakerRecordingPurpose == SpeakerRecordingPurpose.VERIFY) {
                    speakerStatusTextView.text = "Status: Finishing recording..."
                    speakerVerifyButton.isEnabled = false
                    weSpeakerSample.stopRecording()
                }
                return@setOnClickListener
            }
            if (isDownloadingModel.get()) return@setOnClickListener
            if (speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerMicRadioButton) {
                ensureWeSpeakerReady { startSpeakerRecording(SpeakerRecordingPurpose.VERIFY) }
            } else {
                ensureWeSpeakerReady { verifySelectedSpeakerWav() }
            }
        }
        speakerRecordedActionButton.setOnClickListener {
            if (weSpeakerSample.isRecording || isDownloadingModel.get()) {
                return@setOnClickListener
            }
            val audio = lastSpeakerMicAudio
            if (audio == null) {
                speakerStatusTextView.text = "Status: Record microphone audio first"
                updateSpeakerInputVisibility()
                return@setOnClickListener
            }
            ensureWeSpeakerReady {
                speakerWaveformView.showAudio(audio)
                performSpeakerVerification(audio, 1, lastSpeakerMicSampleRate)
            }
        }
        speakerRegisterButton.setOnClickListener {
            if (weSpeakerSample.isRecording) {
                if (speakerRecordingPurpose == SpeakerRecordingPurpose.ENROLL) {
                    speakerStatusTextView.text = "Status: Separating speech with Silero VAD v6..."
                    speakerRegisterButton.isEnabled = false
                    weSpeakerSample.stopRecording()
                }
                return@setOnClickListener
            }
            if (isDownloadingModel.get()) return@setOnClickListener
            ensureWeSpeakerReady { startSpeakerRecording(SpeakerRecordingPurpose.ENROLL) }
        }
        speakerReferencePlayButton.setOnClickListener {
            if (speakerPlayback == SpeakerPlayback.REFERENCE) {
                stopSpeakerPlayback("Status: Playback stopped")
            } else {
                startSpeakerPlayback(SpeakerPlayback.REFERENCE)
            }
        }
        speakerInputPlayButton.setOnClickListener {
            if (speakerPlayback == SpeakerPlayback.INPUT) {
                stopSpeakerPlayback("Status: Playback stopped")
            } else {
                startSpeakerPlayback(SpeakerPlayback.INPUT)
            }
        }
        updateSpeakerInputVisibility()
    }

    private fun refreshSpeakerProfiles(selectProfileId: String? = null) {
        val customProfiles = speakerProfileStore.list()
        speakerReferences = listOf(
            SpeakerReference(
                name = "ailia-models 00001_spk1 (preset)",
                embedding = presetSpeakerEmbeddings[R.raw.wespeaker_00001_spk1],
                presetRawResource = R.raw.wespeaker_00001_spk1,
            ),
            SpeakerReference(
                name = "ailia-models 00003_spk2 (preset)",
                embedding = presetSpeakerEmbeddings[R.raw.wespeaker_00003_spk2],
                presetRawResource = R.raw.wespeaker_00003_spk2,
            ),
        ) + customProfiles.map { profile ->
            SpeakerReference(
                name = profile.name,
                embedding = profile.embedding,
                profileId = profile.id,
            )
        }
        val adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            speakerReferences.map { it.name }.toTypedArray(),
        )
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        speakerProfileSpinner.adapter = adapter
        if (selectProfileId != null) {
            val selectedProfile = speakerReferences.indexOfFirst { it.profileId == selectProfileId }
            if (selectedProfile >= 0) speakerProfileSpinner.setSelection(selectedProfile)
        }
    }

    private fun updateSpeakerInputVisibility() {
        if (currentAlgorithm != AlgorithmType.SPEAKER_VERIFICATION) return
        val wavMode = speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerWavRadioButton
        if (!weSpeakerSample.isRecording) {
            speakerVerifyButton.text = if (wavMode) "Verify Wav" else "Record"
        }
        speakerInputWavNameTextView.visibility = if (wavMode) View.VISIBLE else View.GONE
        val canVerifyRecorded =
            !wavMode && lastSpeakerMicAudio != null && !weSpeakerSample.isRecording
        speakerRecordedActionButton.visibility = if (wavMode) View.GONE else View.VISIBLE
        speakerRecordedActionButton.text = "Verify"
        speakerRecordedActionButton.isEnabled = canVerifyRecorded && !isDownloadingModel.get()
        updateSpeakerPlaybackButtons()
    }

    private fun startSpeakerPlayback(playback: SpeakerPlayback) {
        stopSpeakerPlayback(status = null, restoreWaveform = false)
        val reference = speakerReferences.getOrNull(speakerProfileSpinner.selectedItemPosition)
        val audio = try {
            when (playback) {
                SpeakerPlayback.REFERENCE -> loadReferenceAudio(
                    checkNotNull(reference) { "Select a reference speaker" },
                    speakerProfileStore,
                )
                SpeakerPlayback.INPUT -> loadSpeakerInputAudio()
            }
        } catch (e: Exception) {
            speakerStatusTextView.text = "Status: ${e.message}"
            updateSpeakerPlaybackButtons()
            return
        }

        if (playback == SpeakerPlayback.INPUT) {
            speakerWaveformView.startPlayback(audio.audioData, audio.channels, audio.sampleRate)
        }
        speakerPlayback = playback
        updateSpeakerPlaybackButtons()
        speakerStatusTextView.text = when (playback) {
            SpeakerPlayback.REFERENCE -> "Status: Playing reference speaker"
            SpeakerPlayback.INPUT -> if (
                speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerWavRadioButton
            ) {
                "Status: Playing default WAV"
            } else {
                "Status: Playing recorded voice"
            }
        }
        try {
            weSpeakerSample.playAudio(audio.audioData, audio.sampleRate) {
                runOnUiThreadIfActive {
                    if (speakerPlayback == playback) {
                        stopSpeakerPlayback("Status: Playback complete")
                    }
                }
            }
        } catch (e: Exception) {
            stopSpeakerPlayback("Status: Playback error - ${e.message}")
        }
    }

    private fun stopSpeakerPlayback(
        status: String?,
        restoreWaveform: Boolean = true,
    ) {
        weSpeakerSample.stopPlayback()
        speakerWaveformView.stopPlayback()
        speakerPlayback = null
        if (restoreWaveform) {
            runCatching { loadSpeakerInputAudio() }.getOrNull()?.let { audio ->
                speakerWaveformView.showAudio(audio.audioData, audio.channels)
            }
        }
        updateSpeakerPlaybackButtons()
        if (status != null && currentAlgorithm == AlgorithmType.SPEAKER_VERIFICATION) {
            speakerStatusTextView.text = status
        }
    }

    private fun updateSpeakerPlaybackButtons(controlsEnabled: Boolean = !isDownloadingModel.get()) {
        val hasReference =
            speakerReferences.getOrNull(speakerProfileSpinner.selectedItemPosition) != null
        val hasInput =
            speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerWavRadioButton ||
                lastSpeakerMicAudio != null
        when (speakerPlayback) {
            SpeakerPlayback.REFERENCE -> {
                speakerReferencePlayButton.text = "Stop"
                speakerReferencePlayButton.isEnabled = true
                speakerInputPlayButton.text = "Play"
                speakerInputPlayButton.isEnabled = false
            }
            SpeakerPlayback.INPUT -> {
                speakerReferencePlayButton.text = "Play"
                speakerReferencePlayButton.isEnabled = false
                speakerInputPlayButton.text = "Stop"
                speakerInputPlayButton.isEnabled = true
            }
            null -> {
                speakerReferencePlayButton.text = "Play"
                speakerReferencePlayButton.isEnabled = controlsEnabled && hasReference
                speakerInputPlayButton.text = "Play"
                speakerInputPlayButton.isEnabled = controlsEnabled && hasInput
            }
        }
    }

    private fun loadSpeakerInputAudio(): AudioUtil.WavFileData {
        return if (speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerWavRadioButton) {
            AudioUtil().loadRawAudio(resources.openRawResource(R.raw.wespeaker_00024_spk1))
        } else {
            AudioUtil.WavFileData(
                sampleRate = lastSpeakerMicSampleRate,
                channels = 1,
                audioData = checkNotNull(lastSpeakerMicAudio) {
                    "Record microphone audio first"
                },
            )
        }
    }

    private fun ensureWeSpeakerReady(onReady: () -> Unit) {
        if (isInitialized) {
            onReady()
            return
        }
        val operationId = beginModelOperation() ?: return
        val envId = selectedEnvId
        speakerStatusTextView.text = "Status: Preparing WeSpeaker and Silero VAD v6..."
        processingTimeTextView.text = "Processing Time: -- ms"
        speechExecutor.execute {
            try {
                val downloaded = weSpeakerSample.downloadModel(object : ModelDownloadListener {
                    override fun onProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) {
                        runOnUiThreadIfActive {
                            if (isCurrentOperation(operationId)) {
                                showModelDownloadProgress(fileName, bytesDownloaded, totalBytes)
                            }
                        }
                    }

                    override fun onComplete() = Unit

                    override fun onError(error: String) {
                        runOnUiThreadIfActive {
                            if (isCurrentOperation(operationId)) speakerStatusTextView.text = "Status: $error"
                        }
                    }
                })
                val success = downloaded && weSpeakerSample.initialize(envId)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    isInitialized = success
                    hideModelDownloadProgress()
                    finishModelOperation(operationId)
                    if (success) {
                        speakerStatusTextView.text = "Status: Ready"
                        onReady()
                    } else {
                        speakerStatusTextView.text = "Status: Initialization failed"
                    }
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "WeSpeaker download/init failed", e)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    hideModelDownloadProgress()
                    finishModelOperation(operationId)
                    speakerStatusTextView.text = "Status: Error - ${e.message}"
                }
            }
        }
    }

    private fun verifySelectedSpeakerWav() {
        val audio = try {
            loadSpeakerInputAudio()
        } catch (e: Exception) {
            speakerStatusTextView.text = "Status: WAV error - ${e.message}"
            return
        }
        speakerWaveformView.showAudio(audio.audioData, audio.channels)
        performSpeakerVerification(audio.audioData, audio.channels, audio.sampleRate)
    }

    private fun performSpeakerVerification(audio: FloatArray, channels: Int, sampleRate: Int) {
        stopSpeakerPlayback(status = null)
        val reference = speakerReferences.getOrNull(speakerProfileSpinner.selectedItemPosition)
        if (reference == null) {
            speakerStatusTextView.text = "Status: Select a reference speaker"
            return
        }
        val operationId = beginModelOperation() ?: return
        speakerStatusTextView.text = "Status: Separating speech and comparing..."
        speakerResultTextView.text = "Distance: --"
        speechExecutor.execute {
            try {
                val referenceEmbedding = reference.embedding ?: loadPresetSpeakerEmbedding(reference)
                val result = weSpeakerSample.verify(referenceEmbedding, audio, channels, sampleRate)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    val verdict = if (result.metrics.isMatch) "MATCH" else "DIFFERENT"
                    speakerResultTextView.text = String.format(
                        Locale.ROOT,
                        "Distance: %.4f\nCosine similarity: %.4f\nNormalized similarity: %.1f%%\nSpeech: %.2f s\nResult: %s",
                        result.metrics.cosineDistance,
                        result.metrics.cosineSimilarity,
                        result.metrics.normalizedSimilarity * 100f,
                        result.speechDurationMs / 1000f,
                        verdict,
                    )
                    processingTimeTextView.text = "Processing Time: ${result.processingTimeMs} ms"
                    speakerStatusTextView.text = "Status: Complete"
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "Speaker verification failed", e)
                runOnUiThreadIfActive {
                    if (isCurrentOperation(operationId)) {
                        speakerStatusTextView.text = "Status: Error - ${e.message}"
                    }
                }
            } finally {
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    finishModelOperation(operationId)
                    updateSpeakerInputVisibility()
                }
            }
        }
    }

    private fun loadPresetSpeakerEmbedding(reference: SpeakerReference): FloatArray {
        val resource = reference.presetRawResource ?: error("Reference embedding is missing")
        presetSpeakerEmbeddings[resource]?.let { return it }
        val wav = AudioUtil().loadRawAudio(resources.openRawResource(resource))
        val embedding = weSpeakerSample.extractEmbedding(wav.audioData, wav.channels, wav.sampleRate).embedding
        presetSpeakerEmbeddings[resource] = embedding
        return embedding
    }

    private fun startSpeakerRecording(purpose: SpeakerRecordingPurpose) {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingAudioAction = when (purpose) {
                SpeakerRecordingPurpose.VERIFY -> PendingAudioAction.SPEAKER_VERIFY
                SpeakerRecordingPurpose.ENROLL -> PendingAudioAction.SPEAKER_ENROLL
            }
            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                REQUEST_CODE_AUDIO_PERMISSION,
            )
            return
        }
        pendingAudioAction = null
        speakerRecordingPurpose = purpose
        stopSpeakerPlayback(status = null, restoreWaveform = false)
        if (purpose == SpeakerRecordingPurpose.VERIFY) {
            lastSpeakerMicAudio = null
            speakerResultTextView.text = "Distance: --"
        }
        speakerWaveformView.clear()
        val started = weSpeakerSample.startRecording(object : AiliaWeSpeakerSample.RecordingListener {
            override fun onWaveform(samples: FloatArray, sampleRate: Int) {
                val blocks = WaveformView.peakBlocks(samples, samples.size, sampleRate)
                runOnUiThreadIfActive { speakerWaveformView.push(blocks) }
            }

            override fun onCompleted(audio: FloatArray, sampleRate: Int) {
                when (purpose) {
                    SpeakerRecordingPurpose.VERIFY -> runOnUiThreadIfActive {
                        lastSpeakerMicAudio = audio.copyOf()
                        lastSpeakerMicSampleRate = sampleRate
                        speakerWaveformView.showAudio(audio)
                        resetSpeakerRecordingUi()
                        speakerStatusTextView.text = "Status: Recording complete. Press Verify"
                    }
                    SpeakerRecordingPurpose.ENROLL -> {
                        runOnUiThreadIfActive {
                            val name = "My Voice ${speakerProfileStore.list().size + 1}"
                            resetSpeakerRecordingUi()
                            performSpeakerEnrollment(name, audio, sampleRate)
                        }
                    }
                }
            }

            override fun onError(error: String) {
                runOnUiThreadIfActive {
                    resetSpeakerRecordingUi()
                    speakerStatusTextView.text = "Status: Recording error - $error"
                }
            }
        })
        if (started) {
            // Keep only the active Stop button enabled so a model/environment switch
            // cannot release native objects while AudioRecord is still producing data.
            setModelOperationControlsEnabled(false)
            speakerRecordedActionButton.visibility = View.VISIBLE
            speakerRecordedActionButton.isEnabled = false
            speakerStatusTextView.text = "Status: Recording (press Stop when finished)"
            if (purpose == SpeakerRecordingPurpose.VERIFY) {
                speakerVerifyButton.isEnabled = true
                speakerVerifyButton.text = "Stop"
            } else {
                speakerRegisterButton.isEnabled = true
                speakerRegisterButton.text = "Stop"
            }
        } else {
            resetSpeakerRecordingUi()
        }
    }

    private fun performSpeakerEnrollment(name: String, audio: FloatArray, sampleRate: Int) {
        val operationId = beginModelOperation() ?: return
        speakerStatusTextView.text = "Status: Separating speech and enrolling..."
        speechExecutor.execute {
            try {
                val result = weSpeakerSample.extractEmbedding(audio, 1, sampleRate)
                val profile = speakerProfileStore.add(name, result.embedding, audio, sampleRate)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    refreshSpeakerProfiles(profile.id)
                    speakerStatusTextView.text = "Status: Registered ${profile.name}"
                    speakerResultTextView.text = String.format(
                        Locale.ROOT,
                        "Registered: %s\nSpeech: %.2f s",
                        profile.name,
                        result.speechDurationMs / 1000f,
                    )
                    processingTimeTextView.text = "Processing Time: ${result.processingTimeMs} ms"
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "Speaker enrollment failed", e)
                runOnUiThreadIfActive {
                    if (isCurrentOperation(operationId)) {
                        speakerStatusTextView.text = "Status: Error - ${e.message}"
                    }
                }
            } finally {
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    finishModelOperation(operationId)
                    updateSpeakerInputVisibility()
                }
            }
        }
    }

    private fun resetSpeakerRecordingUi() {
        speakerRecordingPurpose = null
        if (!isDownloadingModel.get()) setModelOperationControlsEnabled(true)
        speakerRegisterButton.text = "Add Speaker"
        updateSpeakerInputVisibility()
    }

    private fun setupVoiceFilterControls() {
        speakerProfileLabel.text = "Reference speaker:"
        speakerRegisterButton.text = "Add Speaker"
        refreshVoiceFilterProfiles()
        clearVoiceFilterResult()

        speakerProfileSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                clearVoiceFilterResult()
                if (speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerMicRadioButton) {
                    lastVoiceFilterMicAudio?.let { speakerWaveformView.showAudio(it) }
                }
                val referenceName = voiceFilterReferences.getOrNull(position)?.name
                speakerStatusTextView.text = if (referenceName != null) {
                    "Status: Reference changed to $referenceName"
                } else {
                    "Status: Select a reference speaker"
                }
                updateVoiceFilterInputVisibility()
            }

            override fun onNothingSelected(parent: AdapterView<*>?) = Unit
        }

        speakerInputModeRadioGroup.setOnCheckedChangeListener { _, _ ->
            if (voiceFilterSample.isRecording) {
                voiceFilterSample.cancelRecording()
                resetVoiceFilterRecordingUi()
            }
            clearVoiceFilterResult()
            val micMode =
                speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerMicRadioButton
            if (micMode) {
                lastVoiceFilterMicAudio?.let { speakerWaveformView.showAudio(it) }
                speakerStatusTextView.text = if (lastVoiceFilterMicAudio != null) {
                    "Status: Previous Mic audio is ready"
                } else {
                    "Status: Ready to record"
                }
            } else {
                speakerStatusTextView.text = "Status: Ready to filter the default WAV"
            }
            updateVoiceFilterInputVisibility()
        }
        speakerVerifyButton.setOnClickListener {
            if (voiceFilterSample.isRecording) {
                if (voiceFilterRecordingPurpose == VoiceFilterRecordingPurpose.FILTER) {
                    speakerStatusTextView.text = "Status: Finishing recording..."
                    speakerVerifyButton.isEnabled = false
                    voiceFilterSample.stopRecording()
                }
                return@setOnClickListener
            }
            if (isDownloadingModel.get()) return@setOnClickListener
            if (speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerMicRadioButton) {
                ensureVoiceFilterReady { startVoiceFilterRecording(VoiceFilterRecordingPurpose.FILTER) }
            } else {
                ensureVoiceFilterReady { filterSelectedVoiceFilterWav() }
            }
        }
        speakerRecordedActionButton.setOnClickListener {
            if (voiceFilterSample.isRecording || isDownloadingModel.get()) {
                return@setOnClickListener
            }
            val audio = lastVoiceFilterMicAudio
            if (audio == null) {
                speakerStatusTextView.text = "Status: Record microphone audio first"
                updateVoiceFilterInputVisibility()
                return@setOnClickListener
            }
            ensureVoiceFilterReady {
                speakerWaveformView.showAudio(audio)
                performVoiceFiltering(
                    audio,
                    channels = 1,
                    sampleRate = lastVoiceFilterMicSampleRate,
                    applyVad = true,
                )
            }
        }
        speakerRegisterButton.setOnClickListener {
            if (voiceFilterSample.isRecording) {
                if (voiceFilterRecordingPurpose == VoiceFilterRecordingPurpose.ENROLL) {
                    speakerStatusTextView.text = "Status: Creating speaker profile..."
                    speakerRegisterButton.isEnabled = false
                    voiceFilterSample.stopRecording()
                }
                return@setOnClickListener
            }
            if (isDownloadingModel.get()) return@setOnClickListener
            ensureVoiceFilterReady { startVoiceFilterRecording(VoiceFilterRecordingPurpose.ENROLL) }
        }
        speakerReferencePlayButton.setOnClickListener {
            if (voiceFilterPlayback == VoiceFilterPlayback.REFERENCE) {
                stopVoiceFilterPlayback("Status: Playback stopped")
            } else {
                startVoiceFilterPlayback(VoiceFilterPlayback.REFERENCE)
            }
        }
        voiceFilterPlayInputButton.setOnClickListener {
            if (voiceFilterPlayback == VoiceFilterPlayback.BEFORE) {
                stopVoiceFilterPlayback("Status: Playback stopped")
            } else {
                startVoiceFilterPlayback(VoiceFilterPlayback.BEFORE)
            }
        }
        voiceFilterPlayOutputButton.setOnClickListener {
            if (voiceFilterPlayback == VoiceFilterPlayback.AFTER) {
                stopVoiceFilterPlayback("Status: Playback stopped")
            } else {
                startVoiceFilterPlayback(VoiceFilterPlayback.AFTER)
            }
        }
        updateVoiceFilterInputVisibility()
    }

    private fun refreshVoiceFilterProfiles(selectProfileId: String? = null) {
        val customProfiles = voiceFilterProfileStore.list()
        voiceFilterReferences = listOf(
            SpeakerReference(
                name = "ref-voice (preset)",
                embedding = presetVoiceFilterEmbeddings[R.raw.voicefilter_ref_voice],
                presetRawResource = R.raw.voicefilter_ref_voice,
            ),
            SpeakerReference(
                name = "ref-ailia (preset)",
                embedding = presetVoiceFilterEmbeddings[R.raw.voicefilter_ref_ailia],
                presetRawResource = R.raw.voicefilter_ref_ailia,
            ),
        ) + customProfiles.map { profile ->
            SpeakerReference(
                name = profile.name,
                embedding = profile.embedding,
                profileId = profile.id,
            )
        }
        val adapter = ArrayAdapter(
            this,
            android.R.layout.simple_spinner_item,
            voiceFilterReferences.map { it.name }.toTypedArray(),
        )
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        speakerProfileSpinner.adapter = adapter
        if (selectProfileId != null) {
            val selectedProfile = voiceFilterReferences.indexOfFirst { it.profileId == selectProfileId }
            if (selectedProfile >= 0) speakerProfileSpinner.setSelection(selectedProfile)
        }
    }

    private fun updateVoiceFilterInputVisibility() {
        if (currentAlgorithm != AlgorithmType.VOICE_FILTER) return
        val wavMode = speakerInputModeRadioGroup.checkedRadioButtonId == R.id.speakerWavRadioButton
        if (!voiceFilterSample.isRecording) {
            speakerVerifyButton.text = if (wavMode) "Filter Wav" else "Record"
        }
        val canFilterRecorded =
            !wavMode && lastVoiceFilterMicAudio != null && !voiceFilterSample.isRecording
        speakerRecordedActionButton.visibility = if (wavMode) View.GONE else View.VISIBLE
        speakerRecordedActionButton.text = "Filter"
        speakerRecordedActionButton.isEnabled = canFilterRecorded && !isDownloadingModel.get()
        updateVoiceFilterPlaybackButtons()
    }

    private fun ensureVoiceFilterReady(onReady: () -> Unit) {
        if (isInitialized) {
            onReady()
            return
        }
        val operationId = beginModelOperation() ?: return
        val envId = selectedEnvId
        speakerStatusTextView.text = "Status: Preparing VoiceFilter and Silero VAD v6..."
        processingTimeTextView.text = "Processing Time: -- ms"
        speechExecutor.execute {
            try {
                val downloaded = voiceFilterSample.downloadModel(object : ModelDownloadListener {
                    override fun onProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) {
                        runOnUiThreadIfActive {
                            if (isCurrentOperation(operationId)) {
                                showModelDownloadProgress(fileName, bytesDownloaded, totalBytes)
                            }
                        }
                    }

                    override fun onComplete() = Unit

                    override fun onError(error: String) {
                        runOnUiThreadIfActive {
                            if (isCurrentOperation(operationId)) speakerStatusTextView.text = "Status: $error"
                        }
                    }
                })
                val success = downloaded && voiceFilterSample.initialize(envId)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    isInitialized = success
                    hideModelDownloadProgress()
                    finishModelOperation(operationId)
                    if (success) {
                        speakerStatusTextView.text = "Status: Ready"
                        onReady()
                    } else {
                        speakerStatusTextView.text =
                            "Status: ${voiceFilterSample.lastErrorMessage ?: "Initialization failed"}"
                    }
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "VoiceFilter download/init failed", e)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    hideModelDownloadProgress()
                    finishModelOperation(operationId)
                    speakerStatusTextView.text = "Status: Error - ${e.message}"
                }
            }
        }
    }

    private fun filterSelectedVoiceFilterWav() {
        val audio = try {
            AudioUtil().loadRawAudio(resources.openRawResource(R.raw.voicefilter_mixed))
        } catch (e: Exception) {
            speakerStatusTextView.text = "Status: WAV error - ${e.message}"
            return
        }
        performVoiceFiltering(audio.audioData, audio.channels, audio.sampleRate, applyVad = false)
    }

    private fun performVoiceFiltering(
        audio: FloatArray,
        channels: Int,
        sampleRate: Int,
        applyVad: Boolean,
    ) {
        val reference = voiceFilterReferences.getOrNull(speakerProfileSpinner.selectedItemPosition)
        if (reference == null) {
            speakerStatusTextView.text = "Status: Select a target speaker"
            return
        }
        val operationId = beginModelOperation() ?: return
        clearVoiceFilterResult()
        speakerStatusTextView.text = if (applyVad) {
            "Status: Separating speech and filtering for ${reference.name}..."
        } else {
            "Status: Filtering for ${reference.name}..."
        }
        speechExecutor.execute {
            try {
                val referenceEmbedding = reference.embedding ?: loadPresetVoiceFilterEmbedding(reference)
                val result = voiceFilterSample.filter(
                    referenceEmbedding,
                    audio,
                    channels,
                    sampleRate,
                    applyVad,
                )
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    latestVoiceFilterResult = result
                    speakerWaveformView.showAudio(result.inputAudio)
                    voiceFilterOutputWaveformView.showAudio(result.outputAudio)
                    voiceFilterPlayInputButton.isEnabled = true
                    voiceFilterPlayOutputButton.isEnabled = true
                    speakerResultTextView.text = String.format(
                        Locale.ROOT,
                        "Target: %s\nDuration: %.2f s\nBefore/after audio is ready for playback",
                        reference.name,
                        result.outputAudio.size.toFloat() / result.sampleRate,
                    )
                    processingTimeTextView.text = "Processing Time: ${result.processingTimeMs} ms"
                    speakerStatusTextView.text = "Status: Complete"
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "Voice filtering failed", e)
                runOnUiThreadIfActive {
                    if (isCurrentOperation(operationId)) {
                        speakerStatusTextView.text = "Status: Error - ${e.message}"
                    }
                }
            } finally {
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    finishModelOperation(operationId)
                    updateVoiceFilterInputVisibility()
                }
            }
        }
    }

    private fun loadPresetVoiceFilterEmbedding(reference: SpeakerReference): FloatArray {
        val resource = reference.presetRawResource ?: error("Target speaker embedding is missing")
        presetVoiceFilterEmbeddings[resource]?.let { return it }
        val wav = AudioUtil().loadRawAudio(resources.openRawResource(resource))
        val embedding = voiceFilterSample.createEmbedding(
            wav.audioData,
            wav.channels,
            wav.sampleRate,
        ).embedding
        presetVoiceFilterEmbeddings[resource] = embedding
        return embedding
    }

    private fun startVoiceFilterRecording(purpose: VoiceFilterRecordingPurpose) {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingAudioAction = when (purpose) {
                VoiceFilterRecordingPurpose.FILTER -> PendingAudioAction.VOICE_FILTER
                VoiceFilterRecordingPurpose.ENROLL -> PendingAudioAction.VOICE_FILTER_ENROLL
            }
            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                REQUEST_CODE_AUDIO_PERMISSION,
            )
            return
        }
        pendingAudioAction = null
        voiceFilterRecordingPurpose = purpose
        clearVoiceFilterResult()
        if (purpose == VoiceFilterRecordingPurpose.FILTER) {
            lastVoiceFilterMicAudio = null
            speakerWaveformView.clear()
        }
        val started = voiceFilterSample.startRecording(object : AiliaVoiceFilterSample.RecordingListener {
            override fun onWaveform(samples: FloatArray, sampleRate: Int) {
                val blocks = WaveformView.peakBlocks(samples, samples.size, sampleRate)
                runOnUiThreadIfActive { speakerWaveformView.push(blocks) }
            }

            override fun onCompleted(audio: FloatArray, sampleRate: Int) {
                when (purpose) {
                    VoiceFilterRecordingPurpose.FILTER -> runOnUiThreadIfActive {
                        lastVoiceFilterMicAudio = audio.copyOf()
                        lastVoiceFilterMicSampleRate = sampleRate
                        speakerWaveformView.showAudio(audio)
                        resetVoiceFilterRecordingUi()
                        speakerStatusTextView.text = "Status: Recording complete. Press Filter"
                    }
                    VoiceFilterRecordingPurpose.ENROLL -> runOnUiThreadIfActive {
                        val name = "My Voice ${voiceFilterProfileStore.list().size + 1}"
                        resetVoiceFilterRecordingUi()
                        performVoiceFilterEnrollment(name, audio, sampleRate)
                    }
                }
            }

            override fun onError(error: String) {
                runOnUiThreadIfActive {
                    resetVoiceFilterRecordingUi()
                    speakerStatusTextView.text = "Status: Recording error - $error"
                }
            }
        })
        if (started) {
            setModelOperationControlsEnabled(false)
            speakerRecordedActionButton.visibility = View.VISIBLE
            speakerRecordedActionButton.isEnabled = false
            speakerStatusTextView.text = "Status: Recording (press Stop when finished)"
            if (purpose == VoiceFilterRecordingPurpose.FILTER) {
                speakerVerifyButton.isEnabled = true
                speakerVerifyButton.text = "Stop"
            } else {
                speakerRegisterButton.isEnabled = true
                speakerRegisterButton.text = "Stop"
            }
        } else {
            resetVoiceFilterRecordingUi()
        }
    }

    private fun performVoiceFilterEnrollment(name: String, audio: FloatArray, sampleRate: Int) {
        val operationId = beginModelOperation() ?: return
        speakerStatusTextView.text = "Status: Creating VoiceFilter speaker profile..."
        speechExecutor.execute {
            try {
                val result = voiceFilterSample.createEmbedding(audio, 1, sampleRate)
                val profile = voiceFilterProfileStore.add(name, result.embedding, audio, sampleRate)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    refreshVoiceFilterProfiles(profile.id)
                    speakerStatusTextView.text = "Status: Registered ${profile.name}"
                    speakerResultTextView.text = String.format(
                        Locale.ROOT,
                        "Registered: %s\nReference speech: %.2f s",
                        profile.name,
                        result.referenceDurationMs / 1_000f,
                    )
                    processingTimeTextView.text = "Processing Time: ${result.processingTimeMs} ms"
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "VoiceFilter enrollment failed", e)
                runOnUiThreadIfActive {
                    if (isCurrentOperation(operationId)) {
                        speakerStatusTextView.text = "Status: Error - ${e.message}"
                    }
                }
            } finally {
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    finishModelOperation(operationId)
                    updateVoiceFilterInputVisibility()
                }
            }
        }
    }

    private fun clearVoiceFilterResult() {
        stopVoiceFilterPlayback(status = null, restoreWaveforms = false)
        latestVoiceFilterResult = null
        speakerWaveformView.clear()
        voiceFilterOutputWaveformView.clear()
        updateVoiceFilterPlaybackButtons()
        if (currentAlgorithm == AlgorithmType.VOICE_FILTER) {
            speakerResultTextView.text = "Filter result: --"
        }
    }

    private fun startVoiceFilterPlayback(playback: VoiceFilterPlayback) {
        stopVoiceFilterPlayback(status = null, restoreWaveforms = false)
        val audio = try {
            when (playback) {
                VoiceFilterPlayback.REFERENCE -> loadReferenceAudio(
                    checkNotNull(
                        voiceFilterReferences.getOrNull(speakerProfileSpinner.selectedItemPosition)
                    ) { "Select a reference speaker" },
                    voiceFilterProfileStore,
                )
                VoiceFilterPlayback.BEFORE -> {
                    val result = checkNotNull(latestVoiceFilterResult) { "Run VoiceFilter first" }
                    speakerWaveformView.startPlayback(result.inputAudio, 1, result.sampleRate)
                    voiceFilterOutputWaveformView.showAudio(result.outputAudio)
                    AudioUtil.WavFileData(result.sampleRate, 1, result.inputAudio)
                }
                VoiceFilterPlayback.AFTER -> {
                    val result = checkNotNull(latestVoiceFilterResult) { "Run VoiceFilter first" }
                    speakerWaveformView.showAudio(result.inputAudio)
                    voiceFilterOutputWaveformView.startPlayback(result.outputAudio, 1, result.sampleRate)
                    AudioUtil.WavFileData(result.sampleRate, 1, result.outputAudio)
                }
            }
        } catch (e: Exception) {
            speakerStatusTextView.text = "Status: ${e.message}"
            updateVoiceFilterPlaybackButtons()
            return
        }
        voiceFilterPlayback = playback
        updateVoiceFilterPlaybackButtons()
        speakerStatusTextView.text = when (playback) {
            VoiceFilterPlayback.REFERENCE -> "Status: Playing reference speaker"
            VoiceFilterPlayback.BEFORE -> "Status: Playing before filtering"
            VoiceFilterPlayback.AFTER -> "Status: Playing after filtering"
        }
        try {
            voiceFilterSample.playAudio(audio.audioData, audio.sampleRate) {
                runOnUiThreadIfActive {
                    if (voiceFilterPlayback == playback) {
                        stopVoiceFilterPlayback("Status: Playback complete")
                    }
                }
            }
        } catch (e: Exception) {
            stopVoiceFilterPlayback("Status: Playback error - ${e.message}")
        }
    }

    private fun stopVoiceFilterPlayback(
        status: String?,
        restoreWaveforms: Boolean = true,
    ) {
        voiceFilterSample.stopPlayback()
        speakerWaveformView.stopPlayback()
        voiceFilterOutputWaveformView.stopPlayback()
        voiceFilterPlayback = null
        if (restoreWaveforms) {
            latestVoiceFilterResult?.let { result ->
                speakerWaveformView.showAudio(result.inputAudio)
                voiceFilterOutputWaveformView.showAudio(result.outputAudio)
            }
        }
        updateVoiceFilterPlaybackButtons()
        if (status != null && currentAlgorithm == AlgorithmType.VOICE_FILTER) {
            speakerStatusTextView.text = status
        }
    }

    private fun updateVoiceFilterPlaybackButtons(controlsEnabled: Boolean = !isDownloadingModel.get()) {
        val hasResult = latestVoiceFilterResult != null
        val hasReference =
            voiceFilterReferences.getOrNull(speakerProfileSpinner.selectedItemPosition) != null
        when (voiceFilterPlayback) {
            VoiceFilterPlayback.REFERENCE -> {
                speakerReferencePlayButton.text = "Stop"
                speakerReferencePlayButton.isEnabled = true
                voiceFilterPlayInputButton.text = "Play Before"
                voiceFilterPlayInputButton.isEnabled = false
                voiceFilterPlayOutputButton.text = "Play After"
                voiceFilterPlayOutputButton.isEnabled = false
            }
            VoiceFilterPlayback.BEFORE -> {
                speakerReferencePlayButton.text = "Play"
                speakerReferencePlayButton.isEnabled = false
                voiceFilterPlayInputButton.text = "Stop"
                voiceFilterPlayInputButton.isEnabled = true
                voiceFilterPlayOutputButton.text = "Play After"
                voiceFilterPlayOutputButton.isEnabled = false
            }
            VoiceFilterPlayback.AFTER -> {
                speakerReferencePlayButton.text = "Play"
                speakerReferencePlayButton.isEnabled = false
                voiceFilterPlayInputButton.text = "Play Before"
                voiceFilterPlayInputButton.isEnabled = false
                voiceFilterPlayOutputButton.text = "Stop"
                voiceFilterPlayOutputButton.isEnabled = true
            }
            null -> {
                speakerReferencePlayButton.text = "Play"
                speakerReferencePlayButton.isEnabled = controlsEnabled && hasReference
                voiceFilterPlayInputButton.text = "Play Before"
                voiceFilterPlayOutputButton.text = "Play After"
                voiceFilterPlayInputButton.isEnabled = controlsEnabled && hasResult
                voiceFilterPlayOutputButton.isEnabled = controlsEnabled && hasResult
            }
        }
    }

    private fun loadReferenceAudio(
        reference: SpeakerReference,
        profileStore: SpeakerProfileStore,
    ): AudioUtil.WavFileData {
        reference.presetRawResource?.let { resource ->
            return AudioUtil().loadRawAudio(resources.openRawResource(resource))
        }
        val profileId = reference.profileId ?: error("Reference audio is unavailable")
        val sessionAudio = profileStore.loadAudio(profileId)
            ?: error("Record this speaker again to enable playback")
        return AudioUtil.WavFileData(
            sampleRate = sessionAudio.sampleRate,
            channels = 1,
            audioData = sessionAudio.audioData,
        )
    }

    private fun resetVoiceFilterRecordingUi() {
        voiceFilterRecordingPurpose = null
        if (!isDownloadingModel.get()) setModelOperationControlsEnabled(true)
        speakerRegisterButton.text = "Add Speaker"
        updateVoiceFilterInputVisibility()
    }

    /**
     * Speechモデルを必要ならダウンロード+初期化してからonReadyをUIスレッドで呼ぶ。
     * モデルダウンロードはRun/Record押下時に初めて行う。
     */
    private fun ensureSpeechReady(onReady: () -> Unit) {
        if (isInitialized) {
            onReady()
            return
        }
        val operationId = beginModelOperation() ?: return
        val isMicMode = speechModeRadioGroup.checkedRadioButtonId == R.id.micRadioButton
        // LIVEフラグはLive Modeチェックボックスで有効化(マイクモード時のみ)
        val liveMode = isMicMode && liveModeCheckBox.isChecked
        val diarization = diarizationCheckBox.isChecked
        val modelType = selectedSpeechModelType
        val envId = selectedEnvId
        val useNpu = selectedSpeechUseNpu
        val quantization = speechQuantizationSpinner.quantizationMode
        val graphSwitching = speechGraphSwitchingSwitch.isChecked
        val language = if (isMicMode) selectedSpeechLanguage else "auto"
        processingTimeTextView.text = "Processing Time: -- ms"
        speechRunButton.isEnabled = false
        micRecordButton.isEnabled = false
        speechExecutor.execute {
            try {
                // NPU選択時はダウンロードするファイルも.qnn/.neuronに変わるため先に設定する
                speechSample.useNpu = useNpu
                speechSample.quantizationMode = quantization
                speechSample.qnnGraphSwitching = graphSwitching
                speechSample.diarizationEnabled = diarization
                val downloaded = speechSample.downloadModel(modelType, object : ModelDownloadListener {
                    override fun onProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) {
                        Log.d("AILIA_Main", "Speech: downloading $fileName")
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            showModelDownloadProgress(fileName, bytesDownloaded, totalBytes)
                        }
                    }
                    override fun onComplete() {}
                    override fun onError(error: String) {
                        runOnUiThreadIfActive {
                            if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                            processingTimeTextView.text = "Download error: $error"
                            hideModelDownloadProgress()
                        }
                    }
                })
                var success = false
                if (downloaded) {
                    // Wavモードは常にauto、Micモードのみ言語選択を適用する
                    Log.i("AILIA_Main", "Speech: initializing with envId=$envId, liveMode=$liveMode, language=$language")
                    speechSample.language = language
                    success = speechSample.initializeSpeech(envId, liveMode = liveMode)
                }
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    isInitialized = success
                    speechRunButton.isEnabled = true
                    micRecordButton.isEnabled = true
                    hideModelDownloadProgress()
                    finishModelOperation(operationId)
                    if (success) {
                        processingTimeTextView.text = "Processing Time: -- ms"
                        onReady()
                    } else {
                        processingTimeTextView.text = "Failed to initialize speech model"
                    }
                }
            } catch (e: Exception) {
                Log.e("AILIA_Main", "Speech: download/init error", e)
                runOnUiThreadIfActive {
                    if (!isCurrentOperation(operationId)) return@runOnUiThreadIfActive
                    speechRunButton.isEnabled = true
                    micRecordButton.isEnabled = true
                    hideModelDownloadProgress()
                    finishModelOperation(operationId)
                    processingTimeTextView.text = "Error: ${e.message}"
                }
            }
        }
    }

    private fun setupSpeechRunButton() {
        speechRunButton.setOnClickListener {
            if (isProcessing.get() || isDownloadingModel.get()) {
                return@setOnClickListener
            }
            speechRunButton.isEnabled = false
            ensureSpeechReady {
                // 認識結果が表示されるまでRunをグレーアウトする
                speechRunButton.isEnabled = false
                clearTranscript()
                classificationResultTextView.text = "Speech Result: Processing..."
                speechExecutor.execute {
                    try {
                        val audio: AudioUtil.WavFileData = AudioUtil().loadRawAudio(this.resources.openRawResource(R.raw.demo))
                        // 処理時間はtranscribeTimeListenerがtranscribeごとに更新する
                        val lines = speechSample.process(audio.audioData, audio.channels, audio.sampleRate) { confirmed ->
                            runOnUiThreadIfActive {
                                appendTranscriptLines(confirmed)
                            }
                        }
                        runOnUiThreadIfActive {
                            classificationResultTextView.text =
                                if (lines.isEmpty()) "Speech Result: (no speech detected)" else "Speech Result:"
                        }
                    } catch (e: Exception) {
                        Log.e("AILIA_Main", "Speech run error", e)
                        runOnUiThreadIfActive {
                            classificationResultTextView.text = "Speech Result: Error - ${e.message}"
                        }
                    } finally {
                        runOnUiThreadIfActive {
                            speechRunButton.isEnabled = true
                        }
                    }
                }
            }
        }
    }

    private fun setupMicRecordButton() {
        micRecordButton.setOnClickListener {
            if (speechSample.isMicRecording) {
                stopMicRecording()
            } else {
                if (isDownloadingModel.get()) {
                    return@setOnClickListener
                }
                ensureSpeechReady {
                    startMicRecording()
                }
            }
        }
    }

    private fun startMicRecording() {
        if (!isInitialized) {
            classificationResultTextView.text = "Speech model not ready"
            return
        }

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingAudioAction = PendingAudioAction.SPEECH
            ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), REQUEST_CODE_AUDIO_PERMISSION)
            return
        }
        pendingAudioAction = null

        val generation = ++speechMicGeneration
        val started = speechSample.startMicRecording(object : AiliaSpeechSample.MicRecordingListener {
            override fun onWaveform(samples: FloatArray, sampleRate: Int) {
                val blocks = WaveformView.peakBlocks(samples, samples.size, sampleRate)
                runOnUiThreadIfActive {
                    if (generation != speechMicGeneration) return@runOnUiThreadIfActive
                    waveformView.push(blocks)
                }
            }

            override fun onIntermediateResult(text: String) {
                runOnUiThreadIfActive {
                    if (generation != speechMicGeneration) return@runOnUiThreadIfActive
                    showIntermediateTranscript(text)
                    classificationResultTextView.text = "Recording..."
                }
            }

            override fun onResult(
                lines: List<String>,
                isFinal: Boolean,
                processingTimeMs: Long,
            ) {
                runOnUiThreadIfActive {
                    if (generation != speechMicGeneration) return@runOnUiThreadIfActive
                    appendTranscriptLines(lines)
                    // 処理時間はtranscribeTimeListenerがtranscribeごとに更新する
                    if (isFinal) {
                        speechIntermediateText = null
                        updateTranscriptDisplay()
                        classificationResultTextView.text =
                            if (speechTranscript.isEmpty()) "Speech Result: (no speech detected)" else "Speech Result:"
                        recTimerHandler.removeCallbacks(recTimerRunnable)
                        micRecordButton.text = "Record"
                        micRecordButton.isEnabled = true
                        waveformInfoTextView.text = ""
                    }
                }
            }

            override fun onError(error: String) {
                runOnUiThreadIfActive {
                    if (generation != speechMicGeneration) return@runOnUiThreadIfActive
                    Log.e("AILIA_Main", "Microphone recording error: $error")
                    classificationResultTextView.text = "Speech Result: Error - $error"
                    if (!speechSample.isMicRecording) {
                        recTimerHandler.removeCallbacks(recTimerRunnable)
                        micRecordButton.text = "Record"
                        waveformInfoTextView.text = ""
                    }
                    micRecordButton.isEnabled = true
                }
            }
        })

        if (started) {
            micRecordButton.text = "Stop"
            classificationResultTextView.text = "Recording..."
            processingTimeTextView.text = "Processing Time: -- ms"
            clearTranscript()

            // 波形表示とREC経過時間の初期化
            waveformView.clear()
            recStartMs = android.os.SystemClock.elapsedRealtime()
            waveformInfoTextView.text = "● REC 00:00"
            recTimerHandler.post(recTimerRunnable)
        }
    }

    private fun stopMicRecording(finalize: Boolean = true) {
        val wasRecording = speechSample.isMicRecording
        if (!finalize) speechMicGeneration++
        // A stopped recorder may still be decoding/finalizing. Cancel that work too.
        speechSample.stopMicRecording(finalize)
        if (wasRecording || !finalize) {
            recTimerHandler.removeCallbacks(recTimerRunnable)
            runOnUiThreadIfActive {
                micRecordButton.text = "Record"
                micRecordButton.isEnabled = !finalize
                waveformInfoTextView.text = ""
            }
        }
    }

    private fun processImageMode() {
        if (currentAlgorithm == AlgorithmType.SPEAKER_VERIFICATION ||
            currentAlgorithm == AlgorithmType.VOICE_FILTER) {
            return
        }

        // Speech to Text uses speech model spinner and Wav/Mic mode
        // モデルダウンロードはRun/Record押下時まで遅延する
        if (currentAlgorithm == AlgorithmType.SPEECH_TO_TEXT) {
            if (!isInitialized) {
                setupSpeechLanguageSpinner()
                setupSpeechModeRadioGroup()
                setupDiarizationCheckBox()
                setupLiveModeCheckBox()
                setupSpeechRunButton()
                setupMicRecordButton()
            }
            return
        }

        // 画像系/TokenizeはRunボタンが押されるまでダウンロード・実行しない
        if (needsVisionRunButton() && !runRequested) {
            // Run押下前でも入力画像は表示しておく(Imageモードのみ。カメラモードはプレビューが見える)
            if (currentAlgorithm != AlgorithmType.TOKENIZE &&
                modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton) {
                val options = Options()
                options.inScaled = false
                val personBmp = BitmapFactory.decodeResource(this.resources, R.raw.person, options)
                imageView.setImageBitmap(personBmp)
            }
            return
        }

        // 画像系とTokenizerのモデルはすべて非同期でダウンロード・初期化する。
        // UIスレッドから初期化を開始してここで戻り、完了コールバックから推論へ進む。
        // 推論Executor内で初期化を予約すると、予約直後の未初期化状態を失敗と誤判定する。
        if (needsVisionRunButton() && !isInitialized) {
            initializeAilia()
            return
        }

        // TEXT_TO_SPEECHはGenerate押下時にダウンロード+初期化する
        if (currentAlgorithm == AlgorithmType.TEXT_TO_SPEECH) {
            if (!isInitialized) {
                setupVoiceGenerateButton()
            }
            return
        }

        // LLMはSend押下時にダウンロード+初期化する
        if (currentAlgorithm == AlgorithmType.LLM) {
            return
        }

        // ALM / ToolUseはSend押下時にダウンロード+初期化する
        if (currentAlgorithm == AlgorithmType.ALM || currentAlgorithm == AlgorithmType.TOOL_USE ||
            currentAlgorithm == AlgorithmType.VOICE_AGENT) {
            return
        }

        // MultimodalLLMはperson画像の表示のみ(ダウンロードはSend押下時)
        if (currentAlgorithm == AlgorithmType.MULTIMODAL_LLM) {
            val isImageMode = modeRadioGroup.checkedRadioButtonId == R.id.imageRadioButton
            if (isImageMode) {
                val options = BitmapFactory.Options()
                options.inScaled = false
                val personBmp = BitmapFactory.decodeResource(this.resources, R.raw.person, options)
                multimodalImageView.setImageBitmap(personBmp)
            }
            return
        }

        if (!isProcessing.compareAndSet(false, true)) return
        val tokenizerInput = tokenizerInputEditText.text.toString()
        if (currentAlgorithm == AlgorithmType.TOKENIZE) {
            // Tokenizerは1回のRunにつき1回だけ実行する。初期化完了後にここへ
            // 到達した時点で要求を消費し、別のUI更新から再実行されないようにする。
            resetRunState()
        }
        setModelOperationControlsEnabled(false)
        cameraExecutor.execute { runImageModeInference(tokenizerInput) }
    }

    /** Runs bundled-model initialization and still-image inference away from the UI thread. */
    private fun runImageModeInference(tokenizerInput: String) {
        try {
            if (!isInitialized) {
                Log.w("AILIA_Main", "Skipping image inference because initialization is pending")
                return
            }

            val options = Options()
            options.inScaled = false
            val personBmp = BitmapFactory.decodeResource(this.resources, R.raw.person, options)

            val img = ImageUtil().loadRawImage(personBmp)
            val w = personBmp.width
            val h = personBmp.height

            val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            bitmap.copyPixelsFromBuffer(ByteBuffer.wrap(img))

            val canvas = Canvas(bitmap)
            val processingTime = processAlgorithm(img, personBmp, canvas, w, h, tokenizerInput)

            runOnUiThreadIfActive {
                if (currentAlgorithm != AlgorithmType.TOKENIZE) {
                    imageView.setImageBitmap(bitmap)
                }
                var timeText = "Processing Time: ${processingTime}ms"
                when (currentAlgorithm) {
                    AlgorithmType.TRACKING -> {
                        timeText += "\n${trackerSample.getLastTrackingResult()}"
                    }
                    else -> {}
                }
                processingTimeTextView.text = timeText
            }

        } catch (e: Exception) {
            Log.e("AILIA_Error", "Error in image mode: ${e.message}")
            runOnUiThreadIfActive {
                processingTimeTextView.text = "Processing Error: ${e.message}"
            }
        } finally {
            isProcessing.set(false)
            runOnUiThreadIfActive {
                if (!isDownloadingModel.get()) setModelOperationControlsEnabled(true)
                pendingAlgorithmSwitch?.let { pendingAlgorithm ->
                    pendingAlgorithmSwitch = null
                    executeAlgorithmSwitch(pendingAlgorithm)
                }
                pendingModeSwitch?.let { pendingMode ->
                    pendingModeSwitch = null
                    executeModeSwitch(pendingMode)
                }
            }
        }
    }

    private fun startCamera() {
        isStopCamera.set(false)

        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)

        cameraProviderFuture.addListener({
            val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()

            val preview = Preview.Builder().build().also {
                it.setSurfaceProvider(cameraPreviewView.surfaceProvider)
            }
            cameraPreview = preview

            imageAnalyzer = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
                .also {
                    it.setAnalyzer(cameraExecutor, CameraFrameAnalyzer())
                }

            val cameraSelector = cameraChoices[selectedCameraIndex].selector

            try {
                cameraProvider.unbindAll()
                camera = cameraProvider.bindToLifecycle(
                    this, cameraSelector, preview, imageAnalyzer
                )
            } catch (exc: Exception) {
                Log.e("AILIA_Error", "Use case binding failed", exc)
            }

        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        isStopCamera.set(true)
        try {
            val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
            cameraProviderFuture.addListener({
                val cameraProvider: ProcessCameraProvider = cameraProviderFuture.get()
                cameraProvider.unbindAll()
                camera = null
                imageAnalyzer = null
                cameraPreview = null
            }, ContextCompat.getMainExecutor(this))
        } catch (e: Exception) {
            Log.e("AILIA_Error", "Error stopping camera: ${e.message}")
        }
    }

    private inner class CameraFrameAnalyzer : ImageAnalysis.Analyzer {
        override fun analyze(image: ImageProxy) {
            // MultimodalLLMはプレビュー表示とフレーム保持のみ行う(推論はSend押下時)
            if (currentAlgorithm == AlgorithmType.MULTIMODAL_LLM) {
                processCameraFrame(image)
                image.close()
                return
            }
            // 非画像系は、直前のCamera Modeが選択されたままでも解析しない。
            // TTSなどが表示したProcessing Timeを0ms/FPS:0で上書きするのを防ぐ。
            if (!usesVisionCameraInference(currentAlgorithm)) {
                image.close()
                return
            }
            // 画像系はRunボタンが押されるまでダウンロード・実行しない
            if (needsVisionRunButton() && !runRequested) {
                image.close()
                return
            }
            if (!isInitialized) {
                initializeAilia()
            }
            if (isInitialized) {
                processCameraFrame(image)
            }
            image.close()
        }

        private fun processCameraFrame(image: ImageProxy) {
            if (isProcessing.get()) {
                return
            }
            if (isWaitAlgorithmSwitch.get()) {
                return
            }
            if (isWaitModeSwitch.get()) {
                return
            }
            if (isStopCamera.get()) {
                return
            }

            isProcessing.set(true)
            val displayGeneration = visionDisplayGeneration.get()

            try {
                // フロントカメラはPreviewViewと同じ鏡像表示になるよう左右反転する
                val isFrontCamera = cameraChoices[selectedCameraIndex].selector == CameraSelector.DEFAULT_FRONT_CAMERA
                val imageUtil = ImageUtil()
                var camera_bitmap = imageUtil.imageProxyToBitmap(image, mirror = isFrontCamera)
                camera_bitmap = imageUtil.cropToSquare(camera_bitmap)

                val img = ImageUtil().loadRawImage(camera_bitmap)
                val w = camera_bitmap.width
                val h = camera_bitmap.height

                Log.i("AILIA_Main", "${w} ${h}")

                val bitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                val canvas = Canvas(bitmap)
                canvas.drawBitmap(camera_bitmap, 0f, 0f, null)

                val processingTime = processAlgorithm(img, bitmap, canvas, w, h)

                runOnUiThreadIfActive {
                    // モデル/アルゴリズム切り替え前に開始したフレームは表示しない。
                    if (displayGeneration != visionDisplayGeneration.get()) {
                        return@runOnUiThreadIfActive
                    }
                    // Stop押下後に処理中だったフレームの結果で表示を上書きしない
                    if (needsVisionRunButton() && !runRequested) {
                        return@runOnUiThreadIfActive
                    }
                    if (currentAlgorithm == AlgorithmType.MULTIMODAL_LLM) {
                        // チャット開始時のフレームに固定している間は更新しない
                        if (!vlmCameraFrameFrozen) {
                            latestCameraBitmap = camera_bitmap
                            multimodalImageView.setImageBitmap(camera_bitmap)
                        }
                    } else if (currentAlgorithm != AlgorithmType.TOKENIZE) {
                        imageView.setImageBitmap(bitmap)
                    }

                    val fps = if (processingTime > 0) 1000 / processingTime else 0
                    var timeText = "Processing Time: ${processingTime}ms - FPS: $fps"
                    when (currentAlgorithm) {
                        AlgorithmType.TRACKING -> {
                            timeText += "\n${trackerSample.getLastTrackingResult()}"
                        }
                        else -> {}
                    }
                    processingTimeTextView.text = timeText
                }

            } catch (e: Exception) {
                Log.e("AILIA_Error", "Error processing camera frame: ${e.message}")
            } finally {
                isProcessing.set(false)

                pendingAlgorithmSwitch?.let { pendingAlgorithm ->
                    pendingAlgorithmSwitch = null
                    isWaitAlgorithmSwitch.set(true)
                    runOnUiThreadIfActive {
                        executeAlgorithmSwitch(pendingAlgorithm)
                        isWaitAlgorithmSwitch.set(false)
                    }
                }

                pendingModeSwitch?.let { pendingMode ->
                    pendingModeSwitch = null
                    isWaitModeSwitch.set(true)
                    runOnUiThreadIfActive {
                        executeModeSwitch(pendingMode)
                        isWaitModeSwitch.set(false)
                    }
                }
            }
        }
    }

    private fun hasPermission(permission: String): Boolean =
        ContextCompat.checkSelfPermission(this, permission) == PackageManager.PERMISSION_GRANTED

    override fun onRequestPermissionsResult(
        requestCode: Int, permissions: Array<String>, grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        when (requestCode) {
            REQUEST_CODE_VOICE_AGENT_PERMISSION -> voiceAgentController?.onMicrophonePermission(granted)
            REQUEST_CODE_VOICE_AGENT_CAMERA_PERMISSION -> voiceAgentController?.onCameraPermission(granted)
            REQUEST_CODE_CAMERA_PERMISSION -> if (granted) {
                modeRadioGroup.check(R.id.cameraRadioButton)
            } else {
                Toast.makeText(this, "Camera permission was not granted.", Toast.LENGTH_SHORT).show()
            }
            REQUEST_CODE_AUDIO_PERMISSION -> {
                val action = pendingAudioAction
                pendingAudioAction = null
                if (granted) {
                    when (action) {
                        PendingAudioAction.SPEAKER_VERIFY ->
                            startSpeakerRecording(SpeakerRecordingPurpose.VERIFY)
                        PendingAudioAction.SPEAKER_ENROLL ->
                            startSpeakerRecording(SpeakerRecordingPurpose.ENROLL)
                        PendingAudioAction.VOICE_FILTER ->
                            startVoiceFilterRecording(VoiceFilterRecordingPurpose.FILTER)
                        PendingAudioAction.VOICE_FILTER_ENROLL ->
                            startVoiceFilterRecording(VoiceFilterRecordingPurpose.ENROLL)
                        PendingAudioAction.ALM -> startAlmRecording()
                        PendingAudioAction.SPEECH, null -> startMicRecording()
                    }
                } else {
                    Toast.makeText(this, "Microphone permission was not granted.", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    /**
     * 回転や画面サイズの変更ではActivityを作り直さない(マニフェストのconfigChanges)。
     * 作り直すとモデル・会話・Voice Agentのセッションがすべて初期化されるため、
     * 画面サイズに依存する表示とカメラの向きだけをここで更新する。
     */
    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        adjustContentSizeForScreen()
        val bubbleMaxWidth = chatBubbleMaxWidth()
        for (i in 0 until llmChatContainer.childCount) {
            (llmChatContainer.getChildAt(i) as? TextView)?.maxWidth = bubbleMaxWidth
        }
        // カメラ画像はrotationDegreesで回転するため、ユースケースの向きを今の画面に合わせる
        @Suppress("DEPRECATION")
        val rotation = windowManager.defaultDisplay.rotation
        cameraPreview?.targetRotation = rotation
        imageAnalyzer?.targetRotation = rotation
    }

    override fun onStop() {
        voiceAgentController?.stop()
        super.onStop()
    }

    override fun onDestroy() {
        voiceAgentController?.close()
        activityDestroyed.set(true)
        lastSpeakerMicAudio = null
        lastVoiceFilterMicAudio = null
        operationGeneration.incrementAndGet()
        isDownloadingModel.set(false)
        llmSample.cancelGeneration()
        multimodalLLMSample.cancelGeneration()
        almSample.cancelGeneration()
        toolUseSample.cancelGeneration()
        almRecorder.cancelRecording()
        recTimerHandler.removeCallbacksAndMessages(null)
        stopMicRecording(finalize = false)
        stopCamera()

        // Native objects are released after already queued work on the same executor.
        // This avoids destroying a model while its inference call is still running.
        speechExecutor.execute {
            speechSample.releaseSpeech()
            weSpeakerSample.release()
            voiceFilterSample.release()
        }
        speechExecutor.shutdown()
        cameraExecutor.execute { releaseCurrentAlgorithm(includeSpeech = false) }
        cameraExecutor.shutdown()
        super.onDestroy()
    }

}

internal fun formatDownloadProgress(
    fileName: String?,
    bytesDownloaded: Long,
    totalBytes: Long,
    label: String = "Downloading",
): String {
    val bytesPerMegabyte = 1024.0 * 1024.0
    val downloadedMb = bytesDownloaded.coerceAtLeast(0) / bytesPerMegabyte
    val sizeText = if (totalBytes > 0) {
        val totalMb = totalBytes / bytesPerMegabyte
        String.format(Locale.ROOT, "%.1f / %.1f MB", downloadedMb, totalMb)
    } else {
        String.format(Locale.ROOT, "%.1f MB", downloadedMb)
    }
    return listOfNotNull(label, fileName?.takeIf { it.isNotBlank() }, sizeText)
        .joinToString(" ")
}

/** QNN-HTPは公開し、現在使用しないQNN-GPUだけを環境選択から除外する。 */
internal fun isSelectableAiliaEnvironment(name: String): Boolean =
    !(name.contains("QNN", ignoreCase = true) && name.contains("GPU", ignoreCase = true))

/** BLASを優先し、利用できない構成ではQNNではなく通常CPUを選ぶ。 */
internal fun preferredBlasThenCpuEnvironmentIndex(environmentTypes: List<Int>): Int {
    val blasIndex = environmentTypes.indexOfFirst { it == AiliaEnvironment.TYPE_BLAS }
    if (blasIndex >= 0) return blasIndex

    val cpuIndex = environmentTypes.indexOfFirst { it == AiliaEnvironment.TYPE_CPU }
    return cpuIndex.coerceAtLeast(0)
}

/**
 * 一部の項目を選択不可(グレー表示)にできるSpinner用アダプタ。
 * Spinnerのドロップダウンは Adapter.isEnabled を尊重するため、無効な項目はタップできなくなる。
 */
private class SelectableArrayAdapter(
    context: Context,
    resource: Int,
    items: Array<String>,
    private val disabledPositions: Set<Int>,
) : ArrayAdapter<String>(context, resource, items) {
    override fun areAllItemsEnabled(): Boolean = disabledPositions.isEmpty()

    override fun isEnabled(position: Int): Boolean = position !in disabledPositions

    override fun getDropDownView(position: Int, convertView: View?, parent: ViewGroup): View {
        val view = super.getDropDownView(position, convertView, parent)
        val enabled = isEnabled(position)
        (view as? TextView)?.let {
            it.isEnabled = enabled
            it.alpha = if (enabled) 1.0f else 0.4f
        }
        return view
    }
}
