package jp.axinc.ailia_kotlin

import android.util.Log
import axip.ailia_llm.AiliaLLM
import axip.ailia_speech.AiliaSpeech

/**
 * 端末のSoCに対するQNN(Qualcomm AI Engine Direct)の対応状況をまとめたヘルパ。
 *
 * LLM用のSoC名はailia LLMの ailiaLLMGetQNNModelName API から、
 * Speech用のSoC名はailia Speechの ailiaSpeechGetQNNModelName API から取得する(例: "sm8475")。
 * ailia SDKのQNN環境の可否とailia LLMのQNNモデルの選択可否はLLM側の名前、
 * (ailia SDKのMediaTek Neuron環境はFP16の制約がないため、SoC名によらず選択できる)
 * ailia SpeechのQNNモデルの選択可否はSpeech側の名前を使う。
 */
object QnnSupport {
    private const val TAG = "QnnSupport"

    /**
     * NPU(HTP)がFP16に対応しないSoC。
     *
     * ailia SDKのQNNバックエンドはFP16を前提とするため、これらのSoCでは選択できない。
     * FP16対応はHexagonのバージョンでは決まらない(例: v73のsm8550は対応、sm7635やsm8635は非対応)。
     *
     * 一覧はQAIRT 2.47のSDKが持つSoC情報から生成している。
     * libPyBackendInfo の PyBackendInfo("HTP", soc).get_soc_info_subset().supportsFp16
     * (qti.aisw.tools.core.utilities.devices が SocDetails.supports_fp16 として公開している値)で、
     * QAIRTを更新したときは同じ方法で再生成する。
     */
    private val FP16_UNSUPPORTED_SOCS = setOf(
        // DSPアーキテクチャ未定義(HTP非搭載)
        "cq4390m", "cq4390s", "qcm2290", "qcm4490", "qcs2290", "qcs4490", "sa525m", "sg4250",
        "sg4250p", "sm4450", "sm4635", "sm4850", "sm4850p", "sm6435", "sm6450q", "sm6475q",
        "sm6850", "sm6850q",
        // Hexagon v65
        "sm7150",
        // Hexagon v66
        "cq2390m", "cq2390s", "qcm6125", "qcs403", "qcs405", "qcs410", "qcs610", "qcs6125",
        "qcs615", "qcs7230", "qrb4210", "qrb5165", "sa8195", "sm4250", "sm4350", "sm4375",
        "sm6115", "sm6115p", "sm6125", "sm6150", "sm6250", "sm6350", "sm6370", "sm6375", "sm7225",
        "sm7250", "sm8150", "sm8250",
        // Hexagon v68
        "qcm5430", "qcm6490", "qcs5430", "qcs6490", "sc7280x", "sc8280x", "sm7315", "sm7325",
        "sm7350", "sm8325", "sm8350", "sm8350p",
        // Hexagon v69
        "sm7475",
        // Hexagon v73
        "cq7790m", "cq7790s", "qcm6690", "qcs6690", "qmb715", "qna715", "sg6150", "sg6150p",
        "sm6450", "sm6475", "sm6475p", "sm6650", "sm6650p", "sm7435", "sm7435p", "sm7525",
        "sm7550", "sm7550p", "sm7635", "sm7635p", "sm7675", "sm7675p", "sm7750", "sm7750p",
        "sm7775", "sm8635", "sm8635p", "sm8735", "sm8735p", "ssg2115p", "ssg2125p", "sxr1230p",
    )

    /**
     * 変換済みQNNモデルのファイル名の接頭辞と、そのモデルを使えるSoC。
     * テキストモデルはMTP対応版 "<prefix>-<soc>-<precision>-mtp.qnn" (ailia LLM 1.5.1)を使う。
     * MTP対応版はAssistantを開かなければ従来通り1トークンずつ生成するため、MTPのON/OFFで同じファイルを使える。
     * MTPのAssistantは "<prefix>-<soc>-<precision>-mtp-assistant.qnn"、
     * 画像/音声エンコーダは "<prefix>-<soc>-<precision>-mmproj.qnn" (いずれもailia LLM 1.5.1)。
     *
     * Gemma 4 E4BはHexagon v69 (sm7475、sm8475)のContext Binaryの2GB制約に収まらないため、
     * v73のsm7635とsm8735で使用する。ここにないモデル/SoCの組み合わせはCPUで実行する。
     */
    private data class QnnModel(val filePrefix: String, val socs: Set<String>)

    private val LLM_QNN_MODELS = mapOf(
        LLMModelType.GEMMA_4_E2B to QnnModel("gemma4-e2b", setOf("sm7475", "sm7635", "sm8475", "sm8735")),
        LLMModelType.GEMMA_4_E4B to QnnModel("gemma4-e4b", setOf("sm7635", "sm8735")),
    )

    /** MTP対応のQNNモデルの活性値の精度。SoCごとに変換時の精度が異なる。 */
    private val LLM_QNN_PRECISIONS = mapOf(
        "sm7475" to "fp16",
        "sm8475" to "fp16",
        "sm7635" to "int16",
        "sm8735" to "int16",
    )

    /**
     * QNNモデル(.qnn)のフォーマット。設定画面のデバッグオプションで切り替える。
     *
     * @property supportsMtp MTPのAssistantを使えるか。v1.5.0の本体はAR-4を含まないためMTPに対応しない。
     */
    enum class QnnModelFormat(val displayName: String, val supportsMtp: Boolean) {
        /**
         * ailia LLM 1.6.0向けのMTP対応版。AR-256のprefillが速い。配布元のファイル名はv1.5.1と同じため、
         * 端末には "<prefix>-<soc>-<precision>-mtp-v1.6.0.qnn" のように版を付けた名前で保存する。
         */
        V1_6_0("v1.6.0", supportsMtp = true),

        /** ailia LLM 1.5.1向けのMTP対応版 "<prefix>-<soc>-<precision>-mtp.qnn"。 */
        V1_5_1("v1.5.1", supportsMtp = true),

        /** ailia LLM 1.5.0向けの従来版 "<prefix>-<soc>.qnn" / "<prefix>-<soc>-mmproj.qnn"。新しいライブラリでの互換性検証用。 */
        V1_5_0("v1.5.0", supportsMtp = false),
    }

    /** 使用するQNNモデルのフォーマット。永続化せず、アプリを再起動すると既定値に戻る。 */
    @Volatile
    var modelFormat: QnnModelFormat = QnnModelFormat.V1_6_0

    /** [QnnModelFormat.V1_6_0]のファイルを端末に保存するときに付ける接尾辞(拡張子の前)。 */
    internal const val V1_6_0_LOCAL_SUFFIX = "-v1.6.0"

    /** ailia LLMのAPIで取得したSoC名(例: "sm8475")。QNNを利用できない端末ではnull。 */
    val socName: String? by lazy { normalizeSocName("LLM") { AiliaLLM.getQNNModelName() } }

    /** ailia SpeechのAPIで取得したSoC名(例: "sm8475")。QNNを利用できない端末ではnull。 */
    val speechSocName: String? by lazy { normalizeSocName("Speech") { AiliaSpeech.getQNNModelName() } }

    private fun normalizeSocName(label: String, query: () -> String?): String? =
        runCatching(query)
            .onFailure { Log.i(TAG, "$label QNN model name is not available: ${it.message}") }
            .getOrNull()
            ?.trim()
            ?.lowercase()
            ?.takeIf { it.isNotEmpty() }
            ?.also { Log.i(TAG, "$label QNN SoC name: $it") }

    /**
     * SoCのNPUがFP16に対応するか。
     * SoC名を取得できない場合(QNN非対応端末など)は従来通り選択可能として扱う。
     */
    fun isFp16Supported(): Boolean = isFp16SupportedSoc(socName)

    /** 指定したLLMモデルにこの端末向けのQNNモデルがあるか。 */
    fun isLLMQnnAvailable(modelType: LLMModelType): Boolean = llmQnnFileName(modelType) != null

    /** 指定したLLMモデルのQNNモデルファイル名。この端末向けのモデルがなければnull。 */
    fun llmQnnFileName(modelType: LLMModelType): String? = llmQnnFileName(socName, modelType)

    /** VLM/ALMで使用する画像・音声エンコーダ(mmproj)のQNNモデルファイル名。 */
    fun llmQnnMmprojFileName(modelType: LLMModelType): String? =
        llmQnnFileName(socName, modelType, QnnLlmFile.MMPROJ)

    /** MTPのAssistant(ドラフトモデル)のQNNモデルファイル名。MTPに対応しないフォーマットではnull。 */
    fun llmQnnMtpAssistantFileName(modelType: LLMModelType): String? =
        llmQnnFileName(socName, modelType, QnnLlmFile.MTP_ASSISTANT)

    /** QNNモデルのファイルの種類。 */
    internal enum class QnnLlmFile { MODEL, MMPROJ, MTP_ASSISTANT }

    /**
     * 画像・音声を入力する画面(VLM/ALM)で、LLMのGraph Switchingを既定で有効にするSoC。
     * Hexagon v69ではLLMとmmprojを同時に常駐させないようにする。
     */
    private val LLM_QNN_MEDIA_GRAPH_SWITCHING_SOCS = setOf("sm7475", "sm8475")

    /**
     * LLM系の画面でQNNのGraph Switchingを既定で有効にするか。画面ごとのスイッチの初期値に使う。
     * [mediaInput]は画像・音声を入力する画面(VLM/ALM)。LLM / Tool Useは文字だけを扱うため、
     * グラフを常駐させて最初の応答を速くする(mmprojのグラフは使うまで読み込まれない)。
     */
    fun defaultLlmQnnGraphSwitching(mediaInput: Boolean): Boolean =
        defaultLlmQnnGraphSwitching(socName, mediaInput)

    /** SoC名を引数で受け取る判定本体。 */
    internal fun defaultLlmQnnGraphSwitching(soc: String?, mediaInput: Boolean): Boolean =
        mediaInput && soc in LLM_QNN_MEDIA_GRAPH_SWITCHING_SOCS

    /**
     * Voice AgentでWhisper・LLM・音声合成のQNNのGraph Switchingを既定で有効にするか。設定画面のスイッチの初期値に使う。
     * Voice Agentはモデルを対話の間開いたままにするため、常駐メモリを減らすためsm8735以外では既定で有効にする
     * (sm7635ではGemma 4 E2Bでも、無効のままWhisperと音声合成を合わせて開くとLMKで強制終了される)。
     */
    @Suppress("UNUSED_PARAMETER")
    fun defaultVoiceAgentQnnGraphSwitching(llmModelType: LLMModelType): Boolean =
        defaultVoiceAgentQnnGraphSwitching(socName)

    internal fun defaultVoiceAgentQnnGraphSwitching(soc: String?): Boolean = soc != "sm8735"

    /**
     * Voice AgentでNPU(QNN)をGemmaだけに使うSoC。
     * sm8475は、Gemmaと一緒にWhisperやGPT-SoVITSのQNNモデルを開いていると、Gemmaのprefillグラフ(1.24 GB)を
     * NPUに割り当てられずに生成が失敗する(ailia LLMのステータス-5)。端末のRAMに余裕があっても起きる。
     * このため音声認識(SenseVoice Small)と音声合成(Distill Tiny)は既定でCPUにし、写真ツールのmmprojも開かない。
     */
    private val VOICE_AGENT_LLM_ONLY_NPU_SOCS = setOf("sm8475")

    /** Voice AgentでWhisperとGPT-SoVITSを既定でCPUにし、NPUをGemmaだけに使うか。 */
    fun voiceAgentLlmOnlyNpu(): Boolean = voiceAgentLlmOnlyNpu(socName)

    /** SoC名を引数で受け取る判定本体。 */
    internal fun voiceAgentLlmOnlyNpu(soc: String?): Boolean = soc in VOICE_AGENT_LLM_ONLY_NPU_SOCS

    /** Voice Agentで写真ツール(Gemmaの画像エンコーダ)を使えるか。 */
    fun voiceAgentPhotoSupported(llmBackend: LLMBackend): Boolean = voiceAgentPhotoSupported(socName, llmBackend)

    /** SoC名を引数で受け取る判定本体。 */
    internal fun voiceAgentPhotoSupported(soc: String?, llmBackend: LLMBackend): Boolean =
        !(llmBackend == LLMBackend.NPU && voiceAgentLlmOnlyNpu(soc))

    /** SoC名を引数で受け取る判定本体(端末を用意せずテストできるようにするため)。 */
    internal fun isFp16SupportedSoc(soc: String?): Boolean =
        soc?.let { it !in FP16_UNSUPPORTED_SOCS } ?: true

    /** SoC名とフォーマットを引数で受け取るファイル名生成本体。 */
    internal fun llmQnnFileName(
        soc: String?,
        modelType: LLMModelType,
        file: QnnLlmFile = QnnLlmFile.MODEL,
        format: QnnModelFormat = modelFormat,
    ): String? {
        if (soc == null) return null
        // sm7475とsm8735ではGemma 4のv1.6.0形式のみを使用する。
        if ((soc == "sm7475" || soc == "sm8735") && format != QnnModelFormat.V1_6_0) return null
        val model = LLM_QNN_MODELS[modelType] ?: return null
        if (soc !in model.socs) return null
        val prefix = model.filePrefix
        return when (format) {
            QnnModelFormat.V1_5_0 -> when (file) {
                QnnLlmFile.MODEL -> "$prefix-$soc.qnn"
                QnnLlmFile.MMPROJ -> "$prefix-$soc-mmproj.qnn"
                QnnLlmFile.MTP_ASSISTANT -> null
            }
            QnnModelFormat.V1_5_1, QnnModelFormat.V1_6_0 -> {
                val precision = LLM_QNN_PRECISIONS[soc] ?: return null
                val suffix = if (format == QnnModelFormat.V1_6_0) V1_6_0_LOCAL_SUFFIX else ""
                when (file) {
                    QnnLlmFile.MODEL -> "$prefix-$soc-$precision-mtp$suffix.qnn"
                    QnnLlmFile.MMPROJ -> "$prefix-$soc-$precision-mmproj$suffix.qnn"
                    QnnLlmFile.MTP_ASSISTANT -> "$prefix-$soc-$precision-mtp-assistant$suffix.qnn"
                }
            }
        }
    }

    /**
     * ailia Speechの変換済みQNNモデル(.qnn)のファイル名の接頭辞と、そのモデルを使えるSoC。
     * ファイル名は "<prefix>-<soc>-<precision>.qnn" (ailia Speech 1.6.0)。
     * .qnnはencoder/decoderの両方を含み、ailia SpeechのopenModelに渡すだけでNPUで実行される。
     */
    private val SPEECH_QNN_SOCS = setOf("qcs6490", "sc8380xp", "sm7635", "sm8475", "sm8735")

    private val SPEECH_QNN_MODELS = mapOf(
        SpeechModelType.WHISPER_TINY to QnnModel("whisper-tiny", setOf("sm8735")),
        SpeechModelType.WHISPER_BASE to QnnModel("whisper-base", setOf("sm8735")),
        SpeechModelType.WHISPER_SMALL to QnnModel("whisper-small", SPEECH_QNN_SOCS),
        SpeechModelType.WHISPER_MEDIUM to QnnModel("whisper-medium", SPEECH_QNN_SOCS),
        // qcs6490はOOMで失敗するため非対応。
        // sm8475はグラフ常駐ではQnnContext_createFromBinaryがQNN_COMMON_ERROR_MEM_ALLOCで失敗するため、
        // Graph Switchingを既定で有効にする([defaultSpeechQnnGraphSwitching])。
        SpeechModelType.WHISPER_LARGE_V3 to QnnModel("whisper-large-v3", SPEECH_QNN_SOCS - "qcs6490"),
        SpeechModelType.WHISPER_LARGE_V3_TURBO to QnnModel("whisper-large-v3-turbo", SPEECH_QNN_SOCS),
    )

    /**
     * ailia SpeechのQNNモデルの活性値の精度。
     * 重みはINT8、K/VはINT8で、全SoCで活性値INT16の同じグラフを使う。
     */
    private val SPEECH_QNN_PRECISIONS = SPEECH_QNN_SOCS.associateWith { "int16" }

    /** 指定したSpeechモデルのQNNモデルファイル名。この端末向けのモデルがなければnull。 */
    fun speechQnnFileName(modelType: SpeechModelType): String? = speechQnnFileName(speechSocName, modelType)

    /** SoC名を引数で受け取るSpeech用ファイル名生成本体。 */
    internal fun speechQnnFileName(soc: String?, modelType: SpeechModelType): String? {
        if (soc == null) return null
        val model = SPEECH_QNN_MODELS[modelType] ?: return null
        if (soc !in model.socs) return null
        val precision = SPEECH_QNN_PRECISIONS[soc] ?: return null
        return "${model.filePrefix}-$soc-$precision.qnn"
    }

    /** Graph Switchingを有効にしないとHTPのメモリに収まらないため、既定で有効にするSpeechモデルとSoCの組み合わせ。 */
    private val SPEECH_QNN_GRAPH_SWITCHING_DEFAULTS = setOf(SpeechModelType.WHISPER_LARGE_V3 to "sm8475")

    /** Speech2TextでQNNのGraph Switchingを既定で有効にするか。画面のスイッチの初期値に使う。 */
    fun defaultSpeechQnnGraphSwitching(modelType: SpeechModelType): Boolean =
        defaultSpeechQnnGraphSwitching(speechSocName, modelType)

    /** SoC名を引数で受け取る判定本体。 */
    internal fun defaultSpeechQnnGraphSwitching(soc: String?, modelType: SpeechModelType): Boolean =
        soc != null && (modelType to soc) in SPEECH_QNN_GRAPH_SWITCHING_DEFAULTS

    /** ailia SDKの環境名がQNNバックエンドかどうかを判定する。 */
    fun isQnnEnvironmentName(name: String): Boolean = name.contains("QNN", ignoreCase = true)

    /** ailia SDKの環境名がMediaTek Neuron Adapterバックエンド("MediaTek-Neuron")かどうかを判定する。 */
    fun isNeuronEnvironmentName(name: String): Boolean = name.contains("Neuron", ignoreCase = true)

    /**
     * ailia SDKの環境名がNPUバックエンド(QNNまたはNeuron)かどうかを判定する。
     * ailia Speechなど、ailia SDKのNPU環境を使わないライブラリの選択肢から外すために使う。
     */
    fun isNpuEnvironmentName(name: String): Boolean = isQnnEnvironmentName(name) || isNeuronEnvironmentName(name)
}
