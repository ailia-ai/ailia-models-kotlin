package jp.axinc.ailia_kotlin

import android.util.Log
import axip.ailia_llm.AiliaLLM
import axip.ailia_speech.AiliaSpeech
import axip.ailia_voice.AiliaVoice

/**
 * MediaTekのNeuron Adapterでailia Speechとailia LLMを実行するためのヘルパ。
 *
 * Speech用のSoC名はailia Speechの ailiaSpeechGetModelName API、
 * LLM用のSoC名はailia LLMの ailiaLLMGetModelName API から取得する(例: "mt6991")。
 * このAPIはQualcomm端末ではQNNのSoC名(例: "sm8475")を返すため、"mt"で始まる名前のみを使う。
 * 変換済みのNeuronモデル(.neuron)はencoderと2つのdecoderグラフを1ファイルに含み、
 * .qnnと同じくopenModelのencoder/decoderの両方に同じファイルを渡すだけでNPUで実行される。
 * Neuron Adapterの本体は端末のシステムライブラリ(AndroidManifestのuses-native-library)を使う。
 */
object NeuronSupport {
    private const val TAG = "NeuronSupport"

    /** ailia SpeechのAPIで取得したMediaTekのSoC名(例: "mt6991")。MediaTek以外の端末ではnull。 */
    val speechSocName: String? by lazy {
        runCatching { AiliaSpeech.getModelName() }
            .onFailure { Log.i(TAG, "Speech model name is not available: ${it.message}") }
            .getOrNull()
            ?.trim()
            ?.lowercase()
            ?.takeIf { it.startsWith("mt") }
            ?.also { Log.i(TAG, "Speech Neuron SoC name: $it") }
    }

    /** ailia LLMのAPIで取得したMediaTekのSoC名(例: "mt6991")。MediaTek以外の端末ではnull。 */
    val llmSocName: String? by lazy {
        runCatching { AiliaLLM.getModelName() }
            .onFailure { Log.i(TAG, "LLM model name is not available: ${it.message}") }
            .getOrNull()
            ?.trim()
            ?.lowercase()
            ?.takeIf { it.startsWith("mt") }
            ?.also { Log.i(TAG, "LLM Neuron SoC name: $it") }
    }

    /**
     * ailia LLMの変換済みNeuronモデルのファイル名の接頭辞と、そのモデルを使えるSoC。
     * ファイル名はQNNと同じ接尾辞で "<prefix>-<soc>-int16-mtp.neuron"、
     * MTPのAssistantは "-int16-mtp-assistant.neuron"、画像/音声エンコーダは "-int16-mmproj.neuron" (ailia LLM 1.6.0)。
     */
    private val LLM_NEURON_MODELS = mapOf(
        LLMModelType.GEMMA_4_E2B to ("gemma4-e2b" to setOf("mt6991", "mt8391")),
        LLMModelType.GEMMA_4_E4B to ("gemma4-e4b" to setOf("mt6991", "mt8391")),
    )

    /** 指定したLLMモデルのNeuronモデルファイル名。この端末向けのモデルがなければnull。 */
    internal fun llmNeuronFileName(modelType: LLMModelType, file: QnnSupport.QnnLlmFile = QnnSupport.QnnLlmFile.MODEL): String? =
        llmNeuronFileName(llmSocName, modelType, file)

    /** SoC名を引数で受け取るファイル名生成本体(端末を用意せずテストできるようにするため)。 */
    internal fun llmNeuronFileName(
        soc: String?,
        modelType: LLMModelType,
        file: QnnSupport.QnnLlmFile = QnnSupport.QnnLlmFile.MODEL,
    ): String? {
        if (soc == null) return null
        val (prefix, socs) = LLM_NEURON_MODELS[modelType] ?: return null
        if (soc !in socs) return null
        return when (file) {
            QnnSupport.QnnLlmFile.MODEL -> "$prefix-$soc-int16-mtp.neuron"
            QnnSupport.QnnLlmFile.MMPROJ -> "$prefix-$soc-int16-mmproj.neuron"
            QnnSupport.QnnLlmFile.MTP_ASSISTANT -> "$prefix-$soc-int16-mtp-assistant.neuron"
        }
    }

    /** Speech用のNeuronモデル(.neuron)を用意しているSoC。 */
    private val SPEECH_NEURON_SOCS = setOf("mt6991", "mt8391")

    /**
     * ailia Speechの変換済みNeuronモデルのファイル名の接頭辞。
     * ファイル名は "<prefix>-<soc>-int16.neuron" (ailia Speech 1.7.0)。
     */
    private val SPEECH_NEURON_MODELS = mapOf(
        SpeechModelType.WHISPER_TINY to "whisper-tiny",
        SpeechModelType.WHISPER_BASE to "whisper-base",
        SpeechModelType.WHISPER_SMALL to "whisper-small",
        SpeechModelType.WHISPER_MEDIUM to "whisper-medium",
        SpeechModelType.WHISPER_LARGE_V3 to "whisper-large-v3",
        SpeechModelType.WHISPER_LARGE_V3_TURBO to "whisper-large-v3-turbo",
    )

    /** 指定したSpeechモデルのNeuronモデルファイル名。この端末向けのモデルがなければnull。 */
    fun speechNeuronFileName(modelType: SpeechModelType): String? =
        speechNeuronFileName(speechSocName, modelType)

    /** SoC名を引数で受け取るファイル名生成本体(端末を用意せずテストできるようにするため)。 */
    internal fun speechNeuronFileName(soc: String?, modelType: SpeechModelType): String? {
        if (soc == null || soc !in SPEECH_NEURON_SOCS) return null
        val prefix = SPEECH_NEURON_MODELS[modelType] ?: return null
        return "$prefix-$soc-int16.neuron"
    }
}

/**
 * ailia SpeechをNPUで実行するための変換済みモデル(QNNの.qnnまたはNeuronの.neuron)。
 *
 * @property fileName モデルのファイル名。encoder/decoderの両方に同じファイルを渡す。
 * @property backend NPUのバックエンド名("QNN"または"Neuron")。
 * @property socName モデルの対象SoC名(例: "sm8475"、"mt6991")。
 */
data class SpeechNpuModel(val fileName: String, val backend: String, val socName: String) {
    /** QNNモデルか。Graph SwitchingはQNNでのみ使える。 */
    val isQnn: Boolean get() = backend == QNN

    /** バックエンドの選択肢に表示する名前(例: "QNN sm8475"、"Neuron mt6991")。 */
    val label: String get() = "$backend $socName"

    companion object {
        const val QNN = "QNN"
        const val NEURON = "Neuron"

        /** この端末で指定したSpeechモデルを実行できるNPUモデル。QNNとNeuronのどちらもなければnull。 */
        fun of(modelType: SpeechModelType): SpeechNpuModel? {
            QnnSupport.speechQnnFileName(modelType)?.let { file ->
                QnnSupport.speechSocName?.let { return SpeechNpuModel(file, QNN, it) }
            }
            NeuronSupport.speechNeuronFileName(modelType)?.let { file ->
                NeuronSupport.speechSocName?.let { return SpeechNpuModel(file, NEURON, it) }
            }
            return null
        }
    }
}

/**
 * ailia LLMをNPUで実行するための変換済みモデルの選択。
 * Qualcomm端末ではQNNモデル(.qnn)、MediaTek端末ではNeuron Adapterモデル(.neuron)を使う。
 * どちらも[LLMBackend.NPU]で選び、ailia LLMはファイルの形式からバックエンドを自動で選ぶ。
 */
object LlmNpu {
    /** NPUがNeuron Adapterか。QNNのSoC名を取得できる端末ではQNNを優先する。 */
    val isNeuron: Boolean by lazy { QnnSupport.socName == null && NeuronSupport.llmSocName != null }

    /** NPUのバックエンド名("QNN"または"Neuron")。 */
    val backendName: String get() = if (isNeuron) SpeechNpuModel.NEURON else SpeechNpuModel.QNN

    /** NPUのSoC名(例: "sm8475"、"mt6991")。NPUを使えない端末ではnull。 */
    val socName: String? get() = if (isNeuron) NeuronSupport.llmSocName else QnnSupport.socName

    /** [backend]でQNNのGraph Switchingを使えるか。Neuronでは使えない。 */
    fun isQnn(backend: LLMBackend): Boolean = backend == LLMBackend.NPU && !isNeuron

    /** 指定したLLMモデルにこの端末向けのNPUモデルがあるか。 */
    fun isAvailable(modelType: LLMModelType): Boolean = modelFileName(modelType) != null

    /** 指定したLLMモデルのNPUモデルファイル名。この端末向けのモデルがなければnull。 */
    fun modelFileName(modelType: LLMModelType): String? = fileName(modelType, QnnSupport.QnnLlmFile.MODEL)

    /** VLM/ALMで使用する画像・音声エンコーダ(mmproj)のNPUモデルファイル名。 */
    fun mmprojFileName(modelType: LLMModelType): String? = fileName(modelType, QnnSupport.QnnLlmFile.MMPROJ)

    /** MTPのAssistant(ドラフトモデル)のNPUモデルファイル名。MTPに対応しないフォーマットではnull。 */
    fun mtpAssistantFileName(modelType: LLMModelType): String? =
        fileName(modelType, QnnSupport.QnnLlmFile.MTP_ASSISTANT)

    private fun fileName(modelType: LLMModelType, file: QnnSupport.QnnLlmFile): String? =
        if (isNeuron) NeuronSupport.llmNeuronFileName(modelType, file) else QnnSupport.llmQnnFileName(QnnSupport.socName, modelType, file)
}

/**
 * ailia VoiceのGPT-SoVITS V2-ProまたはQwen3-TTSをNPUで実行するための変換済みモデル(QNNの.qnnまたはNeuronの.neuron)。
 *
 * Qwen3-TTSは、prompt・codec embedding・talker・code predictor・window decoderがSoCごとに1つのパッケージに
 * まとめられている。encoderはONNXのまま実行する。Qwen3-TTSとQwen3-TTS Streamingは同じパッケージを使う。
 *
 * 2つのdecoder(fsdec / sdec)とGE版のVITSは、SoCごとに1つのパッケージにまとめられている(ailia Voice 1.7.0)。
 * encoder・cnhubert・svなどの残りのグラフはONNXのまま、選択したailiaの環境で実行する。
 *
 * @property backend NPUのバックエンド名("QNN"または"Neuron")。
 * @property socName モデルの対象SoC名(例: "sm7635"、"mt6991")。
 * @property modelType NPUで実行する音声合成モデル。
 */
data class VoiceNpuModel(val backend: String, val socName: String,
                         val modelType: VoiceModelType = VoiceModelType.GPT_SOVITS_V2_PRO) {
    /** QNNモデルか。Graph SwitchingはQNNでのみ使える。 */
    val isQnn: Boolean get() = backend == SpeechNpuModel.QNN

    /** バックエンドの選択肢に表示する名前(例: "QNN sm7635"、"Neuron mt6991")。 */
    val label: String get() = "$backend $socName"

    private val extension: String get() = if (isQnn) "qnn" else "neuron"

    /** Qwen3-TTSのモデルか。 */
    val isQwen3: Boolean get() = modelType == VoiceModelType.QWEN3_TTS || modelType == VoiceModelType.QWEN3_TTS_STREAMING

    /**
     * NPUのパッケージ。
     * GPT-SoVITS V2-Pro(例: "gpt_sovits_v2_pro_sm7635_int16.qnn")は2つのdecoderとVITSをまとめたもので、
     * 合成ではopenGPTSoVITSV2ProModelFileのdecoder1に渡し、decoder2とvitsはnullにする。
     * 参照データを作るだけのときは、decoderをnullにしてvitsに渡す。
     * Qwen3-TTS(例: "qwen3_tts_0.6B_sm7635_int16.qnn")はopenQwen3TTSModelFileのdecoderに渡し、
     * prompt・codecEmbedding・talker・talker1・codePredictorはnullにする。
     */
    val packageFileName: String get() =
        if (isQwen3) "qwen3_tts_0.6B_${socName}_int16.$extension" else "gpt_sovits_v2_pro_${socName}_int16.$extension"

    /** ダウンロードするNPUのパッケージ。 */
    val fileNames: List<String> get() = listOf(packageFileName)

    companion object {
        private const val TAG = "VoiceNpuModel"

        /** NPUのパッケージがある音声合成モデル。 */
        private val NPU_MODEL_TYPES = setOf(VoiceModelType.GPT_SOVITS_V2_PRO, VoiceModelType.QWEN3_TTS,
            VoiceModelType.QWEN3_TTS_STREAMING)

        /** 変換済みのGPT-SoVITS V2-ProとQwen3-TTSを用意しているSoCとバックエンド。 */
        private val SOC_BACKENDS = mapOf(
            "sm7635" to SpeechNpuModel.QNN,
            "sm8475" to SpeechNpuModel.QNN,
            "sm8735" to SpeechNpuModel.QNN,
            "mt6991" to SpeechNpuModel.NEURON,
            "mt8391" to SpeechNpuModel.NEURON,
        )

        /**
         * ailia VoiceのAPIで取得したSoC名(例: "sm7635"、"mt6991")。
         * MediaTek端末ではNeuronのSoC名、それ以外ではQNNのSoC名を返す。NPUを使えない端末ではnull。
         */
        val socName: String? by lazy {
            runCatching { AiliaVoice.getModelName() }
                .onFailure { Log.i(TAG, "Voice model name is not available: ${it.message}") }
                .getOrNull()
                ?.trim()
                ?.lowercase()
                ?.takeIf { it.isNotEmpty() }
                ?.also { Log.i(TAG, "Voice NPU SoC name: $it") }
        }

        /** この端末で指定した音声合成モデルを実行できるNPUモデル。なければnull。 */
        fun of(modelType: VoiceModelType): VoiceNpuModel? = of(socName, modelType)

        /** SoC名を引数で受け取る本体(端末を用意せずテストできるようにするため)。 */
        internal fun of(soc: String?, modelType: VoiceModelType): VoiceNpuModel? {
            if (soc == null || modelType !in NPU_MODEL_TYPES) return null
            val backend = SOC_BACKENDS[soc] ?: return null
            return VoiceNpuModel(backend, soc, modelType)
        }
    }
}
