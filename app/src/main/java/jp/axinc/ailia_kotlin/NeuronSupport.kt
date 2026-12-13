package jp.axinc.ailia_kotlin

import android.util.Log
import axip.ailia_speech.AiliaSpeech

/**
 * MediaTekのNeuron Adapterでailia Speechを実行するためのヘルパ。
 *
 * SoC名はailia Speechの ailiaSpeechGetModelName API から取得する(例: "mt6991")。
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

    /** Neuronモデル(.neuron)を用意しているSoC。 */
    private val SPEECH_NEURON_SOCS = setOf("mt6991")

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
