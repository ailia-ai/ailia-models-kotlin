package jp.axinc.ailia_kotlin

import android.util.Log
import axip.ailia_voice.AiliaVoice
import axip.ailia_voice.AiliaVoice.Companion.AILIA_VOICE_DICTIONARY_TYPE_OPEN_JTALK
import axip.ailia_voice.AiliaVoice.Companion.AILIA_VOICE_DICTIONARY_TYPE_G2P_EN
import axip.ailia_voice.AiliaVoice.Companion.AILIA_VOICE_DICTIONARY_TYPE_G2P_CN
import axip.ailia_voice.AiliaVoice.Companion.AILIA_VOICE_DICTIONARY_TYPE_G2PW
import axip.ailia_voice.AiliaVoice.Companion.AILIA_VOICE_G2P_TYPE_GPT_SOVITS_EN
import axip.ailia_voice.AiliaVoice.Companion.AILIA_VOICE_G2P_TYPE_GPT_SOVITS_JA
import axip.ailia_voice.AiliaVoice.Companion.AILIA_VOICE_G2P_TYPE_GPT_SOVITS_ZH

import java.io.File
import java.util.concurrent.LinkedBlockingQueue

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioTrack
import android.os.Build
import kotlin.math.roundToInt

enum class VoiceModelType(val displayName: String, val defaultText: String) {
    // V1は英語モデルのためデフォルトは英文
    GPT_SOVITS_V1("GPT-SoVITS V1", "Hello world. We will introduce ailia AI voice."),
    GPT_SOVITS_V2("GPT-SoVITS V2", "こんにちは。今日はいい天気ですね。"),
    GPT_SOVITS_V3("GPT-SoVITS V3", "こんにちは。今日はいい天気ですね。"),
    GPT_SOVITS_V2_PRO("GPT-SoVITS V2-Pro", "こんにちは。今日はいい天気ですね。"),
    GPT_SOVITS_V2_PRO_DISTILL_TINY("GPT-SoVITS V2-Pro Distill Tiny", "こんにちは。今日はいい天気ですね。"),
    GPT_SOVITS_V2_PRO_DISTILL_SMALL("GPT-SoVITS V2-Pro Distill Small", "こんにちは。今日はいい天気ですね。"),
    GPT_SOVITS_V2_PRO_DISTILL_BASE("GPT-SoVITS V2-Pro Distill Base", "こんにちは。今日はいい天気ですね。"),
    // Qwen3-TTSはG2Pを使わず、テキストをそのままBPEに入れて言語を指定する
    QWEN3_TTS("Qwen3-TTS", "こんにちは。今日はいい天気ですね。"),
    // LLMの出力のように少しずつ届くテキストを、届いた分から音声にする
    QWEN3_TTS_STREAMING("Qwen3-TTS Streaming", "こんにちは。今日はいい天気ですね。明日も晴れるでしょう。");

    val supportsQuantization: Boolean
        get() = when (this) {
            GPT_SOVITS_V2_PRO, GPT_SOVITS_V2_PRO_DISTILL_TINY,
            GPT_SOVITS_V2_PRO_DISTILL_SMALL, GPT_SOVITS_V2_PRO_DISTILL_BASE -> true
            else -> false
        }
}

class AiliaVoiceSample(private val modelDirectory: File) {
    companion object {
        private const val TAG = "AILIA_Main"

        /**
         * 入力テキストが日本語か英語かを判定してG2Pの言語("ja"/"en")を返す。
         * ひらがな/カタカナ/漢字が含まれていれば日本語と判定する。
         */
        fun detectLanguage(text: String): String {
            for (ch in text) {
                val block = Character.UnicodeBlock.of(ch)
                if (block == Character.UnicodeBlock.HIRAGANA ||
                    block == Character.UnicodeBlock.KATAKANA ||
                    block == Character.UnicodeBlock.CJK_UNIFIED_IDEOGRAPHS) {
                    return "ja"
                }
            }
            return "en"
        }
    }

    /** 蒸留モデルのVITS。[vitsGe]ならGE版。 */
    private fun distillVitsFileName(size: String) =
        if (vitsGe) "vits_distill_${size}_ge.onnx" else "vits_distill_${size}.onnx"

    private fun isQwen3(type: VoiceModelType): Boolean =
        type == VoiceModelType.QWEN3_TTS || type == VoiceModelType.QWEN3_TTS_STREAMING

    /** 蒸留モデルのt2sサイズ("tiny"/"small"/"base")を返す。 */
    private fun distillModelSize(type: VoiceModelType): String = when (type) {
        VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_BASE -> "base"
        VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_TINY -> "tiny"
        else -> "small"
    }

    private var voice: AiliaVoice? = null
    private var isInitialized = false
    private var audioTrack: AudioTrack? = null
    private var streamingPlayer: StreamingAudioPlayer? = null
    var modelType: VoiceModelType = VoiceModelType.GPT_SOVITS_V1

    /**
     * NPUで実行する変換済みモデル。nullならすべてのグラフをONNXで実行する。
     * GPT-SoVITS V2-ProのdecoderとVITS(GE版)をNPU(QNN / Neuron)で実行し、他のグラフは初期化時のenvIdで実行する。
     */
    var npuModel: VoiceNpuModel? = null
    var quantizationMode = QuantizationMode.NONE
    var qwenHiraganaEnabled = false

    /**
     * GPT-SoVITS V2-Proで中国語用のchinese-roberta(BERT)とvocabを読み込むか。中国語の推論でしか使わないため、
     * 日本語・英語だけを合成する場合はfalseにしてダウンロードとメモリ(1GB以上)を省く。
     */
    var chineseBertEnabled = true

    /** 中国語の多音字辞書g2pW(g2pW.onnx)を読み込むか。中国語でしか使わないため、日本語・英語だけならfalseにして省く。 */
    var g2pwEnabled = true

    /**
     * GPT-SoVITS V2-Pro(Distillを含む)でGE版のVITS(vits_ge / vits_distill_<size>_ge)を使うか。
     * 参照データ([getReferenceData] / [setReferenceData])を使うときに必要。
     */
    var vitsGe = false

    /** GPT-SoVITS V2-Pro(Distillを含む)で開くグラフ。 */
    enum class V2ProGraphs {
        /** すべて開く。 */
        ALL,
        /** 参照データを作るだけのため、2つのdecoderを開かない。 */
        REFERENCE_EXPORT,
        /** 参照データで合成するため、参照音声の解析に使うcnhubertとsvを開かない。 */
        REFERENCE_DATA,
    }

    var v2ProGraphs = V2ProGraphs.ALL

    /** QNNのGraph Switchingを使うか。QNNモデルを使うときだけ、モデルを開く前に設定する。 */
    var qnnGraphSwitching: Boolean = false
    private var downloadListener: ModelDownloadListener? = null

    // 直近の合成結果(波形表示用)
    var lastAudioData: FloatArray? = null
        private set
    var lastAudioChannels: Int = 1
        private set
    var lastAudioSampleRate: Int = 0
        private set

    // ストリーミングで最初の音声が生成されるまでの時間(ms)。ストリーミング以外は-1
    var lastFirstAudioTimeMs: Long = -1
        private set

    private fun download(link: String, name: String): String {
        val file = ModelDownloader.downloadFile(modelDirectory, ModelFileSpec(link, name), downloadListener)
            ?: error("Model download failed: $name")
        return file.absolutePath
    }

    private fun downloadFiles(baseUrl: String, prefix: String, files: List<String>) {
        for (item in files) {
            val url = "$baseUrl/$item"
            download(url, "$prefix$item")
        }
    }

    private fun downloadJapaneseDictionary() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/open_jtalk/open_jtalk_dic_utf_8-1.11",
            "",
            listOf("char.bin", "COPYING", "left-id.def", "matrix.bin", "pos-id.def",
                   "rewrite.def", "right-id.def", "sys.dic", "unk.dic")
        )
    }

    private fun downloadEnglishDictionary() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/g2p_en",
            "",
            listOf("averaged_perceptron_tagger_classes.txt", "averaged_perceptron_tagger_tagdict.txt",
                   "averaged_perceptron_tagger_weights.txt", "cmudict", "g2p_decoder.onnx",
                   "g2p_encoder.onnx", "homographs.en")
        )
    }

    private fun downloadChineseDictionary() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/g2p_cn",
            "g2p_cn/",
            listOf("pinyin.txt", "opencpop-strict.txt", "jieba.dict.utf8",
                   "hmm_model.utf8", "user.dict.utf8", "idf.utf8", "stop_words.utf8")
        )
    }

    private fun downloadG2pwDictionary() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/g2pw/1.1",
            "g2pw/",
            listOf("g2pW.onnx", "POLYPHONIC_CHARS.txt", "bopomofo_to_pinyin_wo_tune_dict.json")
        )
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/g2pw/gpt-sovits",
            "g2pw/",
            listOf("polyphonic.rep", "polyphonic-fix.rep")
        )
    }

    private fun downloadUserDictionary() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/gpt-sovits-v3",
            "",
            listOf("user.dict")
        )
    }

    private fun downloadModelV1() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/gpt-sovits",
            "",
            listOf("t2s_encoder.onnx", "t2s_fsdec.onnx", "t2s_sdec.opt3.onnx",
                   "vits.onnx", "cnhubert.onnx")
        )
    }

    private fun downloadModelV2() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/gpt-sovits-v2",
            "gpt-sovits-v2/",
            listOf("t2s_encoder.onnx", "t2s_fsdec.onnx", "t2s_sdec.opt.onnx",
                   "vits.onnx", "cnhubert.onnx", "chinese-roberta.onnx", "vocab.txt")
        )
    }

    private fun downloadModelV3() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/gpt-sovits-v3",
            "gpt-sovits-v3/",
            listOf("t2s_encoder.onnx", "t2s_fsdec.onnx", "t2s_sdec.opt.onnx",
                   "cnhubert.onnx", "vq_model.onnx", "vq_cfm.onnx",
                   "bigvgan_model.onnx", "chinese-roberta.onnx", "vocab.txt")
        )
    }

    private fun downloadModelV2Pro() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/gpt-sovits-v2-pro",
            "gpt-sovits-v2-pro/",
            listOf("t2s_encoder.onnx", "t2s_fsdec.onnx", "t2s_sdec.opt.onnx", "cnhubert.onnx", "sv.onnx") +
                // NPUではVITSもNPUのパッケージ(GE版)を使うため、ONNXのVITSはNPUでないときだけダウンロードする
                (if (npuModel != null) emptyList() else listOf(if (vitsGe) "vits_ge.onnx" else "vits.onnx")) +
                (if (chineseBertEnabled) listOf("chinese-roberta.onnx", "vocab.txt") else emptyList())
        )
        downloadNpuPackages()
    }

    private fun downloadNpuPackages() {
        npuModel?.let { model ->
            for (fileName in model.fileNames) {
                ModelDownloader.downloadFile(modelDirectory, ModelDownloader.npuVoiceModelSpec(fileName), downloadListener)
                    ?: error("Model download failed: $fileName")
            }
        }
    }

    /**
     * 蒸留モデル(small/base)のダウンロード。
     * t2s(encoder/fsdec/sdec)とvitsはサイズ別のファイルを使用する。
     */
    private fun downloadModelV2ProDistill(size: String) {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/gpt-sovits-v2-pro-distill",
            "gpt-sovits-v2-pro-distill/",
            listOf("t2s_encoder_distill_${size}.onnx", "t2s_fsdec_distill_${size}.onnx",
                   "t2s_sdec_distill_${size}.opt.onnx", distillVitsFileName(size))
        )
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/gpt-sovits-v2-pro",
            "gpt-sovits-v2-pro/",
            listOf("cnhubert.onnx", "sv.onnx")
        )
    }

    /**
     * Qwen3-TTS(Base版streamingモデル)のダウンロード。
     * encoderのみfp32で、BPEの語彙(vocab.json、merges.txt)はqwen3-ttsに置かれている。
     * NPUではencoder以外のグラフがNPUのパッケージにまとめられているため、encoderとパッケージだけをダウンロードする。
     */
    private fun downloadModelQwen3() {
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/qwen3-tts-streaming",
            "qwen3-tts-streaming/",
            listOf("qwen3_tts_encoder_0.6B.onnx") + if (npuModel != null) emptyList() else listOf(
                "qwen3_tts_prompt_0.6B_fp16.onnx", "qwen3_tts_codec_embedding_0.6B_fp16.onnx",
                "qwen3_tts_talker_0.6B_static_fp16.onnx", "qwen3_tts_code_predictor_0.6B_fp16.onnx",
                "qwen3_tts_decoder_window_0.6B_fp16.onnx")
        )
        downloadNpuPackages()
        downloadFiles(
            "https://storage.googleapis.com/ailia-models/qwen3-tts",
            "qwen3-tts-streaming/",
            listOf("vocab.json", "merges.txt")
        )
    }

    /** Download separately so composite samples can prepare models without loading them all into RAM. */
    fun downloadModel(listener: ModelDownloadListener? = null): Boolean {
        this.downloadListener = listener
        return try {
            Log.i(TAG, "Begin model download for $modelType")

            if (!isQwen3(modelType) || qwenHiraganaEnabled) downloadJapaneseDictionary()
            if (!isQwen3(modelType)) {
                downloadEnglishDictionary()
                downloadChineseDictionary()
                if (g2pwEnabled) downloadG2pwDictionary()
                downloadUserDictionary()
            }

            when (modelType) {
                VoiceModelType.GPT_SOVITS_V1 -> downloadModelV1()
                VoiceModelType.GPT_SOVITS_V2 -> downloadModelV2()
                VoiceModelType.GPT_SOVITS_V3 -> downloadModelV3()
                VoiceModelType.GPT_SOVITS_V2_PRO -> downloadModelV2Pro()
                VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_TINY -> downloadModelV2ProDistill("tiny")
                VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_SMALL -> downloadModelV2ProDistill("small")
                VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_BASE -> downloadModelV2ProDistill("base")
                VoiceModelType.QWEN3_TTS,
                VoiceModelType.QWEN3_TTS_STREAMING -> downloadModelQwen3()
            }

            Log.i(TAG, "End model download")
            listener?.onComplete()
            true
        } catch (e: Exception) {
            Log.e(TAG, "Voice model download failed", e)
            listener?.onError(e.message ?: "Voice model download failed")
            false
        } finally {
            this.downloadListener = null
        }
    }

    fun initializeVoice(envId: Int = -1, listener: ModelDownloadListener? = null): Boolean {
        return try {
            val downloadProgress = listener?.let { target -> object : ModelDownloadListener {
                override fun onProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) =
                    target.onProgress(fileName, bytesDownloaded, totalBytes)
                override fun onComplete() = Unit // Notify only after the engine has also been initialized.
                override fun onError(error: String) = target.onError(error)
            } }
            if (!downloadModel(downloadProgress)) return false
            if (isInitialized) {
                releaseVoice()
            }

            Log.i(TAG, "Initializing voice with envId=$envId npu=${npuModel?.label} quantization=$quantizationMode qnnGraphSwitching=$qnnGraphSwitching chineseBert=$chineseBertEnabled g2pw=$g2pwEnabled vitsGe=$vitsGe graphs=$v2ProGraphs")
            voice = AiliaVoice(envId = envId)
            if (quantizationMode == QuantizationMode.INT8) {
                voice?.setQuantizationMode(AiliaVoice.AILIA_VOICE_QUANTIZATION_INT8)
            }

            val dir = modelDirectory.absolutePath
            if (!isQwen3(modelType))
                voice?.setUserDictionaryFile(path = "${dir}/user.dict", AILIA_VOICE_DICTIONARY_TYPE_OPEN_JTALK)
            if (!isQwen3(modelType) || qwenHiraganaEnabled)
                voice?.openDictionaryFile(path = dir, dictionaryType = AILIA_VOICE_DICTIONARY_TYPE_OPEN_JTALK)
            if (!isQwen3(modelType)) {
                voice?.openDictionaryFile(path = dir, dictionaryType = AILIA_VOICE_DICTIONARY_TYPE_G2P_EN)
                voice?.openDictionaryFile(path = "${dir}/g2p_cn", dictionaryType = AILIA_VOICE_DICTIONARY_TYPE_G2P_CN)
                if (g2pwEnabled) voice?.openDictionaryFile(path = "${dir}/g2pw", dictionaryType = AILIA_VOICE_DICTIONARY_TYPE_G2PW)
            }

            when (modelType) {
                VoiceModelType.GPT_SOVITS_V1 -> {
                    voice?.openGPTSoVITSV1ModelFile(
                        encoder = "${dir}/t2s_encoder.onnx",
                        decoder1 = "${dir}/t2s_fsdec.onnx",
                        decoder2 = "${dir}/t2s_sdec.opt3.onnx",
                        wave = "${dir}/vits.onnx",
                        ssl = "${dir}/cnhubert.onnx"
                    )
                }
                VoiceModelType.GPT_SOVITS_V2 -> {
                    val v2 = "${dir}/gpt-sovits-v2"
                    voice?.openGPTSoVITSV2ModelFile(
                        encoder = "${v2}/t2s_encoder.onnx",
                        decoder1 = "${v2}/t2s_fsdec.onnx",
                        decoder2 = "${v2}/t2s_sdec.opt.onnx",
                        wave = "${v2}/vits.onnx",
                        ssl = "${v2}/cnhubert.onnx",
                        chineseBert = "${v2}/chinese-roberta.onnx",
                        vocab = "${v2}/vocab.txt"
                    )
                }
                VoiceModelType.GPT_SOVITS_V3 -> {
                    val v3 = "${dir}/gpt-sovits-v3"
                    voice?.openGPTSoVITSV3ModelFile(
                        encoder = "${v3}/t2s_encoder.onnx",
                        decoder1 = "${v3}/t2s_fsdec.onnx",
                        decoder2 = "${v3}/t2s_sdec.opt.onnx",
                        ssl = "${v3}/cnhubert.onnx",
                        vq = "${v3}/vq_model.onnx",
                        cfm = "${v3}/vq_cfm.onnx",
                        bigvgan = "${v3}/bigvgan_model.onnx",
                        chineseBert = "${v3}/chinese-roberta.onnx",
                        vocab = "${v3}/vocab.txt"
                    )
                    voice?.setSampleSteps(4)
                }
                VoiceModelType.GPT_SOVITS_V2_PRO -> {
                    val v2pro = "${dir}/gpt-sovits-v2-pro"
                    val npu = npuModel
                    if (npu?.isQnn == true && qnnGraphSwitching) voice?.setQNNGraphSwitching(true)
                    val decoders = v2ProGraphs != V2ProGraphs.REFERENCE_EXPORT
                    val referenceAnalysis = v2ProGraphs != V2ProGraphs.REFERENCE_DATA
                    // NPUのパッケージは2つのdecoderとVITSを含む。合成ではdecoder1に渡し、
                    // 参照データを作るだけのとき(decoderなし)はvitsに渡す
                    val npuPackage = npu?.let { "${v2pro}/${it.packageFileName}" }
                    voice?.openGPTSoVITSV2ProModelFile(
                        encoder = "${v2pro}/t2s_encoder.onnx",
                        decoder1 = if (!decoders) null else npuPackage ?: "${v2pro}/t2s_fsdec.onnx",
                        decoder2 = if (!decoders || npu != null) null else "${v2pro}/t2s_sdec.opt.onnx",
                        ssl = if (referenceAnalysis) "${v2pro}/cnhubert.onnx" else null,
                        vits = when {
                            npuPackage == null -> "${v2pro}/${if (vitsGe) "vits_ge.onnx" else "vits.onnx"}"
                            decoders -> null
                            else -> npuPackage
                        },
                        sv = if (referenceAnalysis) "${v2pro}/sv.onnx" else null,
                        chineseBert = if (chineseBertEnabled) "${v2pro}/chinese-roberta.onnx" else null,
                        vocab = if (chineseBertEnabled) "${v2pro}/vocab.txt" else null
                    )
                }
                VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_TINY,
                VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_SMALL,
                VoiceModelType.GPT_SOVITS_V2_PRO_DISTILL_BASE -> {
                    val size = distillModelSize(modelType)
                    val distill = "${dir}/gpt-sovits-v2-pro-distill"
                    val v2pro = "${dir}/gpt-sovits-v2-pro"
                    val decoders = v2ProGraphs != V2ProGraphs.REFERENCE_EXPORT
                    val referenceAnalysis = v2ProGraphs != V2ProGraphs.REFERENCE_DATA
                    voice?.openGPTSoVITSV2ProModelFile(
                        encoder = "${distill}/t2s_encoder_distill_${size}.onnx",
                        decoder1 = if (decoders) "${distill}/t2s_fsdec_distill_${size}.onnx" else null,
                        decoder2 = if (decoders) "${distill}/t2s_sdec_distill_${size}.opt.onnx" else null,
                        ssl = if (referenceAnalysis) "${v2pro}/cnhubert.onnx" else null,
                        vits = "${distill}/${distillVitsFileName(size)}",
                        sv = if (referenceAnalysis) "${v2pro}/sv.onnx" else null,
                        chineseBert = null,
                        vocab = null
                    )
                }
                VoiceModelType.QWEN3_TTS,
                VoiceModelType.QWEN3_TTS_STREAMING -> {
                    // ailia SDK 1.7.0以降とailia Tokenizer 1.7.0以降が必要
                    val qwen3 = "${dir}/qwen3-tts-streaming"
                    val npu = npuModel
                    if (npu?.isQnn == true && qnnGraphSwitching) voice?.setQNNGraphSwitching(true)
                    // NPUのパッケージはencoder以外のグラフを含むため、decoderに渡して残りはnullにする
                    fun onnx(name: String) = if (npu == null) "${qwen3}/$name" else null
                    voice?.openQwen3TTSModelFile(
                        encoder = "${qwen3}/qwen3_tts_encoder_0.6B.onnx",
                        prompt = onnx("qwen3_tts_prompt_0.6B_fp16.onnx"),
                        codecEmbedding = onnx("qwen3_tts_codec_embedding_0.6B_fp16.onnx"),
                        talker = onnx("qwen3_tts_talker_0.6B_static_fp16.onnx"),
                        codePredictor = onnx("qwen3_tts_code_predictor_0.6B_fp16.onnx"),
                        decoder = npu?.let { "${qwen3}/${it.packageFileName}" } ?: "${qwen3}/qwen3_tts_decoder_window_0.6B_fp16.onnx",
                        vocab = "${qwen3}/vocab.json",
                        merges = "${qwen3}/merges.txt"
                    )
                }
            }

            isInitialized = true
            Log.i(TAG, "Voice initialized successfully with $modelType")
            listener?.onComplete()
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize voice: ${e.javaClass.name}: ${e.message}")
            listener?.onError(e.message ?: "Unknown error")
            releaseVoice()
            false
        }
    }

    fun releaseVoice() {
        releaseAudioTrack()
        try {
            voice?.close()
        } catch (e: Exception) {
            Log.e(TAG, "Error releasing voice: ${e.javaClass.name}: ${e.message}")
        } finally {
            voice = null
            isInitialized = false
            Log.i(TAG, "Voice released")
        }
    }

    private fun g2pTypeForLang(lang: String): Int {
        return when (lang) {
            "en" -> AILIA_VOICE_G2P_TYPE_GPT_SOVITS_EN
            "zh" -> AILIA_VOICE_G2P_TYPE_GPT_SOVITS_ZH
            else -> AILIA_VOICE_G2P_TYPE_GPT_SOVITS_JA
        }
    }

    fun textToSpeech(audio: FloatArray, channels: Int, sampleRate: Int, refText: String, refLang: String, text: String, textLang: String, autoPlay: Boolean = true) : Long {
        lastAudioData = null
        if (!setReferenceAudio(audio, channels, sampleRate, refText, refLang)) return -1
        return synthesizeText(text, textLang, autoPlay)
    }

    /** Set once after initialization, then use synthesizeText repeatedly with the same reference. */
    fun setReferenceAudio(audio: FloatArray, channels: Int, sampleRate: Int, refText: String, refLang: String): Boolean {
        val engine = voice ?: return false
        return try {
            // Qwen3-TTSはG2Pを通さず、参照音声の読み上げ内容をそのまま与える
            val refG2pText = if (isQwen3(modelType)) refText else engine.g2p(refText, g2pTypeForLang(refLang))
            Log.d(TAG, "Ref text: $refText")
            Log.d(TAG, "Ref Features: $refG2pText")
            engine.setReferenceAudio(audio, audio.size * 4, channels, sampleRate, refG2pText)
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to set reference audio", e)
            false
        }
    }

    /** [setReferenceAudio]で解析した参照データを返す。V2-ProではGE版のVITSが必要。 */
    fun getReferenceData(): ByteArray = checkNotNull(voice) { "Voice model not initialized" }.getReferenceData()

    /** [getReferenceData]の参照データを参照として設定する。 */
    fun setReferenceData(data: ByteArray) {
        checkNotNull(voice) { "Voice model not initialized" }.setReferenceData(data)
    }

    /** Synthesize using the reference already configured on this voice instance. */
    fun synthesizeText(text: String, textLang: String, autoPlay: Boolean = true,
                       checkActive: () -> Unit = {}): Long {
        Log.d(TAG, "Starting ailia Voice JNI sample ($modelType)")
        lastAudioData = null
        lastFirstAudioTimeMs = -1
        if (voice == null) return -1
        if (modelType == VoiceModelType.QWEN3_TTS_STREAMING) {
            return synthesizeStreaming(text, textLang, autoPlay, simulateDeltas = true, checkActive = checkActive)
        }
        try {
            val g2pText = if (isQwen3(modelType)) {
                // Qwen3-TTSはG2Pの代わりに言語("ja"、"en"など)を指定し、テキストをそのまま与える
                voice?.setLanguage(textLang)
                text
            } else {
                voice?.g2p(text, g2pTypeForLang(textLang))!!
            }
            Log.d(TAG, "Text: $text")
            Log.d(TAG, "Features: $g2pText")

            Log.d(TAG, "Inference run")
            val startTime = System.nanoTime()
            val inferenceResult: AiliaVoice.AudioData = voice?.synthesizeVoice(g2pText)!!
            val endTime = System.nanoTime()
            Log.d(TAG, "Inference result samples ${inferenceResult.data.size} channels ${inferenceResult.channels} sampleRate ${inferenceResult.samplingRate}")
            lastAudioData = inferenceResult.data
            lastAudioChannels = inferenceResult.channels
            lastAudioSampleRate = inferenceResult.samplingRate
            checkActive()
            if (autoPlay) playAudio(inferenceResult.data, inferenceResult.channels, inferenceResult.samplingRate)
            return (endTime - startTime) / 1000000
        } catch (e: java.util.concurrent.CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Exception during sample execution", e)
        }
        return -1
    }

    internal fun qwenReading(phrase: String, checkActive: () -> Unit = {}): String {
        val engine = checkNotNull(voice)
        return qwenHiraganaReading(phrase) {
            checkActive()
            engine.extractFullContext(it)
        }
    }

    /** One Qwen3-TTS stream per response. All calls, including the input callback, run on the voice owner. */
    internal fun streamQwen3(
        language: String,
        nextText: () -> String?,
        checkActive: () -> Unit,
        onAudio: (AudioUtil.WavFileData) -> Unit,
    ) {
        val engine = checkNotNull(voice)
        check(modelType == VoiceModelType.QWEN3_TTS_STREAMING)
        checkActive()
        engine.setLanguage(language)
        val phrases = if (qwenHiraganaEnabled && language != "en") qwenPhrases(nextText).iterator() else null
        engine.streamingStart()
        try {
            while (true) {
                checkActive()
                val delta = when {
                    phrases == null -> nextText()
                    phrases.hasNext() -> qwenReading(phrases.next(), checkActive)
                    else -> null
                }
                checkActive()
                // The library handles sentence boundaries. Flush only at the end of the entire response.
                if (delta == null) engine.streamingFlush() else engine.streamingPushText(delta)
                do {
                    checkActive()
                    val result = engine.streamingCompute()
                    checkActive()
                    if (result.eosNotReached) Log.w(TAG, "Qwen3-TTS reached its token limit")
                    val audio = result.audio
                    if (audio.data.isNotEmpty()) {
                        onAudio(AudioUtil.WavFileData(audio.samplingRate, audio.channels, audio.data))
                    }
                } while (result.more)
                if (delta == null) break
            }
        } finally {
            // Discard pending text on cancellation before the same instance handles another turn.
            engine.streamingEnd()
        }
    }

    /** The standalone demo has the complete text, so simulate incoming deltas by code point. */
    internal fun synthesizeStreaming(text: String, textLang: String, autoPlay: Boolean,
                                     simulateDeltas: Boolean = false, checkActive: () -> Unit = {}): Long {
        lastFirstAudioTimeMs = -1
        releaseAudioTrack()
        val player = if (autoPlay) {
            StreamingAudioPlayer(AiliaVoice.QWEN3_TTS_SAMPLING_RATE, 1).also { streamingPlayer = it }
        } else null
        val chunks = ArrayList<FloatArray>()
        val startTime = System.nanoTime()
        var pos = 0
        fun nextDelta(): String? {
            if (pos == text.length) return null
            val start = pos
            if (!simulateDeltas) pos = text.length // A complete Voice Agent test query.
            else repeat(2) { if (pos < text.length) pos += Character.charCount(text.codePointAt(pos)) }
            return text.substring(start, pos)
        }
        try {
            streamQwen3(textLang, ::nextDelta, checkActive) { audio ->
                if (lastFirstAudioTimeMs < 0) lastFirstAudioTimeMs = (System.nanoTime() - startTime) / 1000000
                chunks.add(audio.audioData)
                lastAudioChannels = audio.channels
                lastAudioSampleRate = audio.sampleRate
                player?.write(audio.audioData)
            }
        } catch (e: java.util.concurrent.CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Exception during streaming", e)
            releaseAudioTrack()
            return -1
        } finally {
            player?.finish()
        }
        if (chunks.isEmpty()) return -1
        val pcm = FloatArray(chunks.sumOf { it.size })
        var offset = 0
        for (chunk in chunks) {
            chunk.copyInto(pcm, offset)
            offset += chunk.size
        }
        lastAudioData = pcm
        Log.d(TAG, "Streaming result samples ${pcm.size} first audio ${lastFirstAudioTimeMs}ms")
        return (System.nanoTime() - startTime) / 1000000
    }

    fun playAudio(waveBuffer: FloatArray, channels: Int, samplingRate: Int) {
        try {
            releaseAudioTrack()
            val channelConfig = if (channels == 1)
                AudioFormat.CHANNEL_OUT_MONO
            else
                AudioFormat.CHANNEL_OUT_STEREO

            val pcm16 = ShortArray(waveBuffer.size) { i ->
                (waveBuffer[i].coerceIn(-1.0f, 1.0f) * Short.MAX_VALUE).roundToInt().toShort()
            }

            val minBuffer = AudioTrack.getMinBufferSize(
                samplingRate,
                channelConfig,
                AudioFormat.ENCODING_PCM_16BIT
            )
            val bufferSize = maxOf(minBuffer, pcm16.size * 2)

            val track = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(samplingRate)
                            .setChannelMask(channelConfig)
                            .build()
                    )
                    .setTransferMode(AudioTrack.MODE_STATIC)
                    .setBufferSizeInBytes(bufferSize)
                    .build()
            } else {
                @Suppress("DEPRECATION")
                AudioTrack(
                    AudioManager.STREAM_MUSIC,
                    samplingRate,
                    channelConfig,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferSize,
                    AudioTrack.MODE_STATIC,
                )
            }
            audioTrack = track

            val written = track.write(pcm16, 0, pcm16.size)
            Log.d(TAG, "Wrote $written samples")
            check(written == pcm16.size) { "AudioTrack write failed: $written/${pcm16.size}" }
            track.setVolume(1.0f)
            track.setNotificationMarkerPosition(pcm16.size / channels.coerceAtLeast(1))
            track.setPlaybackPositionUpdateListener(object : AudioTrack.OnPlaybackPositionUpdateListener {
                override fun onMarkerReached(completedTrack: AudioTrack?) {
                    Log.d(TAG, "Track Finish")
                    if (audioTrack === completedTrack) releaseAudioTrack()
                }

                override fun onPeriodicNotification(completedTrack: AudioTrack?) {}
            })
            track.play()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to play wave: ${e.message}", e)
            releaseAudioTrack()
        }
    }

    @Synchronized
    private fun releaseAudioTrack() {
        streamingPlayer?.stop()
        streamingPlayer = null
        val track = audioTrack ?: return
        audioTrack = null
        try {
            if (track.playState == AudioTrack.PLAYSTATE_PLAYING) track.stop()
        } catch (e: Exception) {
            Log.w(TAG, "Failed to stop AudioTrack: ${e.message}")
        }
        try {
            track.release()
        } catch (e: Exception) {
            Log.w(TAG, "Failed to release AudioTrack: ${e.message}")
        }
    }
}

/**
 * ストリーミングで生成された音声をAudioTrack(MODE_STREAM)で順に再生する。
 *
 * AudioTrackへの書き込みは再生が追いつくまで待つため、音声の生成を止めないように専用のスレッドで書き込む。
 */
private class StreamingAudioPlayer(sampleRate: Int, private val channels: Int) {
    companion object {
        private const val TAG = "AILIA_Main"
    }

    private val queue = LinkedBlockingQueue<ShortArray>()
    private val track: AudioTrack
    private val thread: Thread
    @Volatile private var stopped = false
    private val lock = Any()
    private var released = false

    init {
        val channelConfig = if (channels == 1) AudioFormat.CHANNEL_OUT_MONO else AudioFormat.CHANNEL_OUT_STEREO
        val minBuffer = AudioTrack.getMinBufferSize(sampleRate, channelConfig, AudioFormat.ENCODING_PCM_16BIT)
        val bufferSize = maxOf(minBuffer, sampleRate * channels * 2 / 4) // 0.25秒以上
        track = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(sampleRate)
                        .setChannelMask(channelConfig)
                        .build()
                )
                .setTransferMode(AudioTrack.MODE_STREAM)
                .setBufferSizeInBytes(bufferSize)
                .build()
        } else {
            @Suppress("DEPRECATION")
            AudioTrack(
                AudioManager.STREAM_MUSIC,
                sampleRate,
                channelConfig,
                AudioFormat.ENCODING_PCM_16BIT,
                bufferSize,
                AudioTrack.MODE_STREAM,
            )
        }
        track.play()
        thread = Thread({ run() }, "ailia-voice-streaming").apply { start() }
    }

    /** 生成された音声を再生キューに追加する。 */
    fun write(pcm: FloatArray) {
        if (stopped || pcm.isEmpty()) return
        queue.put(ShortArray(pcm.size) { i -> (pcm[i].coerceIn(-1.0f, 1.0f) * Short.MAX_VALUE).roundToInt().toShort() })
    }

    /** 追加した音声を再生し終えたら解放する。すぐに戻る。 */
    fun finish() {
        queue.put(ShortArray(0))
    }

    /** 再生を止めて解放する。 */
    fun stop() {
        stopped = true
        queue.put(ShortArray(0))
        synchronized(lock) {
            if (released) return
            try {
                // 書き込み中のスレッドを止めるため、残りの音声を破棄する
                track.pause()
                track.flush()
            } catch (e: Exception) {
                Log.w(TAG, "Failed to stop streaming AudioTrack: ${e.message}")
            }
        }
    }

    private fun run() {
        var writtenFrames = 0L
        try {
            while (!stopped) {
                val data = queue.take()
                if (data.isEmpty()) break
                var offset = 0
                while (offset < data.size && !stopped) {
                    val written = track.write(data, offset, data.size - offset)
                    check(written >= 0) { "AudioTrack write failed: $written" }
                    offset += written
                }
                writtenFrames += data.size / channels
            }
            // 書き込んだ音声を再生し終えるまで待つ
            while (!stopped && track.playbackHeadPosition < writtenFrames) {
                Thread.sleep(20)
            }
        } catch (e: InterruptedException) {
            Thread.currentThread().interrupt()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to play streaming audio: ${e.message}", e)
        } finally {
            synchronized(lock) {
                try {
                    track.stop()
                } catch (e: Exception) {
                    Log.w(TAG, "Failed to stop streaming AudioTrack: ${e.message}")
                }
                track.release()
                released = true
            }
        }
    }
}
