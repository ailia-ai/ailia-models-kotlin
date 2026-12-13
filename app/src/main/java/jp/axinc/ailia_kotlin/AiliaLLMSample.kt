package jp.axinc.ailia_kotlin

import android.content.Context
import android.util.Log
import axip.ailia_llm.AiliaLLM
import axip.ailia_llm.AiliaLLMChatMessage
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Available LLM models (URLs follow ailia-models-flutter: /gemma/<fileName>).
 *
 * @property mmprojFileName CPU(GGUF)で画像/音声を入力するためのmmproj。対応しないモデルはnull。
 * @property mtpFileName CPU(GGUF)でMTPに使うAssistant(ドラフトモデル)。対応しないモデルはnull。
 */
enum class LLMModelType(
    val displayName: String,
    val fileName: String,
    val mmprojFileName: String? = null,
    val mtpFileName: String? = null,
) {
    GEMMA_4_E2B(
        "Gemma 4 E2B", "gemma-4-E2B-it-Q4_K_M.gguf", "gemma-4-E2B-it-mmproj-F16.gguf",
        "mtp-gemma-4-E2B-it-Q4_0.gguf",
    ),
    GEMMA_4_E4B(
        "Gemma 4 E4B", "gemma-4-E4B-it-Q4_K_M.gguf", "gemma-4-E4B-it-mmproj-F16.gguf",
        "mtp-gemma-4-E4B-it-Q4_0.gguf",
    ),
    GEMMA_2_2B("Gemma 2 2B", "gemma-2-2b-it-Q4_K_M.gguf"),
    ;

    companion object {
        /** VLM / ALM / ToolUseで選べるモデル(画像・音声入力とツール呼び出しに対応するGemma 4)。 */
        val GEMMA_4_MODELS = listOf(GEMMA_4_E2B, GEMMA_4_E4B)
    }
}

/**
 * LLMの実行バックエンド。
 * [NPU]はQualcomm端末ではQNN(.qnn)、MediaTek端末ではNeuron Adapter(.neuron)を使う([LlmNpu])。
 */
enum class LLMBackend {
    CPU,
    NPU;

    /** 選択肢に表示する名前(例: "QNN (NPU)"、"Neuron (NPU)")。 */
    val displayName: String
        get() = when (this) {
            CPU -> "CPU"
            NPU -> "${LlmNpu.backendName} (NPU)"
        }
}

/**
 * MTP(Multi-Token Prediction)のAssistant(ドラフトモデル)の取得と有効化。
 *
 * Assistantが次の数トークンを予想し、本体がまとめて検証することでDecodeを高速化する。
 * 本体を開いた後、最初のプロンプト設定より前に1回だけ[open]を呼び出す。
 */
object LLMMtp {
    private const val TAG = "LLMMtp"

    /** Assistantが1回に生成する候補トークン数。QNNは1〜3に対応する。 */
    const val N_DRAFT = 3

    /** モデル/バックエンドに対応するAssistantのファイル名。MTPに対応しない組み合わせではnull。 */
    fun assistantFileName(modelType: LLMModelType, backend: LLMBackend): String? = when (backend) {
        LLMBackend.CPU -> modelType.mtpFileName
        LLMBackend.NPU -> LlmNpu.mtpAssistantFileName(modelType)
    }

    fun download(
        context: Context,
        fileName: String,
        backend: LLMBackend,
        listener: ModelDownloader.DownloadListener?,
    ): java.io.File? = when (backend) {
        LLMBackend.CPU -> ModelDownloader.downloadLLMModel(context, fileName, listener)
        LLMBackend.NPU -> ModelDownloader.downloadNpuLLMModel(context, fileName, listener)
    }

    fun isDownloaded(context: Context, fileName: String, backend: LLMBackend): Boolean = when (backend) {
        LLMBackend.CPU -> ModelDownloader.isLLMModelDownloaded(context, fileName)
        LLMBackend.NPU -> ModelDownloader.isNpuLLMModelDownloaded(context, fileName)
    }

    /**
     * Assistantを開いてMTPを有効にする。
     * 失敗してもMTPが有効にならないだけで通常の生成は続けられるため、例外は投げずにfalseを返す。
     */
    fun open(llm: AiliaLLM, path: String): Boolean = try {
        llm.openMtpModel(path, N_DRAFT)
        Log.i(TAG, "MTP enabled: $path (n_draft=$N_DRAFT)")
        true
    } catch (e: Exception) {
        Log.w(TAG, "Failed to enable MTP, falling back to normal decoding: ${e.message}", e)
        false
    }
}

/**
 * 1回の生成で計測したPrefill / Decodeの性能。
 *
 * Prefillは最初のgenerate()呼び出しで実行されるため、PPS(prefill tokens/s)は
 * 「プロンプトのトークン数 / 最初のgenerate()の時間」で求める。
 */
data class LLMPerformance(
    val promptTokens: Int,
    val prefillMs: Long,
    val generatedTokens: Int,
    val decodeMs: Long,
) {
    /** Prefillスループット (tokens/s)。 */
    val prefillTokensPerSecond: Double =
        if (prefillMs > 0) promptTokens * 1000.0 / prefillMs else 0.0

    /** Decodeスループット (tokens/s)。最初のトークンはPrefillに含めるため除外する。 */
    val decodeTokensPerSecond: Double =
        if (decodeMs > 0) generatedTokens * 1000.0 / decodeMs else 0.0

    /** UIに表示する1行のサマリ。 */
    fun summary(): String = String.format(
        java.util.Locale.ROOT,
        "Prefill %d tokens %.2f tokens/s (%d ms) / Decode %d tokens %.2f tokens/s",
        promptTokens, prefillTokensPerSecond, prefillMs, generatedTokens, decodeTokensPerSecond,
    )
}

/**
 * Sample class demonstrating ailia LLM inference for text generation.
 */
class AiliaLLMSample {
    private var llm: AiliaLLM? = null
    private var isInitialized = false
    private var lastResult: String = ""
    private var modelPath: String? = null
    /** 直近の生成で計測したPrefill / Decodeの性能。 */
    var lastPerformance: LLMPerformance? = null
        private set
    private val conversationHistory = mutableListOf<AiliaLLMChatMessage>()
    private val cancelRequested = AtomicBoolean(false)

    var modelType: LLMModelType = LLMModelType.GEMMA_4_E2B
    var backend: LLMBackend = LLMBackend.CPU

    /** MTPを使うか。Assistantのないモデル(Gemma 2など)では無視する。 */
    var mtpEnabled: Boolean = true

    /** QNNのGraph Switchingを使うか。nullなら端末と画面の種類ごとの既定値([QnnSupport.defaultLlmQnnGraphSwitching])。 */
    var qnnGraphSwitching: Boolean? = null

    /** 初期化時にMTPを有効にできたか。 */
    var isMtpActive: Boolean = false
        private set

    /** ダウンロード中のファイル名。進捗表示に使う。 */
    @Volatile
    var downloadingFileName: String? = null
        private set

    /** 直前の[initialize]でモデルのダウンロードに失敗した理由。失敗していなければnull。 */
    @Volatile
    var downloadError: String? = null
        private set

    companion object {
        private const val TAG = "AiliaLLMSample"
        private const val N_CTX = 8192 // Context window size
        // NPUモデル(.qnn/.neuron)はコンテキスト長が変換時に固定されるため、0を指定してモデル内の値を使う
        private const val N_CTX_NPU = 0
        private const val MAX_GENERATION_STEPS = 4096
    }

    interface LLMListener {
        fun onToken(token: String)
        fun onComplete(fullResponse: String)
        fun onError(error: String)
    }

    /**
     * Downloads and initializes the selected LLM model ([modelType]).
     * This is a blocking operation that should be called on a background thread.
     *
     * @param context The Android context
     * @param progressListener Optional listener for download progress
     * @return true if initialization succeeded, false otherwise
     */
    fun initialize(
        context: Context,
        progressListener: ModelDownloader.DownloadListener? = null
    ): Boolean {
        downloadError = null
        val listener = ModelDownloader.recordingErrors(progressListener) { downloadError = it }
        return try {
            if (isInitialized) {
                release()
            }

            val npuFileName = npuFileNameOrNull()
            if (backend == LLMBackend.NPU && npuFileName == null) {
                Log.e(TAG, "NPU model is not available for ${modelType.displayName} on ${LlmNpu.socName}")
                return false
            }

            val fileName = npuFileName ?: modelType.fileName
            Log.i(TAG, "Downloading ${modelType.displayName} model ($fileName) for ${backend.displayName}...")
            downloadingFileName = fileName
            val modelFile = if (npuFileName != null) {
                ModelDownloader.downloadNpuLLMModel(context, npuFileName, listener)
            } else {
                ModelDownloader.downloadLLMModel(context, modelType.fileName, listener)
            }
            if (modelFile == null) {
                Log.e(TAG, "Failed to download model")
                downloadError = downloadError ?: "Failed to download $fileName"
                return false
            }
            modelPath = modelFile.absolutePath

            val mtpFileName = mtpFileNameOrNull()
            val mtpFile = mtpFileName?.let {
                Log.i(TAG, "Downloading MTP assistant ($it) for ${backend.displayName}...")
                downloadingFileName = it
                LLMMtp.download(context, it, backend, listener)
            }
            if (mtpFileName != null && mtpFile == null) {
                Log.e(TAG, "Failed to download MTP assistant")
                downloadError = downloadError ?: "Failed to download $mtpFileName"
                return false
            }

            // mmprojは後から開けないため、LLM系のどの画面でも使えるよう常に開く
            val projectorFileName = SharedLLM.projectorFileName(modelType, backend)
            val projectorFile = projectorFileName?.let {
                Log.i(TAG, "Downloading multimodal projector ($it) for ${backend.displayName}...")
                downloadingFileName = it
                SharedLLM.download(context, it, backend, listener)
            }
            if (projectorFileName != null && projectorFile == null) {
                Log.e(TAG, "Failed to download multimodal projector")
                downloadError = downloadError ?: "Failed to download $projectorFileName"
                return false
            }

            llm = SharedLLM.acquire(
                SharedLLM.Config(
                    modelPath = modelPath!!,
                    nCtx = if (npuFileName != null) N_CTX_NPU else N_CTX,
                    mtpPath = mtpFile?.absolutePath,
                    projectorPath = projectorFile?.absolutePath,
                    backend = backend,
                    qnnGraphSwitching = SharedLLM.qnnGraphSwitching(backend, qnnGraphSwitching, mediaInput = false),
                )
            )
            isMtpActive = SharedLLM.isMtpActive

            // Add system prompt
            conversationHistory.clear()
            conversationHistory.add(AiliaLLMChatMessage("system", "You are a helpful assistant. Keep your responses brief and concise."))

            isInitialized = true
            Log.i(TAG, "LLM initialized successfully. Context size: ${llm!!.getContextSize()}")
            true

        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize LLM: ${e.message}", e)
            release()
            false
        }
    }

    /**
     * Checks if the model is already downloaded.
     */
    fun isModelDownloaded(context: Context): Boolean {
        val npuFileName = npuFileNameOrNull()
        val modelDownloaded = if (npuFileName != null) {
            ModelDownloader.isNpuLLMModelDownloaded(context, npuFileName)
        } else {
            ModelDownloader.isLLMModelDownloaded(context, modelType.fileName)
        }
        val mtpDownloaded = mtpFileNameOrNull()?.let { LLMMtp.isDownloaded(context, it, backend) } ?: true
        val projectorDownloaded = SharedLLM.projectorFileName(modelType, backend)
            ?.let { SharedLLM.isDownloaded(context, it, backend) } ?: true
        return modelDownloaded && mtpDownloaded && projectorDownloaded
    }

    /**
     * PPS計測用の評価テキストを作る。
     * モデルが初期化済みならモデルのトークナイザで正確なトークン数に合わせる。
     */
    fun buildBenchmarkPrompt(
        context: Context,
        targetTokens: Int = BenchmarkPrompt.DEFAULT_TARGET_TOKENS,
    ): BenchmarkPrompt.Result {
        val model = llm.takeIf { isInitialized } ?: return BenchmarkPrompt.build(context, targetTokens)
        return BenchmarkPrompt.build(context, targetTokens) { text -> model.getTokenCount(text) }
    }

    /** 現在のバックエンド/モデルでダウンロードするモデルファイル名。 */
    fun modelFileName(): String = npuFileNameOrNull() ?: modelType.fileName

    /** NPUを選択している場合のNPUモデル(.qnn/.neuron)のファイル名。CPU時や未対応の組み合わせではnull。 */
    private fun npuFileNameOrNull(): String? =
        if (backend == LLMBackend.NPU) LlmNpu.modelFileName(modelType) else null

    /** MTPを使う場合のAssistantのファイル名。MTP無効時や対応しないモデルではnull。 */
    private fun mtpFileNameOrNull(): String? =
        if (mtpEnabled) LLMMtp.assistantFileName(modelType, backend) else null

    /**
     * Generates a response for the given user input.
     * This is a blocking operation that should be called on a background thread.
     *
     * @param userInput The user's message
     * @param listener Optional listener for streaming tokens
     * @return The processing time in milliseconds
     */
    fun chat(userInput: String, listener: LLMListener? = null): Long {
        if (!isInitialized || llm == null) {
            Log.e(TAG, "LLM not initialized")
            listener?.onError("LLM not initialized")
            return -1
        }

        val historySizeBeforeRequest = conversationHistory.size
        return try {
            cancelRequested.set(false)
            lastPerformance = null
            val startTime = System.nanoTime()

            // Add user message to conversation history
            conversationHistory.add(AiliaLLMChatMessage("user", userInput))

            // モデルは他の画面と共有しているため、この画面の設定を毎回設定し直す
            llm!!.setSamplingParams(40, 0.9f, 0.4f, 1234)
            llm!!.setTools(null)
            llm!!.setThinking(false)

            // Set the prompt
            llm!!.setPrompt(conversationHistory.toTypedArray())
            val promptTokens = llm!!.getPromptTokenCount()

            // Generate response token by token
            val responseBuilder = StringBuilder()
            var done = false
            var generationSteps = 0
            // Prefillは最初のgenerate()で実行されるため、その時間を分けて計測する
            var prefillNanos = 0L
            var decodeStartNanos = 0L

            while (!done && !cancelRequested.get() && generationSteps < MAX_GENERATION_STEPS) {
                val stepStart = System.nanoTime()
                done = llm!!.generate()
                if (generationSteps == 0) {
                    prefillNanos = System.nanoTime() - stepStart
                    decodeStartNanos = System.nanoTime()
                }
                generationSteps++
                val token = llm!!.getDeltaText()
                if (token.isNotEmpty()) {
                    responseBuilder.append(token)
                    listener?.onToken(token)
                }
            }
            val decodeNanos = if (decodeStartNanos > 0) System.nanoTime() - decodeStartNanos else 0L

            if (cancelRequested.get()) {
                // 中断した回も画面に残るため、途中までの応答を履歴に積んで次の発言の文脈にする。
                // 何も生成していなければ送信前の状態に戻す
                val partialResponse = responseBuilder.toString()
                if (partialResponse.isEmpty()) {
                    while (conversationHistory.size > historySizeBeforeRequest) conversationHistory.removeAt(conversationHistory.lastIndex)
                } else {
                    conversationHistory.add(AiliaLLMChatMessage("assistant", partialResponse))
                }
                listener?.onError("Generation cancelled")
                return -1
            }
            if (!done) {
                while (conversationHistory.size > historySizeBeforeRequest) conversationHistory.removeAt(conversationHistory.lastIndex)
                listener?.onError("Generation stopped after $MAX_GENERATION_STEPS steps")
                return -1
            }

            val fullResponse = responseBuilder.toString()
            lastResult = fullResponse

            // Add assistant response to conversation history
            conversationHistory.add(AiliaLLMChatMessage("assistant", fullResponse))

            val endTime = System.nanoTime()
            val processingTime = (endTime - startTime) / 1000000

            val performance = LLMPerformance(
                promptTokens = promptTokens,
                prefillMs = prefillNanos / 1000000,
                // 最初のトークンはPrefillに含まれるため、Decodeのトークン数から除く
                generatedTokens = (generationSteps - 1).coerceAtLeast(0),
                decodeMs = decodeNanos / 1000000,
            )
            lastPerformance = performance

            listener?.onComplete(fullResponse)
            Log.i(TAG, "Chat completed in ${processingTime}ms. ${performance.summary()}")
            Log.i(TAG, "Response: $fullResponse")

            processingTime

        } catch (e: Exception) {
            while (conversationHistory.size > historySizeBeforeRequest) conversationHistory.removeAt(conversationHistory.lastIndex)
            Log.e(TAG, "Failed to generate response: ${e.message}", e)
            listener?.onError("Failed to generate: ${e.message}")
            -1
        }
    }

    /** Requests the blocking generation loop to stop at the next token boundary. */
    fun cancelGeneration() {
        cancelRequested.set(true)
    }

    /**
     * Clears the conversation history and resets the context.
     */
    fun clearHistory() {
        conversationHistory.clear()
        conversationHistory.add(AiliaLLMChatMessage("system", "You are a helpful assistant."))
        Log.i(TAG, "Conversation history cleared")
    }

    /**
     * Gets the last generated response.
     */
    fun getLastResult(): String {
        return lastResult
    }

    /**
     * Gets the number of backends available.
     */
    fun getBackendCount(): Int {
        return try {
            AiliaLLM.getBackendCount()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to get backend count: ${e.message}")
            0
        }
    }

    /**
     * Gets the name of a backend by index.
     */
    fun getBackendName(index: Int): String {
        return try {
            AiliaLLM.getBackendName(index)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to get backend name: ${e.message}")
            "Unknown"
        }
    }

    /**
     * この画面の会話を破棄する。モデル自体は[SharedLLM]が保持し、他のLLM系の画面と使い回す。
     */
    fun release() {
        cancelGeneration()
        llm = null
        isInitialized = false
        isMtpActive = false
        modelPath = null
        conversationHistory.clear()
        Log.i(TAG, "LLM released")
    }
}
