package jp.axinc.ailia_kotlin

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.util.Base64
import android.util.Log
import androidx.exifinterface.media.ExifInterface
import axip.ailia_llm.AiliaLLM
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CancellationException
import java.util.concurrent.ExecutionException
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

/**
 * Owns downloads, inference and conversation history. Call only on the session's model executor.
 * Each native model is opened and closed on its owning thread. Qwen has a dedicated streaming worker.
 */
internal class VoiceAgentModels(private val context: Context) {
    private val speech = AiliaSpeechSample(ModelDownloader.modelDirectory(context))
    private var llm: AiliaLLM? = null
    private var speechTurn: VoiceAgentSpeechTurn? = null
    private lateinit var config: AiliaVoiceAgentSample.Config
    private lateinit var llmModelFile: File
    /** Gemmaの画像エンコーダ。写真ツールを使えない端末([QnnSupport.voiceAgentPhotoSupported])ではnull。 */
    private var projectorFile: File? = null
    private var mtpModelFile: File? = null
    // Each entry is one complete voice turn, including tool calls/results and captured images.
    private val history = mutableListOf<MutableList<JSONObject>>()
    private val tools = VoiceAgentTools()

    private var residentVoice: AiliaVoiceSample? = null
    private val residentVoiceLock = Any()
    // Qwen streaming calls, reference setup and QNN open/close must all use the same thread.
    private var qwenExecutor: ExecutorService? = null

    private fun <T> onVoiceThread(action: () -> T): T {
        val executor = qwenExecutor ?: return action()
        return try {
            executor.submit<T> { action() }.get()
        } catch (e: ExecutionException) {
            throw e.cause ?: e
        }
    }

    /** Returns the actual context capacity after the model has opened. */
    fun prepare(config: AiliaVoiceAgentSample.Config, checkActive: () -> Unit,
                onDownload: (String, Long, Long) -> Unit): Int {
        this.config = config
        val progress = object : ModelDownloadListener {
            override fun onProgress(fileName: String, bytesDownloaded: Long, totalBytes: Long) {
                checkActive()
                onDownload(fileName, bytesDownloaded, totalBytes)
            }
            override fun onComplete() = Unit
            override fun onError(error: String) { checkActive(); error(error) }
        }
        checkActive()
        speech.currentModelType = config.speechModelType
        speech.useNpu = config.speechNpu
        speech.quantizationMode = config.speechQuantization
        // 設定画面のGraph SwitchingはSpeechとLLMの両方に適用する(E4Bや一部の端末ではHTPのメモリが不足するため)
        speech.qnnGraphSwitching = config.qnnGraphSwitching
        speech.language = config.speechLanguage
        check(speech.downloadModel(listener = progress)) { "Whisperモデルのダウンロードに失敗しました" }
        checkActive()

        val modelType = config.llmModelType
        val npuFile = if (config.llmBackend == LLMBackend.NPU) {
            checkNotNull(LlmNpu.modelFileName(modelType)) { "この端末ではGemmaをNPUで実行できません" }
        } else null
        val fileName = npuFile ?: modelType.fileName
        fun llmProgress(name: String) = object : ModelDownloader.DownloadListener {
            override fun onProgress(bytesDownloaded: Long, totalBytes: Long) = progress.onProgress(name, bytesDownloaded, totalBytes)
            override fun onComplete(file: File) = Unit
            override fun onError(error: String) = progress.onError(error)
        }
        val modelFile = if (npuFile != null) ModelDownloader.downloadNpuLLMModel(context, fileName, llmProgress(fileName))
            else ModelDownloader.downloadLLMModel(context, fileName, llmProgress(fileName))
        checkActive()
        llmModelFile = checkNotNull(modelFile) { "Gemmaモデルのダウンロードに失敗しました" }

        tools.photoEnabled = config.voiceMode == AiliaVoiceAgentSample.VoiceMode.AGENT &&
            QnnSupport.voiceAgentPhotoSupported(config.llmBackend)
        projectorFile = if (tools.photoEnabled) {
            val projectorName = checkNotNull(SharedLLM.projectorFileName(modelType, config.llmBackend)) {
                "このモデルでは画像入力を使用できません"
            }
            checkNotNull(SharedLLM.download(context, projectorName, config.llmBackend, llmProgress(projectorName))) {
                "画像エンコーダのダウンロードに失敗しました"
            }
        } else {
            Log.i("VoiceAgent", "Photo tool disabled; not opening the image encoder")
            null
        }
        checkActive()

        val mtpName = if (config.mtpEnabled) LLMMtp.assistantFileName(modelType, config.llmBackend) else null
        mtpModelFile = mtpName?.let { name ->
            checkNotNull(LLMMtp.download(context, name, config.llmBackend, llmProgress(name))) {
                "MTP Assistantのダウンロードに失敗しました"
            }
        }
        checkActive()

        // QNNではGraph Switchingの設定にかかわらず、音声モデルより先にGemmaとMTP Assistantを開く。
        if (LlmNpu.isQnn(config.llmBackend)) {
            val model = openLlm(checkActive)
            // 常駐させる場合のみ、Assistantを開かないときの初回復元を1トークンの生成で済ませる。
            if (!config.qnnGraphSwitching && mtpModelFile == null) {
                val start = System.nanoTime()
                model.setThinking(false)
                model.setPromptJson("""[{"role":"user","content":"Hi"}]""")
                checkActive()
                // 1トークンだけ生成し、履歴や音声には渡さない。実際の会話ではプロンプト全体を設定し直す。
                model.generate()
                checkActive()
                Log.i("VoiceAgent", "Gemma QNN warmup took ${(System.nanoTime() - start) / 1_000_000} ms")
            }
        }

        if (config.speechOutputEnabled || config.inputMode == AiliaVoiceAgentSample.InputMode.SYNTHESIZED_QUERIES) {
            val voice = createVoice()
            check(voice.downloadModel(progress)) { "${voice.modelType.displayName}のダウンロードに失敗しました" }
            checkActive()
            if (voice.vitsGe) {
                referenceData = exportReferenceData(checkActive)
            } else if (voice.modelType == VoiceModelType.QWEN3_TTS_STREAMING) {
                qwenExecutor = Executors.newSingleThreadExecutor { Thread(it, "QwenVoice") }
            }
            onVoiceThread { openResidentVoice(voice, checkActive) }
        }
        checkActive()
        history.clear()
        tools.reset()
        // Whisperと、まだ開いていなければGemmaを開き、セッションの間使い回す。
        check(speech.initializeSpeech(config.speechEnvId, liveMode = false)) { "Whisperの初期化に失敗しました" }
        checkActive()
        val contextSize = (llm ?: openLlm(checkActive)).getContextSize()
        Log.i("VoiceAgent", "Session ready with voice=${residentVoice?.modelType}")
        return contextSize
    }

    /** Gemmaを開く。MTPのAssistantと画像エンコーダ(写真ツールを使える場合)も同じインスタンスに開く。 */
    private fun openLlm(checkActive: () -> Unit): AiliaLLM {
        val model = AiliaLLM()
        // 途中で失敗・キャンセルしてもreleaseで閉じられるよう、開く前に保持する
        llm = model
        // Graph SwitchingはopenModelFileより前に設定する。QNN以外では有効化できないためQNN時のみ設定する。
        if (LlmNpu.isQnn(config.llmBackend) && config.qnnGraphSwitching) {
            Log.i("VoiceAgent", "Enabling LLM QNN graph switching")
            model.setQNNGraphSwitching(true)
        }
        model.openModelFile(llmModelFile.absolutePath, if (config.llmBackend == LLMBackend.NPU) 0 else 4096)
        checkActive()
        mtpModelFile?.let { file ->
            check(LLMMtp.open(model, file.absolutePath)) { "MTPの初期化に失敗しました" }
        }
        projectorFile?.let { model.openMultimodalProjectorFile(it.absolutePath) }
        if (config.voiceMode == AiliaVoiceAgentSample.VoiceMode.TALK) {
            model.setRepetitionPenalty(1.1f, lastN = 64)
        }
        checkActive()
        return model
    }

    private fun releaseLlm() {
        runCatching { llm?.destroy() }.onFailure { Log.w("VoiceAgent", "Failed to release LLM", it) }
        llm = null
    }

    /** Keep generated replies on cancellation; roll back only turns with no assistant content or calls. */
    fun withConversationTurn(isCancelled: () -> Boolean, action: () -> Unit) {
        val historyBeforeTurn = history.toList()
        try {
            action()
        } finally {
            if (isCancelled()) {
                val current = history.lastOrNull()
                val hasReply = current != null && historyBeforeTurn.none { it === current } &&
                    current.any { it.optString("role") == "assistant" }
                if (!hasReply) {
                    history.clear()
                    history.addAll(historyBeforeTurn)
                }
            }
        }
    }

    fun startListening(checkActive: () -> Unit, onIntermediateInput: ((String) -> Unit)? = null) {
        checkActive()
        if (speech.isSpeechInitialized) {
            // 前のターンが割り込まれていても、残った音声を持ち越さないよう状態を消してから使う
            speech.resetTranscribeState()
        } else {
            check(speech.initializeSpeech(config.speechEnvId, liveMode = false)) { "Whisperの初期化に失敗しました" }
        }
        checkActive()
        speechTurn = speech.createVadBufferedTurn(onIntermediateInput, checkActive)
    }

    fun pushSpeech(audio: FloatArray, channels: Int, sampleRate: Int): Boolean =
        checkNotNull(speechTurn) { "Speech input not initialized" }.push(audio, channels, sampleRate)

    fun finishRecognition(checkActive: () -> Unit): String {
        val input = try {
            checkActive()
            voiceAgentTranscript(checkNotNull(speechTurn).finish(checkActive))
        } catch (error: Exception) {
            // An intermediate callback can abort native decoding after the turn was cancelled.
            checkActive()
            throw error
        } finally {
            speechTurn = null
        }
        checkActive()
        return input
    }

    fun generateResponse(input: String, checkActive: () -> Unit, onTemperature: (Double) -> Unit,
                         takePhoto: () -> File, onPhoto: (File) -> Unit,
                         onSpeechText: (text: String, complete: Boolean) -> Unit = { _, _ -> },
                         onTokenUsage: (used: Int, capacity: Int) -> Unit = { _, _ -> },
                         onOutput: (String) -> Unit): String {
        var currentTurn: MutableList<JSONObject>? = null
        var partialReply = ""
        val photos = mutableListOf<JSONObject>()
        // prepareで開いたGemmaを使い回す(割り込み後なども含め、なければ開く)。プロンプトは履歴全体を毎回設定し直す
        try {
            val model = llm ?: openLlm(checkActive)
            // Keep whole user turns: assistant tool calls and their results must stay together.
            while (history.size >= 4) removeOldestTurn()
            val request = JSONObject().put("role", "user").put("content", input)
            val turn = mutableListOf(request)
            history += turn
            currentTurn = turn
            val contextSize = model.getContextSize()
            val agent = config.voiceMode == AiliaVoiceAgentSample.VoiceMode.AGENT
            val systemPrompt = if (agent) AGENT_PROMPT else TALK_PROMPT
            val definitions = if (agent) tools.definitions() else null
            val fixedTokens = (definitions?.let { model.getTokenCount(it) } ?: 0) +
                model.getTokenCount(systemPrompt + CONTINUATION_INSTRUCTION) + 64
            // Keep tool calls deterministic. Talk uses the repetition penalty set in openLlm.
            if (agent) model.setSamplingParams(40, 0.9f, 0.0f, 1234)
            model.setTools(definitions)
            model.setThinking(false)
            val continuedReply = StringBuilder()
            var toolRounds = 0
            var emptyContinuations = 0
            var compactedForPrompt = false
            var hasGeneratedReply = false
            fun compactHistory() {
                val before = history.flatten().sumOf { messageTokens(model, it) }
                request.put("content", input)
                val available = (contextSize - fixedTokens - 128).coerceAtLeast(192)
                val budget = (before / 8).coerceAtLeast(192).coerceAtMost(available)
                voiceAgentCompactHistory(history, turn, budget,
                    maximumBudget = if (emptyContinuations < 2) available else budget,
                    request = request.takeIf { hasGeneratedReply }) { messageTokens(model, it) }
                Log.i("VoiceAgent", "Context compacted: $before -> ${turn.sumOf { messageTokens(model, it) }} history tokens")
            }
            fun continueResponse() {
                if (partialReply.isNotBlank()) {
                    hasGeneratedReply = true
                    turn += JSONObject().put("role", "assistant").put("content", partialReply)
                    continuedReply.append(partialReply)
                    partialReply = ""
                    emptyContinuations = 0
                } else {
                    emptyContinuations++
                }
                compactHistory()
                compactedForPrompt = true
                if (continuedReply.isNotEmpty() && turn.lastOrNull()?.optString("content") != CONTINUE_PROMPT) {
                    turn += JSONObject().put("role", "user").put("content", CONTINUE_PROMPT)
                }
                // Supported models have ample room for tools plus a short history. Repeated
                // CONTEXT_FULL without producing text indicates an unusable model/context setup.
                check(emptyContinuations <= 3) { "短縮した履歴でもモデルのコンテキストに収まりません" }
                Log.i("VoiceAgent", "Continuing response after context boundary")
            }
            while (true) {
                checkActive()
                if (!compactedForPrompt && fixedTokens + history.flatten().sumOf { messageTokens(model, it) } > contextSize - 256) compactHistory()
                compactedForPrompt = false
                var complete = false
                try {
                    val prompt = systemPrompt + if (continuedReply.isNotEmpty()) CONTINUATION_INSTRUCTION else ""
                    model.setPromptJson(JSONArray().put(JSONObject().put("role", "system").put("content", prompt)).apply {
                        history.flatten().forEach { put(it) }
                    }.toString())
                    val promptTokens = model.getPromptTokenCount()
                    onTokenUsage(promptTokens, contextSize)
                    Log.d("VoiceAgent", "${config.voiceMode} prompt tokens: $promptTokens")
                    // Stop before the native window is exhausted, reserving a full MTP batch
                    // and template/EOS space. The former 512-token error is no longer an end point.
                    val generationLimit = (contextSize - promptTokens - 16).coerceAtLeast(0)
                    val preview = VoiceAgentTextStream(trimLeadingWhitespace = continuedReply.isEmpty(), includeSpeak = agent)
                    val generated = StringBuilder()
                    var generatedTokens = 0
                    val batchLimit = if (mtpModelFile != null) LLMMtp.N_DRAFT + 1 else 1
                    if (generationLimit >= 64) {
                        for (step in 0 until generationLimit) {
                            if (generatedTokens + batchLimit > generationLimit) break
                            checkActive()
                            complete = model.generate()
                            if (complete) break
                            val delta = model.getDeltaText()
                            generated.append(delta)
                            generatedTokens = model.getTokenCount(generated.toString())
                            // One token per step without MTP. For MTP, reuse the batch-aware window estimate.
                            val used = if (mtpModelFile == null) step + 1 else generatedTokens
                            onTokenUsage(promptTokens + used, contextSize)
                            val text = preview.append(delta)
                            if (text != partialReply) {
                                checkActive()
                                partialReply = text
                                val visible = continuedReply.toString() + text
                                onOutput(visible)
                                onSpeechText(visible, false)
                            }
                            // Prefer a complete sentence/line when nearing the window boundary.
                            // Unexpected native CONTEXT_FULL still recovers from any partial text.
                            if (generatedTokens >= generationLimit - maxOf(32, generationLimit / 8) &&
                                RESPONSE_BOUNDARY.containsMatchIn(partialReply)) break
                        }
                    }
                } catch (error: RuntimeException) {
                    checkActive()
                    if (!voiceAgentIsContextFull(error)) throw error
                    Log.i("VoiceAgent", "Native context full; retaining generated text", error)
                }
                checkActive()
                if (!complete) {
                    continueResponse()
                    continue
                }
                val response = JSONObject(model.getResponseJson())
                Log.d("VoiceAgent", "Response JSON: $response")
                if (!agent) response.remove("tool_calls")
                turn += response
                hasGeneratedReply = true
                partialReply = ""
                val calls = response.optJSONArray("tool_calls")
                // The reply is the text before any call followed by the text of each speak call, as in the preview
                val spoken = voiceAgentSpokenText(calls)
                val text = (response.optString("content") + spoken).trimEnd().let {
                    if (continuedReply.isEmpty()) it.trimStart() else it
                }
                val visible = continuedReply.toString() + text
                onSpeechText(visible, true)
                if (calls != null && calls.length() > 0 && voiceAgentOnlySpeaks(calls)) {
                    // Nothing else to run: record the calls as answered and finish the turn with the spoken text
                    for (index in 0 until calls.length()) {
                        turn += JSONObject().put("role", "tool").put("tool_call_id", calls.getJSONObject(index).getString("id"))
                            .put("content", JSONObject().put("status", "spoken").toString())
                    }
                    check(visible.isNotBlank()) { "応答が空でした。対話を開始し直してください" }
                    onOutput(visible)
                    return visible
                }
                if (calls == null || calls.length() == 0) {
                    check(visible.isNotBlank()) { "応答が空でした。対話を開始し直してください" }
                    onOutput(visible)
                    return visible
                }
                check(++toolRounds <= 8) { "ツールの呼び出しが上限に達しました。もう一度短く話しかけてください" }
                continuedReply.setLength(0)
                emptyContinuations = 0
                // A tool round may contain introductory prose; the next round starts a new preview.
                onOutput("")
                for (index in 0 until calls.length()) {
                    checkActive()
                    val call = calls.getJSONObject(index)
                    val function = call.getJSONObject("function")
                    val name = function.getString("name")
                    val result = tools.execute(name, function.getString("arguments"), onTemperature) {
                        val file = takePhoto()
                        try {
                            checkActive()
                            val image = photoPart(file)
                            checkActive()
                            onPhoto(file)
                            photos += image
                            file
                        } catch (error: Exception) {
                            file.delete()
                            throw error
                        }
                    }
                    Log.i("VoiceAgent", "Tool call: $name -> $result")
                    turn += JSONObject().put("role", "tool")
                        .put("tool_call_id", call.getString("id")).put("content", result)
                }
                appendPhotos(turn, photos)
            }
        } catch (cancelled: CancellationException) {
            currentTurn?.let { turn ->
                completeInterruptedTools(turn)
                appendPhotos(turn, photos)
                if (partialReply.isNotBlank()) {
                    turn += JSONObject().put("role", "assistant").put("content", partialReply.trimEnd())
                }
            }
            throw cancelled
        }
    }

    private fun appendPhotos(turn: MutableList<JSONObject>, photos: MutableList<JSONObject>) {
        if (photos.isEmpty()) return
        // The SDK accepts media in user messages, following the matched tool results.
        turn += JSONObject().put("role", "user").put("content", JSONArray()
            .put(JSONObject().put("type", "text").put("text", "撮影した写真です。元の依頼に、この写真を踏まえて答えてください。"))
            .apply { photos.forEach { put(it) } })
        photos.clear()
    }

    /** Keep already executed calls, and resolve interrupted/unstarted calls without executing them. */
    private fun completeInterruptedTools(turn: MutableList<JSONObject>) {
        val assistant = turn.indexOfLast { it.optString("role") == "assistant" }
        if (assistant < 0) return
        val calls = turn[assistant].optJSONArray("tool_calls") ?: return
        val results = turn.drop(assistant + 1).takeWhile { it.optString("role") == "tool" }
        val returnedIds = results.map { it.optString("tool_call_id") }.toSet()
        var position = assistant + 1 + results.size
        for (index in 0 until calls.length()) {
            val id = calls.getJSONObject(index).getString("id")
            if (id !in returnedIds) {
                val result = JSONObject().put("error", "ユーザーが応答を中断したため、ツールの完了を確認できませんでした。")
                turn.add(position++, JSONObject().put("role", "tool").put("tool_call_id", id).put("content", result.toString()))
            }
        }
    }

    private fun removeOldestTurn(): Boolean {
        if (history.size <= 1) return false
        history.removeAt(0)
        return true
    }

    /** Reserve image tokens without tokenizing the much larger Base64 payload as text. */
    private fun messageTokens(model: AiliaLLM, message: JSONObject): Int {
        val content = message.optJSONArray("content") ?: return model.getTokenCount(message.toString()) + 32
        var count = 32
        for (index in 0 until content.length()) {
            val part = content.getJSONObject(index)
            count += if (part.optString("type") == "image") 512 else model.getTokenCount(part.optString("text"))
        }
        return count
    }

    /** Store bounded, upright JPEG data in history independently of the preview file lifetime. */
    private fun photoPart(file: File): JSONObject {
        val options = BitmapFactory.Options().apply { inJustDecodeBounds = true; inSampleSize = 1 }
        BitmapFactory.decodeFile(file.absolutePath, options)
        require(options.outWidth > 0 && options.outHeight > 0) { "写真を読み込めませんでした" }
        while (maxOf(options.outWidth, options.outHeight) / options.inSampleSize > 512) options.inSampleSize *= 2
        options.inJustDecodeBounds = false
        val bitmap = checkNotNull(BitmapFactory.decodeFile(file.absolutePath, options)) { "写真を読み込めませんでした" }
        var upright: Bitmap? = null
        try {
            val exif = ExifInterface(file.absolutePath)
            val matrix = Matrix().apply {
                postRotate(exif.rotationDegrees.toFloat())
                if (exif.isFlipped) postScale(-1f, 1f)
            }
            upright = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
            val bytes = ByteArrayOutputStream().use { output ->
                check(upright.compress(Bitmap.CompressFormat.JPEG, 85, output)) { "写真の変換に失敗しました" }
                output.toByteArray()
            }
            return JSONObject().put("type", "image").put("data", Base64.encodeToString(bytes, Base64.NO_WRAP))
        } finally {
            if (upright !== bitmap) upright?.recycle()
            bitmap.recycle()
        }
    }

    companion object {
        private val RESPONSE_BOUNDARY = Regex("[。！？!?\\n\\r][」』）)\\]】〉》”’\\\"'\\s]*$")
        private const val CONTINUE_PROMPT = "続けてください"
        private const val CONTINUATION_INSTRUCTION = " Continue exactly from the last assistant message. Complete its unfinished final sentence or line before moving on. Do not repeat, summarize, or restart the answer."
        private const val TALK_PROMPT = "You are a friendly conversation partner. Answer in the user’s language unless asked otherwise. " +
            "Use natural spoken language. By default, give a direct answer with helpful details in four to eight short sentences. " +
            "Follow the user's requested length instead when specified. For a one-word answer, say only that word and stop. " +
            "Avoid markdown, lists, parentheses, emoji and URLs."
        // 応答はspeak関数で返させる。読み上げ向けの話し方(書式や括弧を使わない2〜4文)はspeakの引数の説明に書く。
        // システムプロンプトに話し方の指示を書くと、Gemma 4 E2Bがエアコンや撮影の関数を呼ばずに文章だけで答えるため
        private const val AGENT_PROMPT = "You are a helpful voice assistant. Use tools to perform requested actions. " +
            "Always answer by calling functions: call ${VoiceAgentTools.SPEAK} to talk to the user, after any other function results."
    }

    private fun voiceForTurn(checkActive: () -> Unit): AiliaVoiceSample {
        checkActive()
        return checkNotNull(residentVoice)
    }

    /** Test inputs must be complete PCM for echo simulation and VAD. */
    fun synthesize(text: String, checkActive: () -> Unit): AudioUtil.WavFileData =
        onVoiceThread {
            val voice = voiceForTurn(checkActive)
            synchronized(residentVoiceLock) { synthesizeInitialized(voice, text, checkActive) }
        }

    fun responseSpeech(
        checkActive: () -> Unit,
        playClip: (AudioUtil.WavFileData, () -> Unit) -> Unit,
        playStream: (VoiceAgentAudioSource<AudioUtil.WavFileData>, () -> Unit) -> Unit,
    ): VoiceAgentStreamingSpeech<AudioUtil.WavFileData> {
        val executor = qwenExecutor
        if (executor != null) {
            return VoiceAgentStreamingSpeech.qwen3(checkActive, executor, { next, check, emit ->
                val read = if (!config.useQwenHiragana)
                    VoiceAgentQwenText(config.qwenLanguage, next)::read else next
                voiceForTurn(check).streamQwen3(config.qwenLanguage.code, read, check, emit)
            }, playStream)
        }
        val voice = voiceForTurn(checkActive)
        return VoiceAgentStreamingSpeech(checkActive, { action ->
            action { text -> synchronized(residentVoiceLock) { synthesizeInitialized(voice, text, checkActive) } }
        }, playClip)
    }

    private fun createVoice() = AiliaVoiceSample(ModelDownloader.modelDirectory(context)).apply {
        modelType = config.synthesisModel.modelType(config.voiceNpu)
        qwenHiraganaEnabled = config.useQwenHiragana
        val npu = if (config.voiceNpu) VoiceNpuModel.of(modelType) else null
        check(!config.voiceNpu || npu != null) { "この端末では${modelType.displayName}をNPUで実行できません" }
        npuModel = npu
        qnnGraphSwitching = npu?.isQnn == true && config.qnnGraphSwitching
        // Voice Agentは日本語だけを合成するため、中国語用のchinese-robertaとg2pWは読み込まない
        chineseBertEnabled = false
        g2pwEnabled = false
        // 参照データで合成し、合成用のインスタンスではcnhubertとsvを開かない。参照データにはGE版のVITSが必要
        vitsGe = config.synthesisModel == AiliaVoiceAgentSample.SynthesisModel.GPT_SOVITS
    }

    /** 音声合成モデルを開いて参照音声を設定し、セッションの間保持する。 */
    private fun openResidentVoice(voice: AiliaVoiceSample, checkActive: () -> Unit) {
        releaseResidentVoice()
        // 途中でキャンセルされても、セッション終了時のreleaseで閉じられるよう先に保持する
        residentVoice = voice
        // Set INT8 only on synthesis instances. The GPT-SoVITS reference exporter uses NONE.
        voice.quantizationMode = config.voiceQuantization
        initializeVoice(voice, checkActive)
        Log.i("VoiceAgent", "Resident voice opened: ${voice.modelType} npu=${voice.npuModel?.label}")
    }

    private fun releaseResidentVoice() {
        val voice = residentVoice ?: return
        residentVoice = null
        synchronized(residentVoiceLock) { voice.releaseVoice() }
        Log.i("VoiceAgent", "Resident voice released")
    }

    /** GPT-SoVITS uses exported GE data. Qwen3-TTS encodes the reference audio directly. */
    private fun initializeVoice(voice: AiliaVoiceSample, checkActive: () -> Unit) {
        if (voice.vitsGe) voice.v2ProGraphs = AiliaVoiceSample.V2ProGraphs.REFERENCE_DATA
        check(voice.initializeVoice(config.voiceEnvId)) { "${voice.modelType.displayName}の初期化に失敗しました" }
        checkActive()
        if (voice.vitsGe) {
            voice.setReferenceData(checkNotNull(referenceData) { "参照データがありません" })
        } else {
            setReferenceAudio(voice)
            checkActive()
            // Qwen3-TTS caches the encoded reference on this instance. Discard the exported copy.
            val start = System.nanoTime()
            voice.getReferenceData()
            Log.i("VoiceAgent", "Qwen3-TTS reference encoding took ${(System.nanoTime() - start) / 1_000_000} ms")
        }
        checkActive()
    }

    private fun setReferenceAudio(voice: AiliaVoiceSample) {
        val reference = AudioUtil().loadRawAudio(context.resources.openRawResource(R.raw.reference_audio_girl))
        check(voice.setReferenceAudio(reference.audioData, reference.channels, reference.sampleRate,
            "水をマレーシアから買わなくてはならない。", "ja")) { "参照音声の設定に失敗しました" }
    }

    /** 参照音声から作った参照データ。prepareで作り、セッションの間使い回す。 */
    @Volatile
    private var referenceData: ByteArray? = null

    /** decoderを開かないGPT-SoVITSで参照音声を解析して参照データを取り出し、すぐ閉じる。 */
    private fun exportReferenceData(checkActive: () -> Unit): ByteArray {
        val exporter = createVoice().apply { v2ProGraphs = AiliaVoiceSample.V2ProGraphs.REFERENCE_EXPORT }
        try {
            check(exporter.initializeVoice(config.voiceEnvId)) { "参照データ用のGPT-SoVITSの初期化に失敗しました" }
            checkActive()
            setReferenceAudio(exporter)
            checkActive()
            return exporter.getReferenceData().also {
                Log.i("VoiceAgent", "Reference data exported: ${it.size} bytes")
            }
        } finally {
            exporter.releaseVoice()
        }
    }

    private fun synthesizeInitialized(voice: AiliaVoiceSample, text: String,
                                      checkActive: () -> Unit): AudioUtil.WavFileData {
        checkActive()
        val elapsed = if (voice.modelType == VoiceModelType.QWEN3_TTS_STREAMING) {
            val language = config.qwenLanguage
            val input = if (!config.useQwenHiragana)
                voiceAgentSpeechReading(text, language.readingLanguage(text)) else text
            voice.synthesizeStreaming(input, language.code, autoPlay = false, checkActive = checkActive)
        } else {
            val language = voiceAgentTextLanguage(text)
            voice.synthesizeText(voiceAgentSpeechReading(text, language), language, autoPlay = false)
        }
        check(elapsed >= 0) {
            "音声合成に失敗しました"
        }
        checkActive()
        return AudioUtil.WavFileData(voice.lastAudioSampleRate, voice.lastAudioChannels, checkNotNull(voice.lastAudioData))
    }

    /**
     * セッション終了時([clearHistory]がtrue)に、音声認識・LLM・保持している音声合成を閉じる。
     * 割り込み(falseで呼ぶ)では、次のターンでも使うためモデルは残し、認識中の入力だけを捨てる。
     */
    fun release(clearHistory: Boolean = true) {
        speechTurn = null
        if (clearHistory) {
            speech.releaseSpeech()
            releaseLlm()
            history.clear()
            runCatching { onVoiceThread { releaseResidentVoice() } }
                .onFailure { Log.w("VoiceAgent", "Failed to release voice", it) }
            qwenExecutor?.shutdown()
            qwenExecutor = null
            referenceData = null
        }
    }
}

/**
 * 日本語の文で、英字のままだと日本語のG2Pで正しく読めない固有名詞を、合成の直前にカタカナの読みに置き換える。
 * 表示する応答はそのまま。英語の文("en")は英語のG2Pで読めるため置き換えない。長い語から順に置き換える。
 */
private val VOICE_AGENT_SPEECH_READINGS = listOf(
    "DeepMind" to "ディープマインド",
    "Google" to "グーグル",
    "Gemma" to "ジェマ",
)

/** Choose name readings once per stream. Hold only incomplete names, never a whole sentence. */
internal class VoiceAgentQwenText(
    language: AiliaVoiceAgentSample.QwenLanguage = AiliaVoiceAgentSample.QwenLanguage.AUTO,
    private val next: () -> String?,
) {
    private var pending = ""
    private var finished = false
    private var first = readText()
    val readingLanguage = language.readingLanguage(first.orEmpty())

    fun read(): String? {
        val text = first?.also { first = null } ?: readText() ?: return null
        return voiceAgentSpeechReading(text, readingLanguage)
    }

    private fun readText(): String? {
        while (!finished) {
            val delta = next()
            if (delta == null) {
                finished = true
                return pending.takeIf { it.isNotEmpty() }
            }
            pending += delta
            // The LLM can split "Gemma" into "Gem" and "ma", for example.
            val suffix = if (VOICE_AGENT_SPEECH_READINGS.any { pending.endsWith(it.first, ignoreCase = true) }) 0
                else namePrefixes.firstOrNull { pending.endsWith(it, ignoreCase = true) }?.length ?: 0
            if (pending.length > suffix) {
                val ready = pending.dropLast(suffix)
                pending = pending.takeLast(suffix)
                return ready
            }
        }
        return null
    }

    private companion object {
        val namePrefixes = VOICE_AGENT_SPEECH_READINGS.flatMap { (name, _) ->
            (1 until name.length).map { name.take(it) }
        }.distinct().sortedByDescending { it.length }
    }
}

internal fun voiceAgentSpeechReading(text: String, language: String): String {
    if (language != "ja") return text
    var reading = text
    for ((word, katakana) in VOICE_AGENT_SPEECH_READINGS) reading = reading.replace(word, katakana, ignoreCase = true)
    // "Google DeepMind" → "グーグル ディープマインド": カタカナどうしの間の空白は読みに不要なので詰める
    return reading.replace(Regex("(?<=[\\u30A0-\\u30FF]) +(?=[\\u30A0-\\u30FF])"), "")
}

private val GEMMA_NAME = Regex("""\s*Gemma\s*[0-9０-９]*[。！？!?.,、\s]*""", RegexOption.IGNORE_CASE)

/**
 * 音声合成に渡すテキストの言語。かなや漢字を含まずラテン文字を含む文は英語("en")、それ以外は日本語("ja")。
 * 応答は文ごとに合成するため、英語だけの文はENのG2Pで読ませる。
 * [AiliaVoiceSample.detectLanguage]と違い、数字や記号だけの文は日本語として読ませる。
 */
internal fun voiceAgentTextLanguage(text: String): String {
    if (GEMMA_NAME.matches(text)) return "ja"
    val japanese = text.any { c ->
        val block = Character.UnicodeBlock.of(c)
        block == Character.UnicodeBlock.HIRAGANA || block == Character.UnicodeBlock.KATAKANA ||
            block == Character.UnicodeBlock.KATAKANA_PHONETIC_EXTENSIONS ||
            block == Character.UnicodeBlock.CJK_UNIFIED_IDEOGRAPHS ||
            block == Character.UnicodeBlock.CJK_UNIFIED_IDEOGRAPHS_EXTENSION_A ||
            block == Character.UnicodeBlock.HALFWIDTH_AND_FULLWIDTH_FORMS && c.isLetter()
    }
    return if (!japanese && text.any { it in 'A'..'Z' || it in 'a'..'z' }) "en" else "ja"
}

/** Concatenated `text` arguments of the speak calls among [calls], in order. */
internal fun voiceAgentSpokenText(calls: JSONArray?): String {
    if (calls == null) return ""
    val text = StringBuilder()
    for (index in 0 until calls.length()) {
        val function = calls.getJSONObject(index).optJSONObject("function") ?: continue
        if (function.optString("name") != VoiceAgentTools.SPEAK) continue
        text.append(runCatching { JSONObject(function.optString("arguments")).optString("text") }.getOrDefault(""))
    }
    return text.toString()
}

/** Whether every call is a speak call, so the turn ends without another generation round. */
internal fun voiceAgentOnlySpeaks(calls: JSONArray): Boolean = (0 until calls.length()).all {
    calls.getJSONObject(it).optJSONObject("function")?.optString("name") == VoiceAgentTools.SPEAK
}
