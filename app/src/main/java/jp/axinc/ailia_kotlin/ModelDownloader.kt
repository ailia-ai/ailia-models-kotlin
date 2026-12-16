package jp.axinc.ailia_kotlin

import android.content.Context
import android.util.Base64
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.Locale
import java.util.Properties

/**
 * A model file and the information required to validate it.
 *
 * Downloads are checked against the MD5 that Google Cloud Storage returns and
 * [expectedSize]. A file that is already in place is used as is, without network
 * access or rehashing, so models keep working offline.
 */
data class ModelFileSpec(
    val url: String,
    val fileName: String,
    val expectedSize: Long? = null,
)

/** Robust, shared downloader used by every sample in this application. */
object ModelDownloader {
    private const val TAG = "ModelDownloader"
    private const val BASE_URL = "https://storage.googleapis.com/ailia-models"
    private const val BUFFER_SIZE = 64 * 1024

    /** 進捗通知の間隔。数GBのモデルで通知がログ/UIを圧迫しないように間引く。 */
    private const val PROGRESS_STEP_BYTES = 4L * 1024 * 1024

    /** 変換済みQNNモデル(.qnn)の配置先。ailia LLMのバージョンごとにディレクトリが分かれる。 */
    private const val QNN_LLM_PATH = "gemma/qnn/v1.5.0"

    /** ailia LLM 1.5.1向けのQNNモデル(-mtp.qnn / -mtp-assistant.qnn / -mmproj.qnn)の配置先。 */
    private const val QNN_LLM_MTP_PATH = "gemma/qnn/v1.5.1"

    /** ailia LLM 1.6.0向けのQNNモデルの配置先。ファイル名は1.5.1と同じ。 */
    private const val QNN_LLM_V160_PATH = "gemma/qnn/v1.6.0"

    /** ailia LLM 1.5.1向けのQNNモデルのファイル名(精度を含む)。 */
    private val QNN_LLM_V151_NAME = Regex("-(fp16|int16)-")

    /** ailia LLM 1.6.0向けのNeuron Adapterモデル(.neuron)の配置先。 */
    private const val NEURON_LLM_PATH = "gemma/neuron_adapter/v1.6.0"

    /** ailia Speech 1.6.0向けのQNNモデル(.qnn)の配置先。 */
    private const val QNN_SPEECH_PATH = "whisper/qnn/v1.6.0"

    /** ailia Speech 1.7.0向けのNeuron Adapterモデル(.neuron)の配置先。 */
    private const val NEURON_SPEECH_PATH = "whisper/neuron_adapter/v1.7.0"

    /** ailia Voice 1.7.0向けのGPT-SoVITS V2-ProのQNNモデル(.qnn)の配置先。 */
    private const val QNN_VOICE_PATH = "gpt-sovits-v2-pro/qnn/v1.7.0"

    /** ailia Voice 1.7.0向けのGPT-SoVITS V2-ProのNeuron Adapterモデル(.neuron)の配置先。 */
    private const val NEURON_VOICE_PATH = "gpt-sovits-v2-pro/neuron_adapter/v1.7.0"

    /** ailia Voice 1.7.0向けのQwen3-TTSのQNNモデル(.qnn)の配置先。 */
    private const val QNN_QWEN3_TTS_PATH = "qwen3-tts-streaming/qnn/v1.7.0"

    /** ailia Voice 1.7.0向けのQwen3-TTSのNeuron Adapterモデル(.neuron)の配置先。 */
    private const val NEURON_QWEN3_TTS_PATH = "qwen3-tts-streaming/neuron_adapter/v1.7.0"

    const val GEMMA_2_MODEL_URL = "$BASE_URL/gemma/gemma-2-2b-it-Q4_K_M.gguf"
    const val SAMPLE_IMAGE_URL = "$BASE_URL/misc/sample_image.jpg"

    interface DownloadListener {
        fun onProgress(bytesDownloaded: Long, totalBytes: Long)
        fun onComplete(file: File)
        fun onError(error: String)
    }

    /** Durable app-specific storage. Android does not evict it as a cache entry. */
    fun modelDirectory(context: Context): File = (context.getExternalFilesDir(null) ?: context.filesDir).apply {
        check(exists() || mkdirs()) { "Failed to create model directory: $absolutePath" }
    }

    fun downloadLLMModel(
        context: Context,
        fileName: String,
        listener: DownloadListener? = null,
    ): File? {
        val directory = modelDirectory(context)
        migrateLegacyCache(context, directory, fileName)
        return downloadFile(
            directory,
            ModelFileSpec("$BASE_URL/gemma/$fileName", fileName),
            listener,
        )
    }

    /** SoC固有のNPUモデル(QNNの.qnnまたはNeuronの.neuron)をダウンロードする。 */
    fun downloadNpuLLMModel(
        context: Context,
        fileName: String,
        listener: DownloadListener? = null,
    ): File? = downloadFile(modelDirectory(context), npuLLMModelSpec(fileName), listener)

    fun isNpuLLMModelDownloaded(context: Context, fileName: String): Boolean =
        isDownloaded(modelDirectory(context), npuLLMModelSpec(fileName))

    internal fun npuLLMModelSpec(fileName: String): ModelFileSpec {
        if (fileName.endsWith(".neuron")) return ModelFileSpec("$BASE_URL/$NEURON_LLM_PATH/$fileName", fileName)
        // 1.6.0向けは配布元では1.5.1と同じ名前のため、端末では版を付けた名前で保存して区別する
        val v160Suffix = "${QnnSupport.V1_6_0_LOCAL_SUFFIX}.qnn"
        if (fileName.endsWith(v160Suffix)) {
            val remoteName = fileName.removeSuffix(v160Suffix) + ".qnn"
            return ModelFileSpec("$BASE_URL/$QNN_LLM_V160_PATH/$remoteName", fileName)
        }
        // 1.5.1向けのファイルは "<prefix>-<soc>-<precision>-..." と精度を含む。1.5.0向けは精度を含まない
        val path = if (QNN_LLM_V151_NAME.containsMatchIn(fileName)) QNN_LLM_MTP_PATH else QNN_LLM_PATH
        return ModelFileSpec("$BASE_URL/$path/$fileName", fileName)
    }

    /** ailia Speech向けのSoC固有のQNNモデル(.qnn)の取得元。 */
    fun qnnSpeechModelSpec(fileName: String): ModelFileSpec =
        ModelFileSpec("$BASE_URL/$QNN_SPEECH_PATH/$fileName", fileName)

    /** ailia Speech向けのSoC固有のNeuronモデル(.neuron)の取得元。 */
    fun neuronSpeechModelSpec(fileName: String): ModelFileSpec =
        ModelFileSpec("$BASE_URL/$NEURON_SPEECH_PATH/$fileName", fileName)

    /**
     * 音声合成のNPUモデルのダウンロード元。.neuronはNeuron Adapter、それ以外はQNNの配置先から取得する。
     * 保存先はONNXモデルと同じフォルダ(GPT-SoVITS V2-Proは "gpt-sovits-v2-pro/"、Qwen3-TTSは "qwen3-tts-streaming/")。
     */
    fun npuVoiceModelSpec(fileName: String): ModelFileSpec {
        val neuron = fileName.endsWith(".neuron")
        if (fileName.startsWith("qwen3_tts_")) {
            val path = if (neuron) NEURON_QWEN3_TTS_PATH else QNN_QWEN3_TTS_PATH
            return ModelFileSpec("$BASE_URL/$path/$fileName", "qwen3-tts-streaming/$fileName")
        }
        val path = if (neuron) NEURON_VOICE_PATH else QNN_VOICE_PATH
        return ModelFileSpec("$BASE_URL/$path/$fileName", "gpt-sovits-v2-pro/$fileName")
    }

    /** ailia Speech向けのNPUモデル(.qnnまたは.neuron)の取得元。拡張子で配置先を選ぶ。 */
    fun npuSpeechModelSpec(fileName: String): ModelFileSpec =
        if (fileName.endsWith(".neuron")) neuronSpeechModelSpec(fileName) else qnnSpeechModelSpec(fileName)

    /** listenerへ中継しつつ、ダウンロード失敗の理由を[onError]でも受け取れるようにする。 */
    fun recordingErrors(listener: DownloadListener?, onError: (String) -> Unit): DownloadListener =
        object : DownloadListener {
            override fun onProgress(bytesDownloaded: Long, totalBytes: Long) {
                listener?.onProgress(bytesDownloaded, totalBytes)
            }

            override fun onComplete(file: File) {
                listener?.onComplete(file)
            }

            override fun onError(error: String) {
                onError.invoke(error)
                listener?.onError(error)
            }
        }

    fun downloadFile(
        directory: File,
        spec: ModelFileSpec,
        listener: DownloadListener? = null,
    ): File? {
        val file = File(directory, spec.fileName)
        return try {
            check(directory.exists() || directory.mkdirs()) {
                "Failed to create model directory: ${directory.absolutePath}"
            }
            val parent = file.parentFile ?: directory
            check(parent.exists() || parent.mkdirs()) {
                "Failed to create model subdirectory: ${parent.absolutePath}"
            }

            if (isPresent(file)) {
                Log.i(TAG, "Using validated model: ${file.absolutePath}")
                listener?.onComplete(file)
                return file
            }
            deleteInvalidArtifacts(file)

            // 途中のファイルから再開すると、その間にサーバー側のファイルが差し替わった場合や
            // 配信キャッシュに古い内容が残っている場合に新旧が混ざるため、常に最初から取り直す
            val tempFile = File(directory, "${spec.fileName}.download")
            val connection = (URL(spec.url).openConnection() as HttpURLConnection).apply {
                connectTimeout = 30_000
                readTimeout = 120_000
                requestMethod = "GET"
                instanceFollowRedirects = true
                connect()
            }
            try {
                if (connection.responseCode != HttpURLConnection.HTTP_OK) {
                    error("HTTP ${connection.responseCode} for ${spec.url}")
                }
                val responseSize = connection.getHeaderField("Content-Length")?.toLongOrNull()
                    ?.takeIf { it >= 0 }
                val requiredSize = spec.expectedSize ?: responseSize
                // Google Cloud Storageはファイル全体のMD5を x-goog-hash で返す
                val expectedMd5 = googMd5(connection.headerFields)

                val md5 = MessageDigest.getInstance("MD5")
                var downloaded = 0L
                var lastReported = -1L
                connection.inputStream.use { input ->
                    FileOutputStream(tempFile).use { output ->
                        val buffer = ByteArray(BUFFER_SIZE)
                        while (true) {
                            val count = input.read(buffer)
                            if (count < 0) break
                            if (count == 0) continue
                            output.write(buffer, 0, count)
                            md5.update(buffer, 0, count)
                            downloaded += count
                            if (downloaded - lastReported >= PROGRESS_STEP_BYTES) {
                                listener?.onProgress(downloaded, requiredSize ?: -1L)
                                lastReported = downloaded
                            }
                        }
                        output.fd.sync()
                    }
                }
                listener?.onProgress(downloaded, requiredSize ?: -1L)

                check(downloaded > 0) { "Downloaded file is empty: ${spec.fileName}" }
                check(requiredSize == null || downloaded == requiredSize) {
                    "Size mismatch for ${spec.fileName}: expected=$requiredSize actual=$downloaded"
                }
                val actualMd5 = md5.digest().toHex()
                check(expectedMd5 == null || actualMd5.equals(expectedMd5, ignoreCase = true)) {
                    "MD5 mismatch for ${spec.fileName}: expected=$expectedMd5 actual=$actualMd5"
                }
                if (expectedMd5 == null) Log.w(TAG, "No MD5 from server, skipped MD5 check: ${spec.fileName}")

                moveChecked(tempFile, file)
                writeMetadata(file, spec.url, downloaded, actualMd5)
                check(isPresent(file)) { "Downloaded model validation failed: ${spec.fileName}" }
                listener?.onComplete(file)
                file
            } finally {
                connection.disconnect()
            }
        } catch (e: Exception) {
            // 次回は最初から取り直すため、一時ファイルも残さない
            deleteInvalidArtifacts(file)
            val error = "Download failed for ${spec.fileName}: ${e.message}"
            Log.e(TAG, error, e)
            listener?.onError(error)
            null
        }
    }

    /** x-goog-hash ヘッダ("crc32c=...,md5=..."、複数行の場合あり)からMD5を16進文字列で取り出す。 */
    private fun googMd5(headers: Map<String?, List<String>>): String? {
        val values = headers.entries
            .filter { it.key.equals("x-goog-hash", ignoreCase = true) }
            .flatMap { it.value }
            .flatMap { it.split(",") }
        val encoded = values.map(String::trim).firstOrNull { it.startsWith("md5=") }?.removePrefix("md5=")
            ?: return null
        return try {
            Base64.decode(encoded, Base64.NO_WRAP).toHex()
        } catch (e: IllegalArgumentException) {
            Log.w(TAG, "Invalid MD5 in x-goog-hash: $encoded")
            null
        }
    }

    fun downloadFile(
        directory: File,
        spec: ModelFileSpec,
        listener: ModelDownloadListener?,
    ): File? = downloadFile(directory, spec, object : DownloadListener {
        override fun onProgress(bytesDownloaded: Long, totalBytes: Long) {
            listener?.onProgress(spec.fileName, bytesDownloaded, totalBytes)
        }

        override fun onComplete(file: File) = Unit

        override fun onError(error: String) {
            listener?.onError(error)
        }
    })

    fun isDownloaded(directory: File, spec: ModelFileSpec): Boolean = isPresent(File(directory, spec.fileName))

    fun isLLMModelDownloaded(context: Context, fileName: String): Boolean = isDownloaded(
        modelDirectory(context),
        ModelFileSpec("$BASE_URL/gemma/$fileName", fileName),
    )

    fun downloadGemma2Model(context: Context, listener: DownloadListener? = null): File? =
        downloadLLMModel(context, "gemma-2-2b-it-Q4_K_M.gguf", listener)

    fun downloadSampleImage(context: Context, listener: DownloadListener? = null): File? = downloadFile(
        modelDirectory(context),
        ModelFileSpec(SAMPLE_IMAGE_URL, "sample_image.jpg"),
        listener,
    )

    fun isGemma2ModelDownloaded(context: Context): Boolean =
        isLLMModelDownloaded(context, "gemma-2-2b-it-Q4_K_M.gguf")

    fun isSampleImageDownloaded(context: Context): Boolean =
        isDownloaded(modelDirectory(context), ModelFileSpec(SAMPLE_IMAGE_URL, "sample_image.jpg"))

    fun getGemma2ModelPath(context: Context): String =
        File(modelDirectory(context), "gemma-2-2b-it-Q4_K_M.gguf").absolutePath

    fun getSampleImagePath(context: Context): String =
        File(modelDirectory(context), "sample_image.jpg").absolutePath

    // ダウンロード中は ".download" に書き、ダウンロード直後にMD5とサイズを照合したものだけを
    // 本来の名前にするため、本来の名前のファイルがあれば完全なものとして扱う。
    // オフラインでも使えるよう、既存ファイルの検証(ハッシュ計算や取得元の照合)はしない
    private fun isPresent(file: File): Boolean = file.isFile && file.canRead() && file.length() > 0

    private fun writeMetadata(file: File, url: String, length: Long, md5: String) {
        val temp = File(file.parentFile, "${file.name}.metadata.download")
        val properties = Properties().apply {
            setProperty("url", url)
            setProperty("length", length.toString())
            setProperty("md5", md5)
        }
        FileOutputStream(temp).use { output ->
            properties.store(output, "ailia model download metadata")
            output.fd.sync()
        }
        moveChecked(temp, metadataFile(file))
    }

    /** 設定画面から削除できる変換済みNPUモデル(.qnn / .neuron)の種類。 */
    enum class QnnModelCategory {
        /** ailia Speech (Speech2Text)の "whisper-*.qnn" と "whisper-*.neuron"。 */
        SPEECH,

        /** ailia LLM (LLM/VLM/ALM/Tool Use)の "gemma4-*.qnn"。 */
        LLM,
    }

    /**
     * ダウンロード済み(途中の ".download" を含む)のQNNモデルとNeuronモデルを列挙する。
     * ailia Speechのモデルは "whisper" で始まり、それ以外はailia LLMのモデルとして扱う。
     */
    fun listQnnModelFiles(context: Context, category: QnnModelCategory): List<File> =
        modelDirectory(context).listFiles().orEmpty()
            .filter { file -> file.isFile && NPU_MODEL_EXTENSIONS.any { file.name.endsWith(it) || file.name.endsWith("$it.download") } }
            .filter { (it.name.startsWith("whisper")) == (category == QnnModelCategory.SPEECH) }
            .sortedBy { it.name }

    private val NPU_MODEL_EXTENSIONS = listOf(".qnn", ".neuron")

    /** QNNモデルと、そのメタデータ・ダウンロード途中の一時ファイルを削除する。削除できなかったファイルを返す。 */
    fun deleteQnnModelFiles(context: Context, category: QnnModelCategory): List<File> {
        val failed = mutableListOf<File>()
        for (file in listQnnModelFiles(context, category)) {
            val model = if (file.name.endsWith(".download")) File(file.parentFile, file.name.removeSuffix(".download")) else file
            val artifacts = listOf(
                model,
                metadataFile(model),
                File(model.parentFile, "${model.name}.metadata.download"),
                File(model.parentFile, "${model.name}.download"),
            )
            for (artifact in artifacts) {
                if (artifact.exists() && !artifact.delete()) failed.add(artifact)
            }
            Log.i(TAG, "Deleted QNN model: ${model.absolutePath}")
        }
        return failed
    }

    private fun moveChecked(source: File, destination: File) {
        if (destination.exists() && !destination.delete()) {
            error("Failed to replace ${destination.absolutePath}")
        }
        check(source.renameTo(destination)) {
            "Failed to move ${source.absolutePath} to ${destination.absolutePath}"
        }
    }

    private fun deleteInvalidArtifacts(file: File) {
        listOf(
            file,
            metadataFile(file),
            File(file.parentFile, "${file.name}.metadata.download"),
            File(file.parentFile, "${file.name}.download"),
        )
            .filter(File::exists)
            .forEach { artifact ->
                if (!artifact.delete()) Log.w(TAG, "Failed to delete ${artifact.absolutePath}")
            }
    }

    private fun metadataFile(file: File): File = File(file.parentFile, "${file.name}.metadata")

    private fun migrateLegacyCache(context: Context, directory: File, fileName: String) {
        val destination = File(directory, fileName)
        val legacy = File(context.cacheDir, fileName)
        if (destination.exists() || !legacy.isFile || legacy.length() <= 0) return
        try {
            if (!legacy.renameTo(destination)) {
                legacy.copyTo(destination, overwrite = false)
                check(legacy.delete()) { "Failed to remove migrated cache file" }
            }
            Log.i(TAG, "Migrated model from cache: ${destination.absolutePath}")
        } catch (e: Exception) {
            Log.w(TAG, "Could not migrate legacy cache model $fileName", e)
        }
    }

    private fun ByteArray.toHex(): String = joinToString("") {
        String.format(Locale.ROOT, "%02x", it.toInt() and 0xFF)
    }
}
