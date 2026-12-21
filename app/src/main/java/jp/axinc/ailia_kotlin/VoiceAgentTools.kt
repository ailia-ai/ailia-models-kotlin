package jp.axinc.ailia_kotlin

import org.json.JSONObject
import org.json.JSONArray
import java.io.File
import java.util.concurrent.CancellationException

/** Tool definitions and sample device state, owned by the model worker. */
internal class VoiceAgentTools {
    private var temperature: Double? = null
    fun reset() { temperature = null }

    /**
     * 写真ツールを使えるか。falseのときは定義から外し、呼ばれても撮影しない。
     * Gemmaの画像エンコーダ(mmproj)を開けない端末で使う([QnnSupport.voiceAgentPhotoSupported])。
     */
    var photoEnabled: Boolean = true

    fun definitions(): String = definitions(photoEnabled)

    internal fun definitions(photo: Boolean): String = JSONArray(DEFINITIONS).apply {
        if (!photo) {
            for (index in length() - 1 downTo 0) {
                if (getJSONObject(index).getJSONObject("function").getString("name") == TAKE_PHOTO) remove(index)
            }
        }
        temperature?.let {
            getJSONObject(0).getJSONObject("function").put("description", "エアコンの設定温度を変更します。現在は${it}度です。")
        }
    }.toString()

    fun execute(name: String, arguments: String, onTemperature: (Double) -> Unit,
                takePhoto: () -> File): String = try {
        val args = JSONObject(arguments)
        when (name) {
            AiliaToolUseSample.TOOL_NAME -> {
                val value = args.getDouble("temperature")
                require(value.isFinite()) { "設定温度は有限の数値で指定してください" }
                temperature = value
                onTemperature(value)
                JSONObject().put("status", "ok").put("temperature", value).toString()
            }
            // The text was already shown and spoken from the generated call
            SPEAK -> JSONObject().put("status", "spoken").toString()
            TAKE_PHOTO -> {
                check(photoEnabled) { "この端末では写真を撮影できません" }
                takePhoto()
                JSONObject().put("status", "ok").put("message", "写真を撮影しました。").toString()
            }
            else -> JSONObject().put("error", "unknown tool: $name").toString()
        }
    } catch (cancelled: CancellationException) {
        throw cancelled
    } catch (error: Exception) {
        JSONObject().put("error", error.message ?: "ツールを実行できませんでした").toString()
    }

    companion object {
        const val TAKE_PHOTO = "take_photo"
        /**
         * Replies are returned as a call of this function instead of plain text. Gemma 4 E2B stops calling the
         * device tools when the system prompt asks for spoken, Markdown-free replies, so the speaking style is
         * described here, on the argument the reply is written into.
         */
        const val SPEAK = "speak"
        val DEFINITIONS = """
            [{"type":"function","function":{
                "name":"${AiliaToolUseSample.TOOL_NAME}",
                "description":"Set the air conditioner temperature.",
                "parameters":{"type":"object","properties":{
                    "temperature":{"type":"number","description":"Target temperature in degrees Celsius."}},
                    "required":["temperature"]}
            }},{"type":"function","function":{
                "name":"$TAKE_PHOTO",
                "description":"Take one photo using the device camera.",
                "parameters":{"type":"object","properties":{}}
            }},{"type":"function","function":{
                "name":"$SPEAK",
                "description":"Say something to the user. Every reply to the user must be given with this function. The text is read aloud by a text-to-speech engine.",
                "parameters":{"type":"object","properties":{
                    "text":{"type":"string","description":"What to say, in plain spoken Japanese: two to four short sentences that get to the point, each ending with 。, ？ or ！. No Markdown, asterisks, headings, bullet points, numbered lists, parentheses, emoji or URLs."}},
                    "required":["text"]}
            }}]
        """.trimIndent()
    }
}
