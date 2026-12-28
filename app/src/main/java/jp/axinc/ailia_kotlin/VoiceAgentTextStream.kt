package jp.axinc.ailia_kotlin

/**
 * Preview only. Structured SDK responses remain authoritative for history and tool execution.
 * Plain text before the first control section is shown, and so is the text argument of every
 * `speak` call (`<|tool_call>call:speak{text:<|"|>...<|"|>}`) as soon as it is generated, so the
 * reply can be displayed and synthesized phrase by phrase before the call completes.
 */
internal class VoiceAgentTextStream(
    private val trimLeadingWhitespace: Boolean = true,
    private val includeSpeak: Boolean = true,
) {
    private val raw = StringBuilder()

    fun append(delta: String): String {
        raw.append(delta)
        val text = raw.toString()
        // Once a control section starts, defer the rest to the SDK's final parsed content.
        val end = CONTROL_MARKERS.map { text.indexOf(it) }.filter { it >= 0 }.minOrNull() ?: text.length
        val visible = StringBuilder(holdMarkerPrefix(text.substring(0, end), CONTROL_MARKERS))
        // Stream the text of each speak call while it is still being generated.
        var start = if (includeSpeak) text.indexOf(SPEAK_START) else -1
        while (start >= 0) {
            val body = start + SPEAK_START.length
            val close = text.indexOf(STRING_DELIMITER, body)
            visible.append(if (close >= 0) text.substring(body, close) else holdMarkerPrefix(text.substring(body), listOf(STRING_DELIMITER)))
            if (close < 0) break
            start = text.indexOf(SPEAK_START, close)
        }
        val safe = visible.toString()
        return if (trimLeadingWhitespace) safe.trimStart() else safe
    }

    /** Markers may span multiple deltas. Hold their prefix so no internal syntax flashes onscreen. */
    private fun holdMarkerPrefix(visible: String, markers: List<String>): String {
        val opening = visible.lastIndexOf('<')
        return if (opening >= 0 && markers.any { it.startsWith(visible.substring(opening)) }) {
            visible.substring(0, opening)
        } else visible
    }

    companion object {
        private val CONTROL_MARKERS = listOf("<|tool_call>", "<tool_call|>", "<|tool_response>",
            "<tool_response|>", "<|channel>", "<channel|>", "<|turn>", "<turn|>", "<eos>", "<think>")
        private const val STRING_DELIMITER = "<|\"|>"
        private const val SPEAK_START = "<|tool_call>call:${VoiceAgentTools.SPEAK}{text:$STRING_DELIMITER"
    }
}
