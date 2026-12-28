package jp.axinc.ailia_kotlin

import kotlin.math.sqrt

/** Excludes only the playback settling window; speech decisions belong to ailia Speech/Silero. */
internal class VoiceAgentInputGate(private val ignoreLeadingSamples: Int = 0) {
    private var samples = 0
    val hasInput: Boolean get() = samples > ignoreLeadingSamples

    fun accept(chunk: FloatArray): FloatArray {
        val skip = (ignoreLeadingSamples - samples).coerceIn(0, chunk.size)
        samples += chunk.size
        return if (skip == 0) chunk else chunk.copyOfRange(skip, chunk.size)
    }
}

/** Audio level is for animation only, never for deciding when to recognize a turn. */
internal fun voiceAgentAudioRms(samples: FloatArray): Float =
    if (samples.isEmpty()) 0f else sqrt(samples.sumOf { (it * it).toDouble() } / samples.size).toFloat()

/** Display only. Start each listening turn sensitive, then leave headroom for sustained speech. */
internal class VoiceAgentMicMeter {
    private var range = INITIAL_RANGE
    private var previous = 0f

    fun reset() {
        range = INITIAL_RANGE
        previous = 0f
    }

    /** Called once per 100 ms recorder chunk. A single spike cannot change the range. */
    fun update(rms: Float): Float {
        val level = (rms - NOISE_FLOOR).coerceAtLeast(0f)
        val sustained = minOf(previous, level)
        previous = level
        val desired = (sustained * 2f).coerceIn(range, MAX_RANGE)
        range += (desired - range) * .25f
        return sqrt((level / range).coerceAtMost(1f))
    }

    private companion object {
        // SH-M35 measured around .002 RMS at rest. These values never gate recognition.
        const val NOISE_FLOOR = .0025f
        const val INITIAL_RANGE = .0125f
        const val MAX_RANGE = .4f
    }
}

/** Only remove the timestamp supplied by AiliaSpeechSample; preserve numbers in the utterance. */
internal fun voiceAgentTranscript(lines: List<String>): String = lines.joinToString(" ") {
    it.replaceFirst(Regex("^\\[\\d+:\\d+ - \\d+:\\d+\\]\\s*"), "").trim()
}.trim()
