package jp.axinc.ailia_kotlin

import kotlin.math.sqrt

/** Preload the start of each Qwen3-TTS reply on the playback thread. */
internal class VoiceAgentQwenPlayback(
    private val source: VoiceAgentAudioSource<AudioUtil.WavFileData>,
    private val startBufferMs: Int = DEFAULT_BUFFER_MS,
) {
    private val buffered = ArrayDeque<AudioUtil.WavFileData>()
    val waitingForAudio: Boolean get() = buffered.isEmpty() && source.waitingForAudio

    fun awaitStart(): AudioUtil.WavFileData {
        val first = checkNotNull(source()) { "Qwen3-TTSが音声を生成できませんでした" }
        // Consume as we wait: short chunks may need more than the two slots in the producer queue.
        var frames = first.audioData.size / first.channels
        while (frames * 1000L < first.sampleRate.toLong() * startBufferMs) {
            val chunk = source(stopOnTextEnd = true) ?: break
            check(chunk.sampleRate == first.sampleRate && chunk.channels == first.channels)
            buffered.addLast(chunk)
            frames += chunk.audioData.size / chunk.channels
        }
        return first
    }

    fun next(): AudioUtil.WavFileData? = buffered.removeFirstOrNull() ?: source()

    companion object {
        const val DEFAULT_BUFFER_MS = 1920
        val BUFFER_OPTIONS_MS = listOf(0, 640, 1280, DEFAULT_BUFFER_MS, 2560, 3200)
    }
}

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

/** A frame boundary inside the longest quiet run, ignoring initial silence before the voice starts. */
internal fun voiceAgentPauseFrame(clip: AudioUtil.WavFileData, firstChunk: Boolean = false): Int? {
    val window = (clip.sampleRate / 200).coerceAtLeast(1) // 5 ms
    val size = window * clip.channels
    val windows = clip.audioData.size / size
    if (windows < 8) return null
    val rms = FloatArray(windows) { i ->
        var power = 0f
        for (j in i * size until (i + 1) * size) {
            val sample = clip.audioData[j]
            power += sample * sample
        }
        sqrt(power / size)
    }
    // Relative to the loudest window, bounded for very quiet voices and sharp transients.
    val quiet = (rms.maxOrNull()!! * .07f).coerceIn(.002f, .012f)
    // On startup there is no preceding chunk to cover synthesis. Play the first 480 ms
    // straight through (or 3/4 of a shorter chunk) before considering a pause.
    val start = if (firstChunk) minOf(96, windows * 3 / 4) else 0
    var run = 0
    var longest = 0
    var center = 0
    var heardVoice = false
    for (i in rms.indices) {
        if (rms[i] > quiet) {
            heardVoice = true
            run = 0
        } else if (heardVoice && i >= start) {
            run++
            if (run >= longest) {
                longest = run
                center = i + 1 - run / 2
            }
        }
    }
    // With no clear pause, prefer a low-energy 10 ms valley near the end. Ties go to the later cut.
    if (longest < 3) {
        var minimum = Float.POSITIVE_INFINITY
        for (i in maxOf(windows / 2, start + 1) until windows) {
            val level = rms[i - 1] + rms[i]
            if (level <= minimum) {
                minimum = level
                center = i
            }
        }
    }
    return center * window
}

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
