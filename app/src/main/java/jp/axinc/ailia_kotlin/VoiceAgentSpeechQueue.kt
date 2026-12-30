package jp.axinc.ailia_kotlin

import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CancellationException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executor
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

private const val SPEECH_PUNCTUATION = "。、！？!?.,，．"
private const val SPEECH_CLOSINGS = "」』）)]】〉》”’\"'"

/** One push per phrase. Keep spaces for English and wait for a digit after a possible decimal separator. */
internal fun qwenPhrases(nextText: () -> String?): Sequence<String> = sequence {
    val pending = StringBuilder()
    var index = 0
    while (true) {
        val delta = nextText() ?: break
        pending.append(delta)
        var start = 0
        while (index < pending.length) {
            val c = pending[index]
            if (c in ".,，．" && index > 0 && pending[index - 1].isDigit()) {
                if (index == pending.lastIndex) break
                if (pending[index + 1].isDigit()) {
                    index++
                    continue
                }
            }
            index++
            if (c !in SPEECH_PUNCTUATION && c != '\n' && c != '\r') continue
            while (index < pending.length && (pending[index] in SPEECH_PUNCTUATION ||
                    pending[index] in SPEECH_CLOSINGS)) index++
            if ((start until index).none { pending[it].isLetterOrDigit() }) continue
            yield(pending.substring(start, index))
            start = index
        }
        pending.delete(0, start)
        index -= start
    }
    if (pending.isNotBlank()) yield(pending.toString())
}

/** Keep punctuation and closing quotes with the preceding phrase; do not split decimal numbers. */
internal fun voiceAgentSpeechSegments(text: String): List<String> {
    val segments = mutableListOf<String>()
    val pending = StringBuilder()
    var boundary = false
    fun flush() {
        val phrase = pending.toString().trim()
        if (phrase.any { it.isLetterOrDigit() }) segments += phrase
        else if (phrase.isNotEmpty() && segments.isNotEmpty()) segments[segments.lastIndex] += phrase
        pending.setLength(0)
        boundary = false
    }
    for ((index, char) in text.withIndex()) {
        val numericSeparator = char in ".,，．" && index > 0 && index + 1 < text.length &&
            text[index - 1].isDigit() && text[index + 1].isDigit()
        val separator = char in SPEECH_PUNCTUATION && !numericSeparator
        if (char == '\n' || char == '\r') {
            flush()
            continue
        }
        if (boundary && !char.isWhitespace() && !separator && char !in SPEECH_CLOSINGS) flush()
        pending.append(char)
        if (separator) boundary = true
    }
    flush()
    return segments
}

/** Accept cumulative, filtered generation previews; flush the unterminated tail once per round. */
internal class VoiceAgentSpeechText {
    private var consumed = 0

    fun update(text: String, complete: Boolean): List<String> {
        val pending = text.substring(consumed.coerceAtMost(text.length))
        var readyEnd = 0
        var boundary = false
        for ((index, char) in pending.withIndex()) {
            if (char == '\n' || char == '\r') {
                readyEnd = index + 1
                boundary = false
                continue
            }
            // Wait one character for decimals and trailing quotes, including across MTP batches.
            if (char in ".,，．" && index > 0 && pending[index - 1].isDigit() &&
                index == pending.lastIndex && !complete) break
            val numericSeparator = char in ".,，．" && index > 0 && index < pending.lastIndex &&
                pending[index - 1].isDigit() && pending[index + 1].isDigit()
            val separator = char in SPEECH_PUNCTUATION && !numericSeparator
            if (boundary && !char.isWhitespace() && !separator && char !in SPEECH_CLOSINGS) readyEnd = index
            if (!char.isWhitespace() && char !in SPEECH_CLOSINGS) boundary = separator
        }
        if (complete) readyEnd = pending.length
        val result = voiceAgentSpeechSegments(pending.substring(0, readyEnd))
        consumed = if (complete) 0 else consumed + readyEnd
        return result
    }
}

/** Gemma sends cumulative previews and a final value per tool round. Keep the stream open across rounds. */
internal class VoiceAgentTextDeltas {
    private var consumed = 0

    fun update(text: String, complete: Boolean): List<String> {
        val end = if (!complete && text.lastOrNull()?.isHighSurrogate() == true) text.length - 1 else text.length
        val delta = if (end > consumed) text.substring(consumed, end) else ""
        consumed = if (complete) 0 else maxOf(consumed, end)
        return if (delta.isEmpty()) emptyList() else listOf(delta)
    }
}

/** Single consumer. Once data or the end marker is ready, reading will not wait for synthesis. */
internal class VoiceAgentAudioSource<T : Any>(
    private val textFinished: () -> Boolean = { false },
    private val checkRunning: () -> Unit,
) {
    private val queue = ArrayBlockingQueue<T>(2)
    @Volatile private var finished = false

    val waitingForAudio: Boolean get() = !finished && queue.isEmpty()

    fun emit(audio: T) {
        checkRunning()
        while (!queue.offer(audio, 50, TimeUnit.MILLISECONDS)) checkRunning()
    }

    fun finish() { finished = true }

    // Only preloading may stop early. Normal reads keep draining PCM until synthesis finishes.
    operator fun invoke(stopOnTextEnd: Boolean = false): T? {
        while (true) {
            checkRunning()
            if (stopOnTextEnd && textFinished()) return null
            if (finished) return queue.poll()
            val audio = queue.poll(20, TimeUnit.MILLISECONDS) ?: continue
            checkRunning()
            return audio
        }
    }
}

/** The LLM only queues input. The voice worker owns synthesis and a second worker owns PCM playback. */
internal class VoiceAgentStreamingSpeech<T : Any> private constructor(
    private val checkActive: () -> Unit,
    private val input: (String, Boolean) -> List<String>,
    executor: Executor,
    produce: (nextText: () -> String?, check: () -> Unit, emit: (T) -> Unit) -> Unit,
    playStream: (nextAudio: VoiceAgentAudioSource<T>, check: () -> Unit) -> Unit,
    private val batchDeltas: Boolean = false,
) : AutoCloseable {
    /** GPT-SoVITS synthesizes an independent clip for each phrase. */
    constructor(
        checkActive: () -> Unit,
        withSynthesis: (action: (synthesize: (String) -> T) -> Unit) -> Unit,
        play: (T, checkActive: () -> Unit) -> Unit,
    ) : this(checkActive, VoiceAgentSpeechText()::update,
        Executor { Thread(it, "VoiceAgentSynthesis").start() },
        { next, _, emit -> withSynthesis { synthesize ->
            while (true) emit(synthesize(next() ?: break))
        } },
        { next, check -> while (true) play(next() ?: break, check) })

    companion object {
        /** Qwen3-TTS takes all available text per push, then one end-of-response marker. */
        fun <T : Any> qwen3(
            checkActive: () -> Unit,
            executor: Executor,
            synthesize: (nextText: () -> String?, check: () -> Unit, emit: (T) -> Unit) -> Unit,
            playStream: (nextAudio: VoiceAgentAudioSource<T>, check: () -> Unit) -> Unit,
        ) = VoiceAgentStreamingSpeech(checkActive, VoiceAgentTextDeltas()::update, executor, synthesize, playStream,
            batchDeltas = true)
    }

    private val pending = LinkedBlockingQueue<String>()
    @Volatile private var textFinished = false
    private val stopped = AtomicBoolean(false)
    private val failure = AtomicReference<Throwable?>(null)
    private val done = CountDownLatch(1)

    init {
        executor.execute {
            try {
                voiceAgentAudioQueue<T>(::checkRunning, { check, emit ->
                    produce({ nextText(check) }, check, emit)
                }, playStream, textFinished = { textFinished })
            } catch (error: Throwable) {
                if (!stopped.get()) failure.compareAndSet(null, error)
            } finally {
                done.countDown()
            }
        }
    }

    fun checkRunning() {
        checkActive()
        failure.get()?.let { throw it }
        if (stopped.get()) throw CancellationException()
    }

    fun update(text: String, complete: Boolean) {
        checkRunning()
        pending.addAll(input(text, complete))
    }

    private fun nextText(check: () -> Unit): String? {
        while (true) {
            check()
            val text = pending.poll(50, TimeUnit.MILLISECONDS) ?: continue
            if (text.isEmpty()) return null
            if (!batchDeltas || pending.isEmpty()) return text
            // Only the voice worker consumes text. Leave finish()'s marker for the next read.
            return buildString {
                append(text)
                while (!pending.peek().isNullOrEmpty()) {
                    check()
                    append(pending.poll() ?: break)
                }
            }
        }
    }

    fun finish() {
        checkRunning()
        // update(complete = true) can end just one tool round. Only finish() ends the whole reply.
        textFinished = true
        pending.add("")
        while (!done.await(50, TimeUnit.MILLISECONDS)) checkRunning()
        checkRunning()
    }

    override fun close() {
        stopped.set(true)
        pending.clear()
        // Wait for streamingEnd and playback cleanup before reusing or releasing the resident model.
        var interrupted = false
        while (done.count != 0L) {
            try { done.await() } catch (_: InterruptedException) { interrupted = true }
        }
        if (interrupted) Thread.currentThread().interrupt()
    }
}

internal fun <T : Any> voiceAgentQueueSpeech(
    segments: List<String>,
    checkActive: () -> Unit,
    synthesize: (String) -> T,
    play: (T, checkActive: () -> Unit) -> Unit,
) = voiceAgentAudioQueue<T>(checkActive, { check, emit ->
    for (segment in segments) {
        check()
        emit(synthesize(segment))
    }
}, { next, check -> while (true) play(next() ?: break, check) })

/** Bound synthesis to two queued buffers. Both workers observe cancellation and each other's failures. */
private fun <T : Any> voiceAgentAudioQueue(
    checkActive: () -> Unit,
    produce: (check: () -> Unit, emit: (T) -> Unit) -> Unit,
    playStream: (nextAudio: VoiceAgentAudioSource<T>, check: () -> Unit) -> Unit,
    textFinished: () -> Boolean = { false },
) {
    val stopped = AtomicBoolean(false)
    val failure = AtomicReference<Throwable?>(null)
    fun checkRunning() {
        checkActive()
        failure.get()?.let { throw it }
        if (stopped.get()) throw CancellationException()
    }
    val audio = VoiceAgentAudioSource<T>(textFinished, ::checkRunning)
    val playback = Thread({
        try {
            playStream(audio, ::checkRunning)
        } catch (error: Throwable) {
            if (!stopped.get()) failure.compareAndSet(null, error)
        }
    }, "VoiceAgentPlayback")
    playback.start()
    try {
        produce(::checkRunning, audio::emit)
        audio.finish()
        while (playback.isAlive) {
            checkRunning()
            playback.join(50)
        }
        checkRunning()
    } finally {
        stopped.set(true)
        playback.interrupt()
        // Join even if the caller was interrupted: never let stale PCM escape into the next turn.
        var interrupted = false
        while (playback.isAlive) {
            try { playback.join() } catch (_: InterruptedException) { interrupted = true }
        }
        if (interrupted) Thread.currentThread().interrupt()
    }
}
