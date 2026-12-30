package jp.axinc.ailia_kotlin

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.os.Build
import android.os.SystemClock
import android.util.Log
import kotlin.math.roundToInt

/** PCM output and playback-position waveform sampling, independent of models and session state. */
internal class VoiceAgentPlayer {
    private val playbackLock = Any()
    private var playbackTrack: AudioTrack? = null
    @Volatile private var lastOutputEndMs = 0L

    /** The speaker/room can still be audible just after AudioTrack has drained or been flushed. */
    val remainingOutputSettleMs: Long get() = if (lastOutputEndMs == 0L) 0 else
        (OUTPUT_SETTLE_MS - (SystemClock.elapsedRealtime() - lastOutputEndMs)).coerceAtLeast(0)

    companion object {
        const val OUTPUT_SETTLE_MS = 400L

        /** これより短い音声は聞き取れないため再生しない(記号だけの文で数サンプルの音声が返ることがある)。 */
        private const val MIN_PLAYABLE_MS = 20
        private const val LOW_WATER_MS = 60
    }

    /** Call serially on a worker. Small buffers keep cancellation responsive during long answers. */
    fun play(clip: AudioUtil.WavFileData, checkActive: () -> Unit, onWaveform: (FloatArray) -> Unit) {
        checkActive()
        val audio = clip.audioData
        val channels = clip.channels
        val rate = clip.sampleRate
        require(audio.isNotEmpty() && channels in 1..2 && rate > 0) { "合成音声の形式が不正です" }
        val frames = audio.size / channels
        if (frames < rate * MIN_PLAYABLE_MS / 1000) {
            Log.d("VoiceAgent", "Skipping a $frames-frame clip that is too short to hear")
            return
        }
        playStream(clip, { null }, checkActive, { false }, onWaveform)
    }

    /** Keep one AudioTrack for all PCM chunks, including any extended pauses. */
    fun playStream(first: AudioUtil.WavFileData, next: () -> AudioUtil.WavFileData?,
                   checkActive: () -> Unit, waitingForAudio: () -> Boolean,
                   onWaveform: (FloatArray) -> Unit) {
        checkActive()
        val rate = first.sampleRate
        val channels = first.channels
        val mask = if (channels == 1) AudioFormat.CHANNEL_OUT_MONO else AudioFormat.CHANNEL_OUT_STEREO
        val minimum = AudioTrack.getMinBufferSize(rate, mask, AudioFormat.ENCODING_PCM_16BIT)
        check(minimum > 0) { "音声出力を初期化できません" }
        val bufferBytes = maxOf(minimum, rate / 5 * channels * 2)
        val track = AudioTrack(AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA)
            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build(),
            AudioFormat.Builder().setSampleRate(rate).setChannelMask(mask).setEncoding(AudioFormat.ENCODING_PCM_16BIT).build(),
            bufferBytes, AudioTrack.MODE_STREAM, android.media.AudioManager.AUDIO_SESSION_ID_GENERATE)
        try {
            check(track.state == AudioTrack.STATE_INITIALIZED) { "音声出力を初期化できません" }
            val threshold = startThresholdFrames(track, bufferBytes / (channels * 2))
            synchronized(playbackLock) {
                checkActive()
                playbackTrack = track
                track.play()
            }
            var clip = first
            var firstFrame = 0
            while (true) {
                check(clip.sampleRate == rate && clip.channels == channels && clip.audioData.isNotEmpty())
                val pcm = ShortArray(clip.audioData.size) {
                    (clip.audioData[it].coerceIn(-1f, 1f) * 32767).roundToInt().toShort()
                }
                var offset = 0
                fun writeUntil(end: Int) {
                    while (offset < end) {
                        checkActive()
                        val count = minOf(rate / 20 * channels, end - offset)
                        val written = track.write(pcm, offset, count)
                        check(written > 0) { "音声出力に失敗しました ($written)" }
                        offset += written
                        waveform(clip, (track.playbackHeadPosition - firstFrame) * channels, onWaveform)
                    }
                }
                val pause = if (waitingForAudio()) voiceAgentPauseFrame(clip, firstFrame == 0) else null
                if (pause != null) {
                    val fade = rate / 200
                    writeUntil((pause - fade) * channels)
                    // If PCM arrives before the hardware runs low, keep the original waveform.
                    fun needsSilence(writtenFrames: Int): Boolean {
                        while (waitingForAudio()) {
                            checkActive()
                            if (writtenFrames < threshold ||
                                writtenFrames - track.playbackHeadPosition <= rate * LOW_WATER_MS / 1000) return true
                            Thread.sleep(5)
                        }
                        return false
                    }
                    if (needsSilence(firstFrame + pause - fade)) {
                        voiceAgentFadePause(pcm, channels, pause, fade)
                        writeUntil(pause * channels)
                        val silence = ShortArray(rate / 50 * channels)
                        var added = 0
                        while (needsSilence(firstFrame + pause + added)) {
                            val written = track.write(silence, 0, silence.size)
                            check(written > 0) { "音声出力に失敗しました ($written)" }
                            if (added == 0) onWaveform(floatArrayOf(0f))
                            added += written / channels
                        }
                        // Include the inserted silence in the playhead origin and final drain target.
                        firstFrame += added
                        Log.d("VoiceAgent", "Qwen3-TTS pause at ${pause * 1000 / rate} ms, added ${added * 1000 / rate} ms")
                    }
                }
                writeUntil(pcm.size)
                val following = next() ?: break
                firstFrame += pcm.size / channels
                clip = following
            }
            val frames = firstFrame + clip.audioData.size / channels
            // A short clip or an underrun can leave the last frames below the start threshold.
            val pending = frames - track.playbackHeadPosition
            if (pending in 1 until threshold) {
                checkActive()
                val padding = ShortArray((threshold - pending) * channels)
                check(track.write(padding, 0, padding.size) >= 0) { "音声出力に失敗しました" }
            }
            val deadline = SystemClock.elapsedRealtime() + 5000
            while (track.playbackHeadPosition < frames) {
                checkActive()
                check(SystemClock.elapsedRealtime() < deadline) { "音声出力が停止しました" }
                waveform(clip, (track.playbackHeadPosition - firstFrame) * channels, onWaveform)
                Thread.sleep(40)
            }
        } finally {
            synchronized(playbackLock) {
                if (playbackTrack === track) playbackTrack = null
                try { track.stop() } finally {
                    track.release()
                    lastOutputEndMs = SystemClock.elapsedRealtime()
                }
            }
        }
    }

    /** May be called from the UI thread; the playback worker remains responsible for release. */
    fun silence() = synchronized(playbackLock) {
        playbackTrack?.let { track ->
            lastOutputEndMs = SystemClock.elapsedRealtime()
            runCatching { track.pause(); track.flush() }
                .onFailure { Log.w("VoiceAgent", "Failed to pause playback", it) }
        }
    }

    /** 再生を始めるのに必要なフレーム数。取得できない古いOSでは要求したバッファの大きさを使う。 */
    private fun startThresholdFrames(track: AudioTrack, requestedFrames: Int): Int = when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> maxOf(track.startThresholdInFrames, track.bufferSizeInFrames)
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.M -> track.bufferSizeInFrames
        else -> requestedFrames
    }

    private fun waveform(clip: AudioUtil.WavFileData, offset: Int, onWaveform: (FloatArray) -> Unit) {
        // 無音で埋めた末尾を再生している間は波形を送らない
        if (offset !in clip.audioData.indices) return
        val start = offset.coerceAtLeast(0)
        onWaveform(clip.audioData.copyOfRange(start,
            minOf(start + clip.sampleRate / 20 * clip.channels, clip.audioData.size)))
    }
}
