package jp.axinc.ailia_kotlin

import org.junit.Assert.*
import org.junit.Test
import java.util.concurrent.CancellationException
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class VoiceAgentSpeechQueueTest {
    private fun pcm(ms: Int, channels: Int = 1) =
        AudioUtil.WavFileData(24000, channels, FloatArray(ms * 24 * channels))

    @Test(timeout = 5000) fun qwenBufferSelectionControlsWhenPlaybackStarts() {
        val worker = Executors.newSingleThreadExecutor()
        try {
            for (ms in VoiceAgentQwenPlayback.BUFFER_OPTIONS_MS) {
                val source = VoiceAgentAudioSource<AudioUtil.WavFileData> {}
                val playback = VoiceAgentQwenPlayback(source, ms)
                val start = worker.submit<AudioUtil.WavFileData> { playback.awaitStart() }
                val chunks = if (ms == 0) listOf(pcm(80)) else List(ms / 640) { pcm(640) }
                for (chunk in chunks.dropLast(1)) {
                    source.emit(chunk)
                    while (!source.waitingForAudio && !start.isDone) Thread.sleep(1)
                    assertFalse("Started before $ms ms", start.isDone)
                }
                source.emit(chunks.last())
                assertSame(chunks.first(), start.get(1, TimeUnit.SECONDS))
                source.finish()
                for (chunk in chunks.drop(1)) assertSame(chunk, playback.next())
                assertNull(playback.next())
            }
        } finally {
            worker.shutdownNow()
        }
    }

    @Test(timeout = 5000) fun qwenStartsAt1920msAndPlaysEachChunkOnce() {
        val source = VoiceAgentAudioSource<AudioUtil.WavFileData> {}
        val playback = VoiceAgentQwenPlayback(source)
        val first = pcm(960)
        val second = pcm(960)
        source.emit(first)
        source.emit(second)
        assertSame(first, playback.awaitStart())
        assertTrue(source.waitingForAudio)
        assertFalse(playback.waitingForAudio)
        assertSame(second, playback.next())
        assertTrue(playback.waitingForAudio)
        val last = pcm(80)
        source.emit(last)
        source.finish()
        assertSame(last, playback.next())
        assertNull(playback.next())
    }

    @Test(timeout = 5000) fun qwenStartsAfterThree640msStereoChunksBeyondQueueCapacity() {
        val source = VoiceAgentAudioSource<AudioUtil.WavFileData> {}
        val playback = VoiceAgentQwenPlayback(source)
        val chunks = List(3) { pcm(640, channels = 2) }
        val worker = Executors.newSingleThreadExecutor()
        try {
            val start = worker.submit<AudioUtil.WavFileData> { playback.awaitStart() }
            chunks.dropLast(1).forEach(source::emit)
            while (!source.waitingForAudio && !start.isDone) Thread.sleep(1)
            assertFalse(start.isDone)
            source.emit(chunks.last())
            assertSame(chunks.first(), start.get(2, TimeUnit.SECONDS))
            assertTrue(source.waitingForAudio)
            source.finish()
            for (chunk in chunks.drop(1)) assertSame(chunk, playback.next())
            assertNull(playback.next())
        } finally {
            worker.shutdownNow()
        }
    }

    @Test(timeout = 5000) fun qwenTextEndStartsBufferedAudioWhileSynthesisContinues() {
        val worker = Executors.newSingleThreadExecutor()
        val first = pcm(640)
        val last = pcm(80)
        val started = CountDownLatch(1)
        val firstReady = CountDownLatch(1)
        try {
            VoiceAgentStreamingSpeech.qwen3<AudioUtil.WavFileData>({}, worker, synthesize = { next, _, emit ->
                assertEquals("前半", next())
                emit(first)
                firstReady.countDown()
                // No new PCM or text read until the player starts.
                assertTrue(started.await(2, TimeUnit.SECONDS))
                assertEquals("後半", next())
                assertNull(next())
                emit(last)
            }) { source, _ ->
                val playback = VoiceAgentQwenPlayback(source)
                assertSame(first, playback.awaitStart())
                started.countDown()
                assertSame(last, playback.next())
                assertNull(playback.next())
            }.use { speech ->
                speech.update("前半", true)
                assertTrue(firstReady.await(2, TimeUnit.SECONDS))
                assertFalse(started.await(100, TimeUnit.MILLISECONDS))
                speech.update("後半", true)
                speech.finish()
            }
        } finally {
            worker.shutdownNow()
        }
    }

    @Test(timeout = 5000) fun qwenStartsWithFirstChunkWhenTextIsAlreadyComplete() {
        val source = VoiceAgentAudioSource<AudioUtil.WavFileData>(textFinished = { true }) {}
        val playback = VoiceAgentQwenPlayback(source)
        val first = pcm(80)
        source.emit(first)
        assertSame(first, playback.awaitStart())
        val last = pcm(640)
        source.emit(last)
        source.finish()
        assertSame(last, playback.next())
        assertNull(playback.next())
    }

    @Test(timeout = 5000) fun qwenPlaysShortReplyAsSoonAsSynthesisFinishes() {
        val source = VoiceAgentAudioSource<AudioUtil.WavFileData> {}
        val playback = VoiceAgentQwenPlayback(source)
        val only = pcm(320)
        source.emit(only)
        source.finish()
        assertSame(only, playback.awaitStart())
        assertFalse(playback.waitingForAudio)
        assertNull(playback.next())
    }

    @Test(timeout = 5000) fun qwenCancellationWhileBufferingStopsBeforePlayback() {
        val cancelled = AtomicBoolean()
        val source = VoiceAgentAudioSource<AudioUtil.WavFileData> {
            if (cancelled.get()) throw CancellationException()
        }
        source.emit(pcm(640))
        val playback = VoiceAgentQwenPlayback(source)
        val worker = Executors.newSingleThreadExecutor()
        try {
            val start = worker.submit<AudioUtil.WavFileData> { playback.awaitStart() }
            while (!source.waitingForAudio) Thread.sleep(1)
            cancelled.set(true)
            val error = assertThrows(java.util.concurrent.ExecutionException::class.java) {
                start.get(2, TimeUnit.SECONDS)
            }
            assertTrue(error.cause is CancellationException)
        } finally {
            worker.shutdownNow()
        }
    }

    @Test fun onlyWaitsForAnEmptyQueueWhileTheProducerIsActive() {
        val source = VoiceAgentAudioSource<Int> {}
        assertTrue(source.waitingForAudio)
        source.emit(1)
        assertFalse(source.waitingForAudio)
        assertEquals(1, source())
        assertTrue(source.waitingForAudio)
        source.emit(2)
        source.finish()
        assertFalse(source.waitingForAudio)
        assertEquals(2, source())
        assertFalse(source.waitingForAudio)
        assertNull(source())
    }

    @Test(timeout = 5000) fun qwenBatchesQueuedDeltasWithoutWaitingOrFlushingBetweenRounds() {
        val executor = Executors.newSingleThreadExecutor()
        val owner = executor.submit<Thread> { Thread.currentThread() }.get()
        val resume = CountDownLatch(1)
        val played = LinkedBlockingQueue<String>()
        val streams = AtomicInteger()
        try {
            VoiceAgentStreamingSpeech.qwen3<String>({}, executor, synthesize = { next, _, emit ->
                assertSame(owner, Thread.currentThread())
                streams.incrementAndGet()
                emit(checkNotNull(next()))
                // Simulate Gemma getting ahead while the first chunk is being synthesized.
                assertTrue(resume.await(2, TimeUnit.SECONDS))
                while (true) emit(next() ?: break)
                emit("END")
            }) { next, _ ->
                while (true) played.add(next() ?: break)
            }.use { speech ->
                speech.update("こん", false)
                assertEquals("こん", played.poll(2, TimeUnit.SECONDS))
                speech.update("こんにちは。次は、3.5！\n", false)
                speech.update("こんにちは。次は、3.5！\n", true)
                speech.update(" \uD83D", false)
                speech.update(" 😀です", true)
                resume.countDown()
                assertEquals("にちは。次は、3.5！\n 😀です", played.poll(2, TimeUnit.SECONDS))
                speech.update("最後", true)
                speech.finish()
            }
            assertEquals(1, streams.get())
            assertEquals(listOf("最後", "END"), played.toList())
        } finally {
            executor.shutdownNow()
        }
    }

    @Test(timeout = 5000) fun qwenStartsImmediatelyAndCanRestartAfterCancellation() {
        val executor = Executors.newSingleThreadExecutor()
        val started = LinkedBlockingQueue<Thread>()
        val ended = AtomicInteger()
        val played = LinkedBlockingQueue<String>()
        fun response() = VoiceAgentStreamingSpeech.qwen3<String>({}, executor, synthesize = { next, _, emit ->
            started.add(Thread.currentThread())
            try {
                while (true) emit(next() ?: break)
            } finally {
                ended.incrementAndGet()
            }
        }) { next, _ -> while (true) played.add(next() ?: break) }
        try {
            val owner = executor.submit<Thread> { Thread.currentThread() }.get()
            response().use {
                assertSame(owner, started.poll(1, TimeUnit.SECONDS))
                it.update("中断", false)
                assertEquals("中断", played.poll(1, TimeUnit.SECONDS))
            }
            assertEquals(1, ended.get())
            response().use {
                assertSame(owner, started.poll(1, TimeUnit.SECONDS))
                it.update("次の応答", false)
                assertEquals("次の応答", played.poll(1, TimeUnit.SECONDS))
                it.finish()
            }
            assertEquals(2, ended.get())
        } finally {
            executor.shutdownNow()
        }
    }

    @Test fun splitsPhrasesAndPreservesPunctuationQuotesAndUnterminatedTail() {
        assertEquals(listOf("こんにちは、", "私はアシスタントです。", "「元気ですか！？」", "はい！", "続きです"),
            voiceAgentSpeechSegments("こんにちは、私はアシスタントです。「元気ですか！？」 はい！\n続きです"))
        assertEquals(listOf("Hello,", "world!", "How are you?", "Fine."),
            voiceAgentSpeechSegments("Hello, world! How are you? Fine."))
        assertEquals(listOf("価格は1,234.56円、", "比率は０．５です。"),
            voiceAgentSpeechSegments("価格は1,234.56円、比率は０．５です。"))
        assertEquals(listOf("改行", "区切り"), voiceAgentSpeechSegments("改行\r\n区切り"))
        assertTrue(voiceAgentSpeechSegments("  \n。！？ ").isEmpty())
    }

    @Test(timeout = 5000) fun startsPlaybackBeforeAllSynthesisAndPreservesOrderWithBackpressure() {
        val playbackStarted = CountDownLatch(1)
        val fourSynthesized = CountDownLatch(1)
        val releasePlayback = CountDownLatch(1)
        val count = AtomicInteger()
        val played = mutableListOf<String>()
        val error = AtomicReference<Throwable?>()
        val producerThread = AtomicReference<Thread>()
        val caller = Thread {
            try {
                producerThread.set(Thread.currentThread())
                voiceAgentQueueSpeech((1..8).map { "$it。" }, {}, { text ->
                    assertSame(producerThread.get(), Thread.currentThread())
                    if (count.incrementAndGet() == 2) assertTrue(playbackStarted.await(2, TimeUnit.SECONDS))
                    if (count.get() == 4) fourSynthesized.countDown()
                    text
                }, { text, checkActive ->
                    assertNotSame(producerThread.get(), Thread.currentThread())
                    if (text == "1。") {
                        playbackStarted.countDown()
                        assertTrue(releasePlayback.await(2, TimeUnit.SECONDS))
                    }
                    checkActive()
                    played += text
                })
            } catch (failure: Throwable) { error.set(failure) }
        }
        caller.start()
        try {
            assertTrue(fourSynthesized.await(2, TimeUnit.SECONDS))
            // One playing, two queued, and the fourth clip blocked while enqueueing.
            Thread.sleep(100)
            assertEquals(4, count.get())
        } finally {
            releasePlayback.countDown()
            caller.join(2000)
        }
        assertFalse(caller.isAlive)
        error.get()?.let { throw it }
        assertEquals((1..8).map { "$it。" }, played)
    }

    @Test(timeout = 5000) fun cancellationDropsQueuedClipsAndJoinsPlayback() {
        val cancelled = AtomicBoolean(false)
        val playbackStarted = CountDownLatch(1)
        val fourSynthesized = CountDownLatch(1)
        val playbackExited = AtomicBoolean(false)
        val error = AtomicReference<Throwable?>()
        val played = mutableListOf<String>()
        val count = AtomicInteger()
        val caller = Thread {
            try {
                voiceAgentQueueSpeech((1..8).map { "$it。" }, {
                    if (cancelled.get()) throw CancellationException()
                }, { text ->
                    if (count.incrementAndGet() == 2) assertTrue(playbackStarted.await(2, TimeUnit.SECONDS))
                    if (count.get() == 4) fourSynthesized.countDown()
                    text
                }, { text, checkActive ->
                    played += text
                    playbackStarted.countDown()
                    try {
                        while (true) { checkActive(); Thread.sleep(5) }
                    } finally { playbackExited.set(true) }
                })
            } catch (failure: Throwable) { error.set(failure) }
        }
        caller.start()
        try {
            assertTrue(fourSynthesized.await(2, TimeUnit.SECONDS))
        } finally {
            cancelled.set(true)
            caller.join(2000)
        }
        assertFalse(caller.isAlive)
        assertTrue(error.get() is CancellationException)
        assertTrue(playbackExited.get())
        assertEquals(listOf("1。"), played)
    }

    @Test(timeout = 5000) fun streamingSpeechPlaysPhrasesBeforeGenerationFinishes() {
        val played = LinkedBlockingQueue<String>()
        VoiceAgentStreamingSpeech<String>({}, { action -> action { it } }, { text, _ -> played.add(text) }).use {
            it.update("最初の文です。次", false)
            assertEquals("最初の文です。", played.poll(2, TimeUnit.SECONDS))
            it.update("最初の文です。次の文です。終", false)
            assertEquals("次の文です。", played.poll(2, TimeUnit.SECONDS))
            it.update("最初の文です。次の文です。終わり", true)
            it.finish()
        }
        assertEquals(listOf("終わり"), played.toList())
    }

    @Test(timeout = 5000) fun closingStreamingSpeechStopsPlaybackStartedDuringGeneration() {
        val playbackStarted = CountDownLatch(1)
        val playbackExited = AtomicBoolean(false)
        val played = LinkedBlockingQueue<String>()
        val speech = VoiceAgentStreamingSpeech<String>({}, { action -> action { it } }) { text, checkActive ->
            played.add(text)
            playbackStarted.countDown()
            try { while (true) { checkActive(); Thread.sleep(5) } }
            finally { playbackExited.set(true) }
        }
        // Generation fails after two phrases were queued: the clip being played stops, the next is dropped.
        speech.update("一つ目。二つ目。三", false)
        assertTrue(playbackStarted.await(2, TimeUnit.SECONDS))
        speech.close()
        assertTrue(playbackExited.get())
        assertEquals(listOf("一つ目。"), played.toList())
    }

    @Test(timeout = 5000) fun playbackFailureReachesProducerInsteadOfLeavingItBlocked() {
        val failure = IllegalStateException("playback failed")
        try {
            voiceAgentQueueSpeech((1..10).map { "$it。" }, {}, { it }, { _, _ -> throw failure })
            fail("Playback failure should propagate")
        } catch (actual: IllegalStateException) { assertSame(failure, actual) }
    }

    @Test(timeout = 5000) fun synthesisFailureStopsAndJoinsPlayback() {
        val playbackStarted = CountDownLatch(1)
        val playbackExited = AtomicBoolean(false)
        val failure = IllegalStateException("synthesis failed")
        try {
            voiceAgentQueueSpeech(listOf("最初。", "次。"), {}, { text ->
                if (text == "次。") {
                    assertTrue(playbackStarted.await(2, TimeUnit.SECONDS))
                    throw failure
                }
                text
            }, { _, checkActive ->
                playbackStarted.countDown()
                try { while (true) { checkActive(); Thread.sleep(5) } }
                finally { playbackExited.set(true) }
            })
            fail("Synthesis failure should propagate")
        } catch (actual: IllegalStateException) { assertSame(failure, actual) }
        assertTrue(playbackExited.get())
    }
}
