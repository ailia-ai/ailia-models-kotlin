package jp.axinc.ailia_kotlin

import org.junit.Assert.*
import org.junit.Test

class VoiceAgentAudioTest {
    @Test fun excludesPlaybackTailBeforeForwardingInput() {
        val gate = VoiceAgentInputGate(6400)
        repeat(4) {
            assertTrue(gate.accept(FloatArray(1600) { .3f }).isEmpty())
            assertFalse(gate.hasInput)
        }
        val speech = FloatArray(1600) { .001f }
        assertSame(speech, gate.accept(speech))
        assertTrue(gate.hasInput)
    }

    @Test fun preservesSpeechWhenGuardEndsInsideAChunk() {
        val gate = VoiceAgentInputGate(6500)
        repeat(4) { gate.accept(FloatArray(1600)) }
        val input = FloatArray(1600) { it.toFloat() }
        assertArrayEquals(input.copyOfRange(100, 1600), gate.accept(input), 0f)
        assertTrue(gate.hasInput)
    }

    @Test fun silenceAndQuietSpeechAreBothForwardedToSileroWithoutAnAmplitudeGate() {
        val gate = VoiceAgentInputGate()
        for (level in listOf(0f, .0001f, .1f)) {
            val input = FloatArray(1600) { level }
            assertSame(input, gate.accept(input))
        }
    }

    @Test fun audioLevelRemainsAvailableForAnimation() {
        assertEquals(0f, voiceAgentAudioRms(FloatArray(0)), 0f)
        assertEquals(.1f, voiceAgentAudioRms(floatArrayOf(.1f, -.1f)), .00001f)
    }

    @Test fun micMeterStartsSensitiveAndIgnoresIsolatedSpikes() {
        val meter = VoiceAgentMicMeter()
        assertEquals(0f, meter.update(.002f), 0f)
        val quiet = meter.update(.005f)
        assertTrue(quiet > .4f)
        assertEquals(1f, meter.update(.9f), 0f)
        assertEquals(quiet, meter.update(.005f), .0001f)
    }

    @Test fun micMeterReducesSensitivityGraduallyUntilTheNextTurn() {
        val meter = VoiceAgentMicMeter()
        val initial = meter.update(.014f)
        val second = meter.update(.014f)
        assertTrue(second < initial)
        assertTrue(meter.update(.014f) < second)
        repeat(20) { meter.update(.014f) }
        val settled = meter.update(.014f)
        assertTrue(settled in 0.70f..0.72f)
        repeat(10) { assertEquals(0f, meter.update(0f), 0f) }
        assertEquals(settled, meter.update(.014f), .001f)
        meter.reset()
        assertEquals(initial, meter.update(.014f), 0f)
    }

    @Test fun removesOnlySpeechTimestamps() {
        assertEquals("10時に会いましょう。 [1, 2]を足して。", voiceAgentTranscript(listOf(
            "[00:00 - 00:03] 10時に会いましょう。", "[00:03 - 00:08] [1, 2]を足して。")))
        assertEquals("", voiceAgentTranscript(emptyList()))
    }
}
