package jp.axinc.ailia_kotlin

import org.junit.Assert.assertEquals
import org.junit.Test

class VoiceAgentTextStreamTest {
    private fun stream(vararg deltas: String): List<String> {
        val stream = VoiceAgentTextStream()
        return deltas.map { stream.append(it) }
    }

    @Test fun talkStreamsTextWithoutReadingToolArguments() {
        val talk = VoiceAgentTextStream(includeSpeak = false)
        assertEquals("Hello!", talk.append(" Hello!<|tool"))
        assertEquals("Hello!", talk.append("_call>call:speak{text:<|\"|>hidden<|\"|>}"))
    }

    @Test fun plainTextIsShownUntilAControlSection() {
        assertEquals(listOf("こんにちは。", "こんにちは。", "こんにちは。"),
            stream("こんにちは。", "<|tool", "_call>call:take_photo{}<tool_call|>"))
    }

    @Test fun speakTextIsStreamedBeforeTheCallCompletes() {
        // The closing delimiter arrives split across deltas and is never shown.
        assertEquals(listOf("", "", "京都には", "京都には清水寺があります。", "京都には清水寺があります。"),
            stream("<|tool_call>call:spe", "ak{text:<|\"|>", "京都には", "清水寺があります。<|", "\"|>}<tool_call|>"))
    }

    @Test fun textOfSeveralSpeakCallsIsJoined() {
        assertEquals("はい。2です。", VoiceAgentTextStream().append(
            "<|tool_call>call:speak{text:<|\"|>はい。<|\"|>}<tool_call|><|tool_call>call:speak{text:<|\"|>2です。<|\"|>}<tool_call|>"))
    }

    @Test fun otherCallsAreNotShown() {
        assertEquals("", VoiceAgentTextStream().append("<|tool_call>call:set_air_conditioner_temperature{temperature:25}<tool_call|>"))
    }
}
