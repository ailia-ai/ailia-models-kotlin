package jp.axinc.ailia_kotlin

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.sqrt

class PadimDistributionTest {
    @Test fun fiveSecondCaptureRetainsThirtyDistinctFrames() {
        val recording = PadimCapture<Int>()
        for (i in 0..150) assertEquals(i == 150, recording.offer(i * 1_000_000_000L / 30, i))
        assertEquals(30, recording.frames.distinct().size)
        assertEquals(0, recording.frames.first())
        assertEquals(150, recording.frames.last())
        assertTrue(recording.frames.zipWithNext().all { (a, b) -> b - a in 5..6 })
    }

    @Test fun correlatedLayersMatchDirectInverse() {
        fun features(x: Float, y: Float) = listOf(
            PadimLayer(2, 1).apply { values.fill(x) },
            PadimLayer(1, 1).apply { values.fill(y) },
        )
        // Mean (2, 4), regularized covariance [[1.01, 2], [2, 4.01]].
        val model = PadimDistribution(listOf(features(1f, 2f), features(2f, 4f), features(3f, 6f)))
        val d = model.score(features(3f, 3f))
        val expected = sqrt((4.01 + 4.0 + 1.01) / (1.01 * 4.01 - 4.0))
        for (v in d) assertEquals(expected, v.toDouble(), 0.001)
        assertTrue(model.score(features(2f, 4f)).all { it == 0f })
    }

    @Test fun repeatedReferencesRemainStableAndDefectIsLocalized() {
        fun blank() = listOf(PadimLayer(12, 1))
        val model = PadimDistribution(List(30) { blank() })
        val defect = blank()
        defect[0].values[65] = 20f
        val map = model.score(defect)
        assertTrue(map[65] > model.threshold)
        assertEquals(0f, map[0], 0f)
        assertEquals(map.maxOrNull(), map[65])
    }
}
