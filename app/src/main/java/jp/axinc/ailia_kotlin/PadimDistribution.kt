package jp.axinc.ailia_kotlin

import kotlin.math.exp
import kotlin.math.sqrt

/** Select distinct frames at uniform timestamps. A slow camera extends the capture, never duplicates frames. */
internal class PadimCapture<T> {
    val frames = ArrayList<T>(COUNT)
    private var start: Long? = null

    fun offer(timestampNs: Long, frame: T): Boolean {
        val first = start ?: timestampNs.also { start = it }
        if (frames.size < COUNT && timestampNs - first >= frames.size * DURATION_NS / (COUNT - 1)) {
            frames.add(frame)
        }
        return frames.size == COUNT
    }

    companion object {
        const val COUNT = 30
        const val DURATION_NS = 5_000_000_000L
    }
}

/** A selected feature map, stored by patch, then channel. */
internal class PadimLayer(val side: Int, val channels: Int) {
    val values = FloatArray(side * side * channels)
}

internal typealias PadimFeatures = List<PadimLayer>

/**
 * PaDiM with a regularized full covariance per patch. Work in the 30-frame sample space:
 * for centered rows X, G = XXᵀ + 0.01 (n - 1) I = LLᵀ. By the Woodbury identity
 * distance² = (||d||² - ||L⁻¹ Xd||²) / 0.01. No 550 × 550 matrix per patch.
 * Layers stay at 56, 28 and 14 pixels. Adding their dot products is equivalent to
 * nearest-neighbour upsampling and concatenation, without replicating coarse features.
 */
internal class PadimDistribution(
    private val samples: List<PadimFeatures>,
    progress: (Int) -> Unit = {},
) {
    private val n = samples.size
    private val side = samples.first().first().side
    private val patches = side * side
    private val triangle = n * (n + 1) / 2
    private val mean = samples.first().map { PadimLayer(it.side, it.channels) }
    private val inverse = FloatArray(patches * triangle)
    private val products = DoubleArray(patches * (n + 1))
    val threshold: Float

    init {
        require(n >= 3)
        val grams = DoubleArray(patches * triangle)
        for ((layer, average) in mean.withIndex()) {
            val rows = samples.map { it[layer].values }
            for (row in rows) {
                for (j in row.indices) average.values[j] += row[j] / n
            }
            for (row in rows) {
                for (j in row.indices) row[j] -= average.values[j]
            }
            val gram = DoubleArray(triangle)
            for (p in 0 until average.side * average.side) {
                val start = p * average.channels
                var k = 0
                for (i in rows.indices) for (j in 0..i) {
                    gram[k++] = dot(rows[i], rows[j], start, average.channels)
                }
                addPatch(grams, gram, p, average.side)
            }
            progress(layer + 1)
        }
        // Estimate a stable cutoff from held-out normal scores, not the current frame's extrema.
        val heldOut = Array(n) { FloatArray(patches) }
        val diagonal = DoubleArray(n)
        for (patch in 0 until patches) {
            val base = patch * triangle
            invertCholesky(grams, base, diagonal)
            for (i in 0 until n) {
                // h = diag(X (XᵀX + λI)⁻¹ Xᵀ) = 1 - λ diag(G⁻¹).
                // Remove sample i and recenter, keeping the same covariance divisor.
                val h = (1.0 - REG * (n - 1) * diagonal[i]).coerceAtLeast(0.0)
                heldOut[i][patch] = sqrt(n * h / (1.0 - 1.0 / n - h).coerceAtLeast(1e-9)).toFloat()
            }
        }
        val peaks = heldOut.map { smooth(it).maxOrNull()!! }.sorted()
        threshold = (1.2f * peaks[((n - 1) * 0.95).toInt()]).coerceAtLeast(6f)
        check(threshold.isFinite())
    }

    // Packed lower triangles. Factor G in place and store L⁻¹ for all subsequent video frames.
    private fun invertCholesky(gram: DoubleArray, base: Int, diagonal: DoubleArray) {
        diagonal.fill(0.0)
        for (i in 0 until n) {
            val row = base + i * (i + 1) / 2
            for (j in 0..i) {
                val other = base + j * (j + 1) / 2
                var v = gram[row + j]
                for (k in 0 until j) v -= gram[row + k] * gram[other + k]
                gram[row + j] = if (i == j) sqrt(v + REG * (n - 1)) else v / gram[other + j]
            }
            for (j in 0..i) {
                var v = if (i == j) 1.0 else 0.0
                for (k in j until i) v -= gram[row + k] * inverse[base + k * (k + 1) / 2 + j]
                v /= gram[row + i]
                inverse[row + j] = v.toFloat()
                diagonal[j] += v * v
            }
        }
    }

    /** Consumes the feature buffer. The returned map is in raw Mahalanobis distance units. */
    fun score(frame: PadimFeatures): FloatArray {
        products.fill(0.0)
        val terms = DoubleArray(n + 1)
        for ((layer, input) in frame.withIndex()) {
            val d = input.values
            val center = mean[layer].values
            for (j in d.indices) d[j] -= center[j]
            for (p in 0 until input.side * input.side) {
                val start = p * input.channels
                for (i in 0 until n) terms[i] = dot(d, samples[i][layer].values, start, input.channels)
                terms[n] = dot(d, d, start, input.channels)
                addPatch(products, terms, p, input.side)
            }
        }
        val map = FloatArray(patches)
        for (p in map.indices) {
            val base = p * (n + 1)
            var squared = products[base + n]
            var k = p * triangle
            for (i in 0 until n) {
                var v = 0.0
                for (j in 0..i) v += inverse[k++] * products[base + j]
                squared -= v * v
            }
            map[p] = sqrt(squared.coerceAtLeast(0.0) / REG).toFloat()
        }
        return smooth(map)
    }

    private fun dot(a: FloatArray, b: FloatArray, start: Int, count: Int): Double {
        var sum = 0.0
        for (i in start until start + count) sum += a[i].toDouble() * b[i]
        return sum
    }

    private fun addPatch(dest: DoubleArray, values: DoubleArray, patch: Int, width: Int) {
        val scale = side / width
        val x = patch % width * scale
        val y = patch / width * scale
        for (dy in 0 until scale) for (dx in 0 until scale) {
            val base = ((y + dy) * side + x + dx) * values.size
            for (j in values.indices) dest[base + j] += values[j]
        }
    }

    // One patch corresponds to four input pixels (sigma = 4 in the reference sample).
    private fun smooth(map: FloatArray): FloatArray {
        val tmp = FloatArray(map.size)
        for (p in map.indices) {
            val x = p % side
            for (k in -3..3) tmp[p] += kernel[k + 3] * map[p - x + (x + k).coerceIn(0, side - 1)]
        }
        for (p in map.indices) {
            val y = p / side
            var sum = 0f
            for (k in -3..3) sum += kernel[k + 3] * tmp[p % side + (y + k).coerceIn(0, side - 1) * side]
            map[p] = sum
        }
        return map
    }

    companion object {
        private const val REG = 0.01
        private val kernel = FloatArray(7) { exp(-0.5 * (it - 3) * (it - 3)).toFloat() }.apply {
            val total = sum()
            for (i in indices) this[i] /= total
        }
    }
}
