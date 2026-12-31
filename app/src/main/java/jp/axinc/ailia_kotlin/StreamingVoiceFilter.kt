package jp.axinc.ailia_kotlin

import axip.ailia.Ailia
import java.io.Closeable
import java.io.File
import kotlin.math.PI
import kotlin.math.sin
import kotlin.math.sqrt

enum class VoiceFilterModelType(val displayName: String, val needsSpeaker: Boolean) {
    LEGACY("VoiceFilter + GE2E", true),
    AILIA("ailia Voice Filter", true),
    DEEP_FILTER_NET("DeepFilterNet v3", false),
}

/** The two -m options of ailia-models/audio_processing/ailia_voice_filter. */
internal class StreamingVoiceFilter(
    directory: File,
    envId: Int,
    type: VoiceFilterModelType,
) : Closeable {
    companion object {
        const val RATE = 48_000
        const val HOP = 480
        private const val PARTIAL = 25_600
        private const val PATH = "https://storage.googleapis.com/ailia-models/ailia_voice_filter/"
        private val speaker = file("speaker_encoder.onnx", 6_439_760)
        private val conditioned = file("voicefilter_stream.onnx", 9_234_864)
        private val denoiser = file("deepfilternet_stream.onnx", 16_122_416)

        private fun file(name: String, size: Long) = ModelFileSpec(PATH + name, "avf_$name", size)

        fun files(type: VoiceFilterModelType) = when (type) {
            VoiceFilterModelType.AILIA -> listOf(conditioned, speaker)
            VoiceFilterModelType.DEEP_FILTER_NET -> listOf(denoiser)
            VoiceFilterModelType.LEGACY -> error("Legacy VoiceFilter uses separate graphs")
        }
    }

    // These encrypted ONNX files have no prototxt. AiliaModel's constructor always opens one.
    private fun open(directory: File, envId: Int, spec: ModelFileSpec): Long {
        // One worker avoids thread synchronization overhead on these short hops.
        val handle = Ailia.Create(envId, 1)
        try {
            Ailia.OpenWeightFile(handle, File(directory, spec.fileName).absolutePath)
            return handle
        } catch (e: Exception) {
            Ailia.Destroy(handle)
            throw e
        }
    }

    private val graph = open(directory, envId, files(type).first())
    private val encoder = try {
        if (type.needsSpeaker) open(directory, envId, speaker) else null
    } catch (e: Exception) {
        Ailia.Destroy(graph)
        throw e
    }

    override fun close() {
        encoder?.let { Ailia.Destroy(it) }
        Ailia.Destroy(graph)
    }

    /** 16 kHz GE2E enrollment with overlapping 1.6 s partials and a -30 dBFS gain floor. */
    fun embedding(audio: FloatArray): FloatArray {
        val handle = checkNotNull(encoder) { "DeepFilterNet does not use a reference speaker" }
        require(audio.isNotEmpty()) { "Reference audio is empty" }
        val power = audio.sumOf { it.toDouble() * it } / audio.size
        val gain = sqrt(0.001 / power.coerceAtLeast(1e-12)).coerceAtLeast(1.0).toFloat()
        val partial = FloatArray(PARTIAL)
        val sum = FloatArray(256)
        val vector = FloatArray(sum.size)
        for (start in 0..(audio.size - PARTIAL).coerceAtLeast(0) step PARTIAL / 2) {
            for (i in 0 until minOf(PARTIAL, audio.size - start)) partial[i] = audio[start + i] * gain
            Ailia.Predict(handle, vector, vector.size * Float.SIZE_BYTES, partial, partial.size * Float.SIZE_BYTES)
            for (i in sum.indices) sum[i] += vector[i]
        }
        // L2 normalization cancels the divisor of the mean.
        val norm = sqrt(sum.sumOf { it.toDouble() * it }).coerceAtLeast(1e-12).toFloat()
        for (i in sum.indices) sum[i] /= norm
        return sum
    }

    private fun index(name: String) = Ailia.FindBlobIndexByName(graph, name)
    private fun write(blob: Int, data: FloatArray) =
        Ailia.SetInputBlobData(graph, data, data.size * Float.SIZE_BYTES, blob)
    private fun read(blob: Int, data: FloatArray) =
        Ailia.GetBlobData(graph, data, data.size * Float.SIZE_BYTES, blob)

    private inner class State(name: String, size: Int, val warmUp: Boolean = false) {
        val input = index("${name}_in")
        val output = index("${name}_out")
        val data = FloatArray(size)
    }

    /** Each recording starts a fresh stream. Only the six network states skip the first two updates. */
    fun filter(audio: FloatArray, embedding: FloatArray?, checkActive: () -> Unit): FloatArray {
        require(audio.isNotEmpty()) { "Input audio is empty" }
        require(if (encoder == null) embedding == null else embedding?.size == 256)
        val spectral = embedding != null
        val states = mutableListOf(
            State("erb_cache", 2 * 32, true),
            State("df_cache", 2 * 2 * 96, true),
            State("convp_cache", 64 * 4 * 96, true),
            State("enc_h", 256, true),
            State("erb_h", 2 * 256, true),
            State("df_h", 2 * 256, true),
            State("spec_queue", 4 * 481 * 2),
            State("erb_mean", 32).apply {
                for (i in data.indices) data[i] = (-60.0 - 30.0 * i / data.lastIndex).toFloat()
            },
            State("unit_mean", 96).apply {
                for (i in data.indices) data[i] = (0.001 - 0.0009 * i / data.lastIndex).toFloat()
            },
        )
        if (!spectral) {
            states += State("input_tail", HOP)
            states += State("overlap", HOP)
        }

        val transform = if (spectral) VoiceFilterTransform() else null
        val input = index(if (spectral) "real" else "hop")
        val output = index(if (spectral) "out_real" else "out")
        val imaginary = if (spectral) index("imaginary") else 0
        val outImaginary = if (spectral) index("out_imaginary") else 0
        val speakerInput = if (spectral) index("dvector") else 0
        val hop = FloatArray(HOP)
        val result = FloatArray(audio.size)
        // Both paths lag by 3 hops (2 network + 1 analysis for the conditioned model).
        val delay = 3 * HOP
        for (offset in 0 until audio.size + delay step HOP) {
            checkActive()
            hop.fill(0f)
            if (offset < audio.size) audio.copyInto(hop, 0, offset, minOf(offset + HOP, audio.size))
            if (transform != null) {
                transform.analyze(hop)
                write(input, transform.real)
                write(imaginary, transform.imaginary)
                write(speakerInput, checkNotNull(embedding))
            } else {
                write(input, hop)
            }
            for (state in states) write(state.input, state.data)
            Ailia.Update(graph)
            for (state in states) {
                if (!state.warmUp || offset >= 2 * HOP) read(state.output, state.data)
            }
            if (transform != null) {
                read(output, transform.real)
                read(outImaginary, transform.imaginary)
                transform.synthesize(hop)
            } else {
                read(output, hop)
            }
            val start = offset - delay
            if (start >= 0) hop.copyInto(result, start, 0, minOf(HOP, result.size - start))
        }
        return result
    }
}

/** 960-point Vorbis-window STFT. The model consumes and emits a complex spectrum scaled by 1/N. */
internal class VoiceFilterTransform {
    private val hop = StreamingVoiceFilter.HOP
    private val size = 2 * hop
    private val fft = VoiceFilterAudio.FftPlan(size)
    private val window = DoubleArray(size) { i ->
        val s = sin(PI * (i + 0.5) / size)
        sin(PI / 2 * s * s)
    }
    private val previous = FloatArray(hop)
    private val overlap = DoubleArray(hop)
    private val re = DoubleArray(size)
    private val im = DoubleArray(size)
    val real = FloatArray(hop + 1)
    val imaginary = FloatArray(hop + 1)

    fun analyze(samples: FloatArray) {
        for (i in 0 until hop) {
            re[i] = previous[i] * window[i]
            re[i + hop] = samples[i] * window[i + hop]
        }
        samples.copyInto(previous)
        im.fill(0.0)
        fft.forward(re, im)
        for (i in real.indices) {
            real[i] = (re[i] / size).toFloat()
            imaginary[i] = (im[i] / size).toFloat()
        }
    }

    fun synthesize(samples: FloatArray) {
        for (i in real.indices) {
            re[i] = real[i].toDouble() * size
            im[i] = if (i == 0 || i == hop) 0.0 else imaginary[i].toDouble() * size
        }
        for (i in 1 until hop) {
            re[size - i] = re[i]
            im[size - i] = -im[i]
        }
        fft.inverse(re, im)
        // The two squared Vorbis windows sum to one at 50% overlap.
        for (i in 0 until hop) {
            samples[i] = (overlap[i] + re[i] * window[i]).toFloat()
            overlap[i] = re[i + hop] * window[i + hop]
        }
    }
}
