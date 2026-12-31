package jp.axinc.ailia_kotlin

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import axip.ailia.Ailia
import axip.ailia.AiliaEnvironment
import axip.ailia.AiliaMemoryMode
import axip.ailia.AiliaModel
import java.io.Closeable
import java.io.File
import java.util.EnumSet
import kotlin.random.Random

internal enum class PadimBackbone(
    val file: String,
    val weightSize: Long,
    val blobs: List<String>,
    val channels: Int,
    val dimensions: Int,
) {
    RESNET18("resnet18.onnx", 46_743_456, listOf("140", "156", "172"), 64, 100),
    WIDE("wide_resnet50_2.onnx", 275_408_020, listOf("356", "398", "460"), 256, 550);

    val displayName = file.removeSuffix(".onnx")
}

/** PaDiM feature extractor. All native operations, including close, run on one camera worker. */
internal class AiliaPadimSample(private val directory: File, private val backbone: PadimBackbone) : Closeable {
    private var network: AiliaModel? = null
    private val indices = IntArray(3)
    private val input = FloatArray(3 * SIZE * SIZE)
    private val pixels = IntArray(SIZE * SIZE)
    private val buffer = FloatArray(backbone.channels * GRID * GRID)
    // Fixed subset for both calibration and inference. Reordering the dimensions preserves distances.
    private val selected = (0 until 7 * backbone.channels).shuffled(Random(1024)).take(backbone.dimensions)
    private val channels = List(3) { level ->
        val count = backbone.channels shl level
        val start = count - backbone.channels
        selected.filter { it in start until start + count }.map { it - start }.sorted()
    }

    fun open(env: AiliaEnvironment, listener: ModelDownloadListener? = null) {
        require(supports(env)) { "PaDiM requires accessible intermediate tensors" }
        val file = backbone.file
        fun download(name: String, size: Long? = null): File {
            return checkNotNull(ModelDownloader.downloadFile(directory, ModelFileSpec(BASE + name, name, size), listener)) {
                "Could not download $name"
            }
        }
        val proto = download("$file.prototxt")
        val weights = download(file, backbone.weightSize)
        close()
        // An empty flag set passes memory_mode = 0 before loading the ONNX graph.
        val model = AiliaModel(env.id, Ailia.MULTITHREAD_AUTO, EnumSet.noneOf(AiliaMemoryMode::class.java),
            false, proto.absolutePath, weights.absolutePath)
        network = model
        model.setInputShapeND(intArrayOf(1, 3, SIZE, SIZE))
        backbone.blobs.forEachIndexed { i, name -> indices[i] = Ailia.FindBlobIndexByName(model.handle, name) }
    }

    fun features(frame: Bitmap): PadimFeatures {
        val model = checkNotNull(network)
        require(frame.width == SIZE && frame.height == SIZE)
        frame.getPixels(pixels, 0, SIZE, 0, 0, SIZE, SIZE)
        for (i in pixels.indices) {
            val rgb = pixels[i]
            input[i] = (Color.red(rgb) / 255f - 0.485f) / 0.229f
            input[pixels.size + i] = (Color.green(rgb) / 255f - 0.456f) / 0.224f
            input[2 * pixels.size + i] = (Color.blue(rgb) / 255f - 0.406f) / 0.225f
        }
        model.setInputBlobData(input, input.size * Float.SIZE_BYTES, model.getBlobIndexByInputIndex(0))
        model.update()
        return indices.mapIndexed { level, index ->
            val side = GRID shr level
            val area = side * side
            val count = backbone.channels shl level
            val shape = model.getBlobShapeND(index)
            check(shape.contentEquals(intArrayOf(1, count, side, side))) {
                "Unexpected PaDiM blob ${backbone.blobs[level]}: ${shape.contentToString()}"
            }
            model.getBlobData(buffer, count * area * Float.SIZE_BYTES, index)
            val chosen = channels[level]
            val output = PadimLayer(side, chosen.size)
            for ((column, channel) in chosen.withIndex()) {
                for (p in 0 until area) output.values[p * chosen.size + column] = buffer[channel * area + p]
            }
            output
        }
    }

    override fun close() {
        network?.close()
        network = null
    }

    companion object {
        const val SIZE = 224
        const val GRID = 56
        private const val BASE = "https://storage.googleapis.com/ailia-models/padim/"
        init { System.loadLibrary("ailia") }

        fun supports(env: AiliaEnvironment): Boolean =
            !QnnSupport.isNpuEnvironmentName(env.name) && (env.type == AiliaEnvironment.TYPE_CPU ||
                env.type == AiliaEnvironment.TYPE_BLAS || env.backend == AiliaEnvironment.BACKEND_VULKAN)

        /** Overlay only abnormal patches, preserving the underlying reference-aligned camera image. */
        fun overlay(frame: Bitmap, scores: FloatArray, threshold: Float) {
            val colors = IntArray(GRID * GRID) { p ->
                val intensity = ((scores[p] / threshold - 1f) / 0.8f).coerceIn(0f, 1f)
                if (intensity == 0f) Color.TRANSPARENT
                else Color.argb(95 + (95 * intensity).toInt(), 255, (210 * (1f - intensity)).toInt(), 0)
            }
            val heat = Bitmap.createBitmap(colors, GRID, GRID, Bitmap.Config.ARGB_8888)
            Canvas(frame).drawBitmap(heat, null, Rect(0, 0, SIZE, SIZE), Paint(Paint.FILTER_BITMAP_FLAG))
            heat.recycle()
        }
    }
}
