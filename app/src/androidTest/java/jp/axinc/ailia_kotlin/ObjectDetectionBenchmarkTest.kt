package jp.axinc.ailia_kotlin

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Build
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import axip.ailia.Ailia
import axip.ailia.AiliaDetectorAlgorithm
import axip.ailia.AiliaDetectorFlags
import axip.ailia.AiliaDetectorModel
import axip.ailia.AiliaEnvironment
import axip.ailia.AiliaImageFormat
import axip.ailia.AiliaModel
import axip.ailia.AiliaNetworkImageChannel
import axip.ailia.AiliaNetworkImageFormat
import axip.ailia.AiliaNetworkImageRange
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.nio.ByteBuffer
import java.util.EnumSet
import java.util.Locale
import kotlin.math.max

/**
 * YOLOX-S and Detic inference benchmark on each ailia SDK environment of the device.
 *
 * It follows the ailia-models benchmarks (benchmark/genio520, benchmark/m2, benchmark/imx95):
 * the input is prepared once as in the Python samples, and only the network call
 * (setting the inputs, update and reading the outputs) is timed.
 * Each environment runs one warm-up call and then the timed calls, whose mean is reported.
 *
 * Opt-in, because Detic downloads about 580 MB and takes several minutes:
 *
 * ```
 * adb shell am instrument -w -r -e benchmark true \
 *   -e class jp.axinc.ailia_kotlin.ObjectDetectionBenchmarkTest \
 *   ai.ailia.ailia_kotlin_qnn.test/androidx.test.runner.AndroidJUnitRunner
 * ```
 *
 * Options: `-e benchModels yolox,detic`, `-e benchEnv <part of the environment name>[,...]`
 * (for example `cpu,npu`; `npu` selects QNN and MediaTek Neuron) and `-e benchRuns 10`.
 * Results are logged with the tag `ObjectDetectionBench` and saved as
 * `benchmark-<model>.json` in the app's external files directory.
 */
@RunWith(AndroidJUnit4::class)
class ObjectDetectionBenchmarkTest {
    companion object {
        private const val TAG = "ObjectDetectionBench"

        /** Input images of the ailia-models samples, at the commit used by the other benchmarks. */
        private const val AILIA_MODELS = "https://raw.githubusercontent.com/ailia-ai/ailia-models/1ebf26dfc4c0c2642db92c0e9518b7b860a4667a"
        private const val YOLOX_IMAGE_URL = "$AILIA_MODELS/object_detection/yolox/input.jpg"
        private const val DETIC_IMAGE_URL = "$AILIA_MODELS/object_detection/detic/desk.jpg"

        private const val YOLOX_MODEL = "yolox_s.opt.onnx"
        private const val YOLOX_SIZE = 640
        private const val DETIC_MODEL = "Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx"

        init {
            System.loadLibrary("ailia")
        }
    }

    private val context by lazy { InstrumentationRegistry.getInstrumentation().targetContext }
    private val arguments by lazy { InstrumentationRegistry.getArguments() }
    private val modelDirectory by lazy { ModelDownloader.modelDirectory(context) }
    private val runs by lazy { arguments.getString("benchRuns")?.toIntOrNull()?.coerceAtLeast(1) ?: 10 }

    private fun enabled(model: String): Boolean {
        assumeTrue("Enable with -e benchmark true", arguments.getString("benchmark") == "true")
        val models = arguments.getString("benchModels")?.split(',')?.map { it.trim().lowercase(Locale.ROOT) }
        return models == null || model in models
    }

    /**
     * Environments to measure. QNN is left out on SoCs whose NPU has no FP16, as in the app.
     */
    private fun environments(): List<AiliaEnvironment> {
        Ailia.SetTemporaryCachePath(context.cacheDir.absolutePath)
        val requested = arguments.getString("benchEnv")?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }
        val fp16Supported = QnnSupport.isFp16Supported()
        return AiliaModel.getEnvironments().filter { env ->
            Log.i(TAG, "Environment ${env.id}: type=${env.type}, name=${env.name}, props=${env.props}")
            if (!fp16Supported && QnnSupport.isQnnEnvironmentName(env.name)) return@filter false
            requested == null || requested.any { part ->
                if (part.equals("npu", ignoreCase = true)) QnnSupport.isNpuEnvironmentName(env.name)
                else env.name.contains(part, ignoreCase = true)
            }
        }
    }

    private fun downloadImage(url: String, fileName: String): Bitmap {
        val file = ModelDownloader.downloadFile(modelDirectory, ModelFileSpec(url, fileName))
        assertNotNull("Download failed: $fileName", file)
        return BitmapFactory.decodeFile(file!!.absolutePath, BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
        })
    }

    /** One warm-up call, then [runs] timed calls in milliseconds. */
    private inline fun time(call: () -> Unit): List<Double> {
        call()
        return List(runs) {
            val start = System.nanoTime()
            call()
            (System.nanoTime() - start) / 1e6
        }
    }

    private fun fmt(value: Double) = String.format(Locale.ROOT, "%.1f", value)

    private fun report(model: String, input: String, results: JSONArray) {
        val json = JSONObject()
            .put("model", model)
            .put("input", input)
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            .put("soc", if (Build.VERSION.SDK_INT >= 31) "${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}" else Build.HARDWARE)
            .put("android", Build.VERSION.RELEASE)
            .put("runs", runs)
            .put("results", results)
        File(modelDirectory, "benchmark-$model.json").writeText(json.toString(1))
        Log.i(TAG, "Saved ${File(modelDirectory, "benchmark-$model.json").absolutePath}")
    }

    private fun result(env: AiliaEnvironment, times: List<Double>, detections: Int) = JSONObject()
        .put("env_id", env.id)
        .put("env_name", env.name)
        .put("mean_ms", times.average())
        .put("times_ms", JSONArray(times))
        .put("detections", detections)

    private fun failure(env: AiliaEnvironment, e: Throwable) = JSONObject()
        .put("env_id", env.id)
        .put("env_name", env.name)
        .put("error", "${e.javaClass.simpleName}: ${e.message}")

    // =====================================================================
    // YOLOX-S 640×640 (ailia-models object_detection/yolox)
    // =====================================================================
    @Test
    fun benchmarkYoloxS() {
        assumeTrue(enabled("yolox"))
        val sample = AiliaOnnxObjectDetectionSample(modelDirectory)
        assertTrue("YOLOX download", sample.downloadModel())
        val bitmap = downloadImage(YOLOX_IMAGE_URL, "yolox-input.jpg")
        val input = yoloxPreprocess(bitmap, YOLOX_SIZE)
        val rgba = ByteBuffer.allocate(bitmap.byteCount).also { bitmap.copyPixelsToBuffer(it) }.array()

        val results = JSONArray()
        for (env in environments()) {
            try {
                AiliaModel(
                    env.id,
                    Ailia.MULTITHREAD_AUTO,
                    File(modelDirectory, "$YOLOX_MODEL.prototxt").absolutePath,
                    File(modelDirectory, YOLOX_MODEL).absolutePath,
                ).use { model ->
                    model.setInputShapeND(intArrayOf(1, 3, YOLOX_SIZE, YOLOX_SIZE))
                    val output = FloatArray(model.outputShapeND.fold(1) { acc, v -> acc * v })
                    val times = time { model.predict(output, output.size * 4, input, input.size * 4) }

                    // The detection count, with the thresholds of yolox.py (score 0.4, IoU 0.45), shows that the output is valid
                    val detector = AiliaDetectorModel(
                        model.handle,
                        AiliaNetworkImageFormat.RGB,
                        AiliaNetworkImageChannel.FIRST,
                        AiliaNetworkImageRange.UNSIGNED_INT8,
                        AiliaDetectorAlgorithm.YOLOX,
                        CocoLabels.CATEGORY.size,
                        EnumSet.noneOf(AiliaDetectorFlags::class.java),
                    )
                    detector.compute(rgba, bitmap.width * 4, bitmap.width, bitmap.height, AiliaImageFormat.RGBA, 0.4f, 0.45f)
                    val detections = detector.objectCount
                    detector.close()

                    Log.i(TAG, "YOLOX-S ${env.name} (id:${env.id}): ${fmt(times.average())} ms, detections $detections, times ${times.joinToString { fmt(it) }}")
                    results.put(result(env, times, detections))
                }
            } catch (e: Throwable) {
                Log.e(TAG, "YOLOX-S ${env.name} (id:${env.id}) failed", e)
                results.put(failure(env, e))
            }
        }
        report("yolox_s", "${YOLOX_SIZE}x$YOLOX_SIZE", results)
    }

    // =====================================================================
    // Detic Swin-B LVIS, 600×800 for desk.jpg (ailia-models object_detection/detic)
    // =====================================================================
    @Test
    fun benchmarkDetic() {
        assumeTrue(enabled("detic"))
        assertTrue("Detic download", AiliaDeticSample(modelDirectory).downloadModel())
        val bitmap = downloadImage(DETIC_IMAGE_URL, "detic-desk.jpg")
        val (width, height) = deticInputSize(bitmap.width, bitmap.height, AiliaDeticSample.DETECTION_SIZE)
        val input = deticPreprocess(bitmap, width, height)
        // As in detic.py, im_hw is the original image size, so the masks come back at that size
        val imHw = floatArrayOf(bitmap.height.toFloat(), bitmap.width.toFloat())

        val results = JSONArray()
        for (env in environments()) {
            try {
                // Memory settings of detic.py: CPU (env 0) reuses intermediate buffers, other environments reduce them
                val memoryMode = if (env.id == 0) {
                    AiliaModel.getMemoryMode(true, true, false, true)
                } else {
                    AiliaModel.getMemoryMode(true, true, true, false)
                }
                AiliaModel(
                    env.id,
                    Ailia.MULTITHREAD_AUTO,
                    memoryMode,
                    File(modelDirectory, "$DETIC_MODEL.prototxt").absolutePath,
                    File(modelDirectory, DETIC_MODEL).absolutePath,
                ).use { model ->
                    val imageBlob = model.getBlobIndexByInputIndex(0)
                    val hwBlob = model.getBlobIndexByInputIndex(1)
                    var scores = FloatArray(0)
                    val times = time {
                        model.setInputBlobShapeND(intArrayOf(1, 3, height, width), imageBlob)
                        model.setInputBlobShapeND(intArrayOf(2), hwBlob)
                        model.setInputBlobData(input, input.size * 4, imageBlob)
                        model.setInputBlobData(imHw, imHw.size * 4, hwBlob)
                        model.update()
                        // Read every output (boxes, scores, classes, masks), as Net.predict does
                        for (i in 0 until model.outputBlobCount) {
                            val blob = model.getBlobIndexByOutputIndex(i)
                            val size = model.getBlobShapeND(blob).fold(1) { acc, v -> acc * v }
                            val data = FloatArray(size)
                            if (size > 0) model.getBlobData(data, size * 4, blob)
                            if (i == 1) scores = data
                        }
                    }
                    // Detections with a score of 0.5 or more (the Python sample's threshold)
                    val detections = scores.count { it >= 0.5f }
                    Log.i(TAG, "Detic ${env.name} (id:${env.id}): ${fmt(times.average())} ms, detections $detections, times ${times.joinToString { fmt(it) }}")
                    results.put(result(env, times, detections))
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Detic ${env.name} (id:${env.id}) failed", e)
                results.put(failure(env, e))
            }
        }
        report("detic", "${height}x$width", results)
    }
}

/**
 * yolox_utils.preproc of ailia-models: scale to fit [size] keeping the aspect ratio,
 * place at the top left of a [size]×[size] image filled with 114, BGR, CHW, values 0 to 255.
 */
internal fun yoloxPreprocess(bitmap: Bitmap, size: Int): FloatArray {
    val ratio = minOf(size.toFloat() / bitmap.height, size.toFloat() / bitmap.width)
    val w = max(1, (bitmap.width * ratio).toInt())
    val h = max(1, (bitmap.height * ratio).toInt())
    val scaled = Bitmap.createScaledBitmap(bitmap, w, h, true)
    val pixels = IntArray(w * h)
    scaled.getPixels(pixels, 0, w, 0, 0, w, h)
    if (scaled !== bitmap) scaled.recycle()
    val plane = size * size
    val input = FloatArray(3 * plane) { 114f }
    for (y in 0 until h) {
        for (x in 0 until w) {
            val p = pixels[y * w + x]
            val i = y * size + x
            input[i] = (p and 0xFF).toFloat()
            input[plane + i] = ((p shr 8) and 0xFF).toFloat()
            input[2 * plane + i] = ((p shr 16) and 0xFF).toFloat()
        }
    }
    return input
}

/** Detic preprocessing: resize to [width]×[height], RGB, CHW, values 0 to 255. */
internal fun deticPreprocess(bitmap: Bitmap, width: Int, height: Int): FloatArray {
    val scaled = Bitmap.createScaledBitmap(bitmap, width, height, true)
    val pixels = IntArray(width * height)
    scaled.getPixels(pixels, 0, width, 0, 0, width, height)
    if (scaled !== bitmap) scaled.recycle()
    val plane = width * height
    val input = FloatArray(3 * plane)
    for (i in 0 until plane) {
        val p = pixels[i]
        input[i] = ((p shr 16) and 0xFF).toFloat()
        input[plane + i] = ((p shr 8) and 0xFF).toFloat()
        input[2 * plane + i] = (p and 0xFF).toFloat()
    }
    return input
}
