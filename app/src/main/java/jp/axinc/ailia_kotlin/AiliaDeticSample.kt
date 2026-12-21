package jp.axinc.ailia_kotlin

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import axip.ailia.Ailia
import axip.ailia.AiliaModel
import java.io.File
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Detic(Swin-B、LVISの1203カテゴリ)による物体検出とインスタンスセグメンテーションのサンプル。
 * ailia-models(Python版 object_detection/detic)を移植:
 * 長辺を[DETECTION_SIZE]に縮小したRGB(0〜255、CHW)画像と、その高さ・幅(im_hw)を入力し、
 * im_hwの座標系のボックス(x0, y0, x1, y1)、スコア、クラス、インスタンスごとのマスクを受け取る。
 * im_hwに縮小後のサイズを渡し、マスクを元画像の解像度で作らないようにしてメモリを抑える。
 */
class AiliaDeticSample(private val modelDirectory: File) {
    companion object {
        private const val TAG = "AILIA_Main"
        init { System.loadLibrary("ailia") }
        private const val REMOTE_PATH = "https://storage.googleapis.com/ailia-models/detic"
        private const val MODEL_FILE = "Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx"
        private const val PROTO_FILE = "Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx.prototxt"

        /** 入力画像の長辺。Python版の既定値(--detection_width 800)に合わせる。 */
        const val DETECTION_SIZE = 800

        /** マスクを前景とみなす値。 */
        private const val MASK_THRESHOLD = 0.5f

        /** マスクを重ねるときの不透明度(0〜255)。 */
        private const val MASK_ALPHA = 128
    }

    private var ailia: AiliaModel? = null
    private var isInitialized = false

    fun downloadModel(listener: ModelDownloadListener? = null): Boolean {
        return try {
            Log.i(TAG, "Starting Detic model download/check...")
            check(ModelDownloader.downloadFile(modelDirectory, ModelFileSpec("$REMOTE_PATH/$PROTO_FILE", PROTO_FILE), listener) != null)
            // モデル本体は約580MBある
            check(ModelDownloader.downloadFile(modelDirectory, ModelFileSpec("$REMOTE_PATH/$MODEL_FILE", MODEL_FILE), listener) != null)
            listener?.onComplete()
            true
        } catch (e: Exception) {
            Log.e(TAG, "Detic model download failed", e)
            listener?.onError(e.message ?: "Download failed")
            false
        }
    }

    fun initialize(envId: Int): Boolean {
        if (isInitialized) {
            release()
        }
        return try {
            ailia = AiliaModel(
                envId,
                Ailia.MULTITHREAD_AUTO,
                File(modelDirectory, PROTO_FILE).absolutePath,
                File(modelDirectory, MODEL_FILE).absolutePath,
            )
            isInitialized = true
            Log.i(TAG, "Detic initialized successfully with envId=$envId")
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to initialize Detic: ${e.javaClass.name}: ${e.message}")
            release()
            false
        }
    }

    /** Compatibility wrapper for the demo UI. Use [detect] when copying inference code. */
    fun processObjectDetection(bitmap: Bitmap, canvas: Canvas, paint: Paint, text: Paint, w: Int, h: Int): Long {
        val result = detect(bitmap) ?: return -1
        drawDetections(result.value, canvas, paint, text, w, h)
        return result.processingTimeMs
    }

    /** Runs preprocessing, Detic inference and postprocessing without rendering. */
    fun detect(bitmap: Bitmap, threshold: Float = 0f): ModelInferenceResult<DeticResult>? {
        val model = ailia
        if (!isInitialized || model == null) {
            Log.e(TAG, "Detic not initialized")
            return null
        }

        return try {
            // 前処理: 長辺をDETECTION_SIZEにしてRGB(0〜255)のCHWにする
            val (inputWidth, inputHeight) = deticInputSize(bitmap.width, bitmap.height, DETECTION_SIZE)
            val scaled = Bitmap.createScaledBitmap(bitmap, inputWidth, inputHeight, true)
            val pixels = IntArray(inputWidth * inputHeight)
            scaled.getPixels(pixels, 0, inputWidth, 0, 0, inputWidth, inputHeight)
            if (scaled !== bitmap) scaled.recycle()
            val plane = inputWidth * inputHeight
            val input = FloatArray(3 * plane)
            for (i in 0 until plane) {
                val p = pixels[i]
                input[i] = ((p shr 16) and 0xFF).toFloat()
                input[plane + i] = ((p shr 8) and 0xFF).toFloat()
                input[2 * plane + i] = (p and 0xFF).toFloat()
            }
            // 出力の座標系(高さ、幅)。縮小後のサイズにして、マスクも縮小後の解像度で受け取る
            val imHw = floatArrayOf(inputHeight.toFloat(), inputWidth.toFloat())

            val startTime = System.nanoTime()
            val imageBlob = model.getBlobIndexByInputIndex(0)
            val hwBlob = model.getBlobIndexByInputIndex(1)
            model.setInputBlobShapeND(intArrayOf(1, 3, inputHeight, inputWidth), imageBlob)
            model.setInputBlobShapeND(intArrayOf(2), hwBlob)
            model.setInputBlobData(input, input.size * 4, imageBlob)
            model.setInputBlobData(imHw, imHw.size * 4, hwBlob)
            model.update()

            // 出力はboxes(N,4)、scores(N)、classes(N)、masks(N,H,W)の順
            fun output(index: Int): Pair<IntArray, FloatArray> {
                val blob = model.getBlobIndexByOutputIndex(index)
                val shape = model.getBlobShapeND(blob)
                val size = shape.fold(1) { acc, v -> acc * v }
                val data = FloatArray(size)
                if (size > 0) model.getBlobData(data, size * 4, blob)
                return shape to data
            }
            val (_, boxes) = output(0)
            val (_, scores) = output(1)
            val (_, classes) = output(2)
            val (maskShape, masks) = output(3)
            val endTime = System.nanoTime()

            val count = scores.size
            val maskHeight = if (maskShape.size >= 2) maskShape[maskShape.size - 2] else 0
            val maskWidth = maskShape.lastOrNull() ?: 0
            val detections = decodeDeticOutputs(boxes, scores, classes, count, inputWidth, inputHeight, threshold)
            val overlay = if (count > 0 && maskWidth > 0 && maskHeight > 0) {
                deticMaskOverlay(masks, detections, maskWidth, maskHeight, MASK_THRESHOLD, MASK_ALPHA) { category ->
                    CategoryColors.forCategory(category, LvisLabels.CATEGORY.size)
                }.let { SegmentationOverlay(maskWidth, maskHeight, it) }
            } else null
            ModelInferenceResult(
                DeticResult(detections.map { it.detection }, overlay),
                (endTime - startTime) / 1_000_000,
            )
        } catch (e: Exception) {
            Log.e(TAG, "Failed to process Detic: ${e.javaClass.name}: ${e.message}", e)
            null
        }
    }

    fun drawDetections(
        result: DeticResult,
        canvas: Canvas,
        paint: Paint,
        text: Paint,
        w: Int,
        h: Int,
    ) {
        // マスクは縮小後の解像度で作っているため、描画先の大きさに拡大して重ねる
        result.overlay?.let { overlay ->
            val bitmap = Bitmap.createBitmap(overlay.pixels, overlay.width, overlay.height, Bitmap.Config.ARGB_8888)
            canvas.drawBitmap(bitmap, null, Rect(0, 0, w, h), Paint(Paint.FILTER_BITMAP_FLAG))
            bitmap.recycle()
        }
        for (detection in result.detections) {
            val x1 = detection.x * w
            val y1 = detection.y * h
            val catColor = CategoryColors.forCategory(detection.category, LvisLabels.CATEGORY.size)
            canvas.drawRect(
                x1,
                y1,
                (detection.x + detection.width) * w,
                (detection.y + detection.height) * h,
                Paint(paint).apply { color = catColor },
            )
            val labelText = "${deticLabel(detection.category)} ${String.format(java.util.Locale.ROOT, "%.2f", detection.confidence)}"
            canvas.drawRect(x1, y1 - text.textSize, x1 + text.measureText(labelText), y1 + text.textSize * 0.2f, Paint().apply { style = Paint.Style.FILL; color = catColor })
            canvas.drawText(labelText, x1, y1, Paint(text).apply { color = Color.WHITE })
        }
    }

    fun release() {
        try {
            ailia?.close()
        } catch (e: Exception) {
            Log.e(TAG, "Error releasing Detic: ${e.message}")
        } finally {
            ailia = null
            isInitialized = false
            Log.i(TAG, "Detic released")
        }
    }
}

/** Detic results: normalized boxes and the instance masks combined into one ARGB overlay. */
data class DeticResult(
    val detections: List<DetectionResult>,
    val overlay: SegmentationOverlay?,
)

/** Row-major ARGB pixels drawn over the image, in the model's input resolution. */
class SegmentationOverlay(val width: Int, val height: Int, val pixels: IntArray) {
    init {
        require(width > 0 && height > 0 && pixels.size == width * height)
    }
}

/** LVISのカテゴリ名を表示用にする("aerosol_can" → "aerosol can")。 */
internal fun deticLabel(category: Int): String =
    LvisLabels.CATEGORY.getOrNull(category)?.replace('_', ' ') ?: "class$category"

/** Input width and height: the longer side becomes [size], as in the Python preprocessing. */
internal fun deticInputSize(width: Int, height: Int, size: Int): Pair<Int, Int> {
    require(width > 0 && height > 0 && size > 0)
    val scale = size.toFloat() / max(width, height)
    return max(1, (width * scale).roundToInt()) to max(1, (height * scale).roundToInt())
}

/** A decoded detection and its row in the model outputs (for its mask). */
internal data class DeticDetection(val index: Int, val detection: DetectionResult)

/**
 * Pure Detic postprocessing kept outside the Android UI so it can be copied and unit-tested.
 * Boxes are (x0, y0, x1, y1) in the im_hw coordinates; empty boxes and scores below [threshold] are dropped.
 */
internal fun decodeDeticOutputs(
    boxes: FloatArray,
    scores: FloatArray,
    classes: FloatArray,
    count: Int,
    inputWidth: Int,
    inputHeight: Int,
    threshold: Float,
): List<DeticDetection> {
    require(inputWidth > 0 && inputHeight > 0)
    require(boxes.size >= count * 4 && scores.size >= count && classes.size >= count)
    val detections = mutableListOf<DeticDetection>()
    for (i in 0 until count) {
        val score = scores[i]
        if (score < threshold) continue
        val left = (boxes[i * 4] / inputWidth).coerceIn(0f, 1f)
        val top = (boxes[i * 4 + 1] / inputHeight).coerceIn(0f, 1f)
        val right = (boxes[i * 4 + 2] / inputWidth).coerceIn(0f, 1f)
        val bottom = (boxes[i * 4 + 3] / inputHeight).coerceIn(0f, 1f)
        if (right <= left || bottom <= top) continue
        // ailiaは整数のテンソルもfloatで返すため、クラスは丸めて整数にする
        val category = classes[i].roundToInt()
        detections += DeticDetection(i, DetectionResult(category, score, left, top, right - left, bottom - top))
    }
    return detections
}

/**
 * Combines the masks of [detections] (their rows of the (N, H, W) mask output) into ARGB pixels,
 * coloring each instance with [color] of its category at [alpha]. Later instances are drawn on top.
 */
internal fun deticMaskOverlay(
    masks: FloatArray,
    detections: List<DeticDetection>,
    width: Int,
    height: Int,
    threshold: Float,
    alpha: Int,
    color: (category: Int) -> Int,
): IntArray {
    require(width > 0 && height > 0)
    val plane = width * height
    val pixels = IntArray(plane)
    for (detection in detections) {
        val offset = detection.index * plane
        if (offset + plane > masks.size) continue
        val argb = (alpha shl 24) or (color(detection.detection.category) and 0x00FFFFFF)
        for (i in 0 until plane) {
            if (masks[offset + i] > threshold) pixels[i] = argb
        }
    }
    return pixels
}
