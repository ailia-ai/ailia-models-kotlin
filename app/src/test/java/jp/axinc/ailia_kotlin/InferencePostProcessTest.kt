package jp.axinc.ailia_kotlin

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class InferencePostProcessTest {
    @Test
    fun detrThresholdUsesBestObjectClassProbability() {
        // The combined object probability is above 0.7, but neither object class is.
        // DETR's threshold must be applied to the best individual class.
        val detections = decodeDetrOutputs(
            logits = floatArrayOf(0.4f, 0.3f, 0.0f),
            boxes = floatArrayOf(0.5f, 0.5f, 0.4f, 0.2f),
            numQueries = 1,
            numClasses = 3,
            threshold = 0.7f,
        )

        assertTrue(detections.isEmpty())
    }

    @Test
    fun detrDecodesConfidentCenterBoxToNormalizedCorners() {
        val detection = decodeDetrOutputs(
            logits = floatArrayOf(0.0f, 5.0f, -2.0f),
            boxes = floatArrayOf(0.5f, 0.5f, 0.4f, 0.2f),
            numQueries = 1,
            numClasses = 3,
            threshold = 0.7f,
        ).single()

        assertEquals(1, detection.category)
        assertTrue(detection.confidence > 0.98f)
        assertEquals(0.3f, detection.x, 0.0001f)
        assertEquals(0.4f, detection.y, 0.0001f)
        assertEquals(0.4f, detection.width, 0.0001f)
        assertEquals(0.2f, detection.height, 0.0001f)
    }

    @Test
    fun quantizedClassificationHandlesSignedInt8() {
        val results = decodeQuantizedClassifications(
            outputShape = intArrayOf(1, 3),
            outputBuffer = byteArrayOf((-128).toByte(), 10, 127),
            signed = true,
            quantScale = 0.01f,
            quantZeroPoint = 0,
            labels = arrayOf("first", "second", "third"),
        )

        assertEquals(listOf(2, 1, 0), results.map { it.category })
        assertEquals(listOf("third", "second", "first"), results.map { it.label })
        assertEquals(1.27f, results[0].confidence, 0.0001f)
        assertEquals(0.10f, results[1].confidence, 0.0001f)
        assertEquals(-1.28f, results[2].confidence, 0.0001f)
    }

    @Test
    fun quantizedClassificationHandlesUnsignedInt8() {
        val results = decodeQuantizedClassifications(
            outputShape = intArrayOf(3),
            outputBuffer = byteArrayOf(1, 0xFE.toByte(), 3),
            signed = false,
            quantScale = 0.5f,
            quantZeroPoint = 2,
            labels = arrayOf("first", "second", "third"),
        )

        assertEquals(listOf(1, 2, 0), results.map { it.category })
        assertEquals(126.0f, results[0].confidence, 0.0001f)
        assertEquals(0.5f, results[1].confidence, 0.0001f)
        assertEquals(-0.5f, results[2].confidence, 0.0001f)
    }

    @Test
    fun classificationInputQuantizationPreservesSignedRange() {
        val scale = 2f / 255f

        assertEquals((-128).toByte(), quantizeClassificationInput(-1f, scale, -1, signed = true))
        assertEquals((-1).toByte(), quantizeClassificationInput(0f, scale, -1, signed = true))
        assertEquals(126.toByte(), quantizeClassificationInput(1f, scale, -1, signed = true))
    }

    @Test
    fun vitPreprocessingConvertsRgbaToNormalizedRgbChw() {
        val input = preprocessVitRgba(
            img = byteArrayOf(0, 127, 0xFF.toByte(), 0xFF.toByte()),
            width = 1,
            height = 1,
        )
        val planeSize = 224 * 224

        assertEquals(3 * planeSize, input.size)
        assertEquals(-1f, input[0], 0.0001f)
        assertEquals(127f / 127.5f - 1f, input[planeSize], 0.0001f)
        assertEquals(1f, input[2 * planeSize], 0.0001f)
        assertEquals(1f, input.last(), 0.0001f)
    }

    @Test
    fun vitClassificationAppliesSoftmaxToLogits() {
        val results = decodeVitClassifications(
            logits = floatArrayOf(1f, 3f, 2f),
            labels = arrayOf("first", "second", "third"),
        )

        assertEquals(listOf(1, 2, 0), results.map { it.category })
        assertEquals(listOf("second", "third", "first"), results.map { it.label })
        assertEquals(0.66524f, results[0].confidence, 0.0001f)
        assertEquals(0.24473f, results[1].confidence, 0.0001f)
        assertEquals(0.09003f, results[2].confidence, 0.0001f)
        assertEquals(
            "1. second (0.67)\n2. third (0.24)\n3. first (0.09)",
            formatClassificationResults(results),
        )
    }

    @Test
    fun downloadProgressDisplaysMegabytes() {
        assertEquals(
            "Downloading model.onnx 1.0 / 2.0 MB",
            formatDownloadProgress("model.onnx", 1024L * 1024L, 2L * 1024L * 1024L),
        )
        assertEquals(
            "Downloading model.onnx 1.5 MB",
            formatDownloadProgress("model.onnx", 1536L * 1024L, -1L),
        )
        assertEquals(
            "Downloading 0.0 MB",
            formatDownloadProgress(null, 0L, -1L),
        )
    }

    @Test(expected = IllegalArgumentException::class)
    fun segmentationMaskRejectsMismatchedDimensions() {
        SegmentationMask(2, 2, FloatArray(3))
    }

    @Test
    fun deticInputKeepsAspectRatioWithLongerSideAtTheDetectionSize() {
        assertEquals(800 to 600, deticInputSize(1600, 1200, 800))
        assertEquals(450 to 800, deticInputSize(720, 1280, 800))
    }

    @Test
    fun deticDecodesPixelBoxesAndDropsEmptyOnes() {
        val detections = decodeDeticOutputs(
            boxes = floatArrayOf(80f, 60f, 400f, 300f, 10f, 10f, 10f, 50f),
            scores = floatArrayOf(0.9f, 0.8f),
            classes = floatArrayOf(792.0001f, 3f),
            count = 2,
            inputWidth = 800,
            inputHeight = 600,
            threshold = 0f,
        )

        val detection = detections.single()
        assertEquals(0, detection.index)
        assertEquals(792, detection.detection.category)
        assertEquals(0.1f, detection.detection.x, 0.0001f)
        assertEquals(0.1f, detection.detection.y, 0.0001f)
        assertEquals(0.4f, detection.detection.width, 0.0001f)
        assertEquals(0.4f, detection.detection.height, 0.0001f)
    }

    @Test
    fun deticOverlayColorsEachMaskWithItsCategory() {
        val detections = decodeDeticOutputs(
            boxes = floatArrayOf(0f, 0f, 2f, 1f, 0f, 0f, 2f, 1f),
            scores = floatArrayOf(0.9f, 0.8f),
            classes = floatArrayOf(5f, 7f),
            count = 2,
            inputWidth = 2,
            inputHeight = 1,
            threshold = 0f,
        )
        // Two 1x2 masks: the first covers the left pixel, the second the right one.
        val pixels = deticMaskOverlay(floatArrayOf(0.9f, 0.1f, 0.2f, 0.7f), detections, 2, 1, 0.5f, 128) { category ->
            category
        }

        assertEquals((128 shl 24) or 5, pixels[0])
        assertEquals((128 shl 24) or 7, pixels[1])
    }

    @Test
    fun deticLabelsUseSpacesAndCoverLvis() {
        assertEquals(1203, LvisLabels.CATEGORY.size)
        assertEquals("aerosol can", deticLabel(0))
        assertEquals("class5000", deticLabel(5000))
    }
}
