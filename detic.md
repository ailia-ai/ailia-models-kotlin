# Detic

[AiliaDeticSample.kt](app/src/main/java/jp/axinc/ailia_kotlin/AiliaDeticSample.kt) runs Detic (Detecting Twenty-thousand Classes using Image-level Supervision) with the ailia SDK. Detic detects objects from the 1203 categories of the LVIS v1 vocabulary and returns a segmentation mask for each instance. It is ported from [ailia-models object_detection/detic](https://github.com/ailia-ai/ailia-models/tree/master/object_detection/detic) and the [ailia-models-unity Foundation sample](https://github.com/ailia-ai/ailia-models-unity/tree/master/Assets/AXIP/AILIA-MODELS/Foundation).

![Detic output](demo/detic.png)

## Usage

In the model list, tap **Detic Swin-B LVIS** (ONNX) under **Object Detection**, then run it on an image or the camera. The result shows labeled boxes over semi-transparent instance masks, colored by category. Inference takes several seconds per frame on a phone (about 6 to 11 s on the mt6991 GPU with VulkanDNN FP32), so the image mode is the easier way to try it.

## Model

| File | Size |
| --- | --- |
| `Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx` | about 580 MB |
| `Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx.prototxt` | about 3 MB |

The files are downloaded from `https://storage.googleapis.com/ailia-models/detic/` on first use. The model is the Swin-B backbone trained on ImageNet-21K and COCO with the LVIS vocabulary (`--model_type SwinB_896_4x --vocabulary lvis` in the Python sample). The ailia-models-unity sample notes that Detic does not run on FP16, so use the CPU, BLAS or an FP32 GPU environment.

## Inference

1. Resize the image so its longer side is 800 px (the Python sample's default `--detection_width`), keeping the aspect ratio.
2. Pass it as RGB values from 0 to 255 in CHW order, shape `(1, 3, H, W)`, as the first input.
3. Pass the output size `[H, W]` as the second input (`im_hw`). The sample uses the resized size, so the masks come back at that resolution instead of the original image's, which keeps the memory small.
4. Read the four outputs: boxes `(N, 4)` as `x0, y0, x1, y1` in the `im_hw` coordinates, scores `(N)`, classes `(N)` and masks `(N, H, W)`.

`decodeDeticOutputs` turns the boxes into normalized `DetectionResult`s and drops empty boxes. `deticMaskOverlay` combines the masks above 0.5 into one ARGB overlay. The classes come back as float values, so they are rounded to integers and looked up in [LvisLabels.kt](app/src/main/java/jp/axinc/ailia_kotlin/LvisLabels.kt).

```kotlin
val sample = AiliaDeticSample(modelDirectory)
sample.downloadModel()
sample.initialize(envId)
val result = sample.detect(bitmap) // detections and the mask overlay
sample.release()
```

## Tests

The unit tests in `InferencePostProcessTest` cover the input size, the box decoding, the mask overlay and the labels. The device test downloads the model, so it only runs when enabled:

```bash
adb shell am instrument -w -r -e detic true -e class jp.axinc.ailia_kotlin.OnnxTFLiteInstrumentedTest#testDeticDetectsAndSegmentsPerson ai.ailia.ailia_kotlin.test/androidx.test.runner.AndroidJUnitRunner
```

It checks that a person is detected with a mask in `person.jpg` and saves the drawn result as `detic-test.png` in the model directory.

## License

- Detic: Apache License 2.0 ([oss/LICENSE_DETIC.txt](oss/LICENSE_DETIC.txt)), from [facebookresearch/Detic](https://github.com/facebookresearch/Detic).
- LVIS category names: [LVIS](https://www.lvisdataset.org/) annotations, CC BY 4.0.
