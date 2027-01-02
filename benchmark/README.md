# Android inference benchmarks

For Whisper and GPT-SoVITS on CPU, see [Speech and voice quantization](speech.md).

Mean inference latency in milliseconds for one image with the ailia SDK on Android. Lower is faster. Each result excludes the first inference and averages the next 10 calls on the same model instance. The procedure follows the ailia-models benchmarks for Genio 520, Apple M2 and i.MX 95 (`benchmark/genio520`, `benchmark/m2` and `benchmark/imx95`).

| Device | Environment | YOLOX-S 640 × 640 | Detic SwinB LVIS 600 × 800 |
| --- | --- | ---: | ---: |
| Qualcomm SM7635 (SHARP SH-M33, Android 17) | CPU | 244.6 | 4,527.6 |
|  | CPU-OpenBlas | 242.5 | 10,109.6 |
|  | VulkanDNN FP32 | 372.1 | 8,179.7 |
|  | VulkanDNN FP16 | 242.7 | — ¹ |
| Qualcomm SM8475 (ASUS ASUS_AI2202, Android 14) | CPU | 197.7 | 4,192.9 |
|  | CPU-OpenBlas | 205.2 | 7,232.0 |
|  | VulkanDNN FP32 | 109.4 | 3,464.4 |
|  | QNN (HTP) | 36.2 | 3,050.0 |
| MediaTek MT6991 (OPPO CPH2651, Android 16) | CPU | 129.4 | 2,704.5 |
|  | CPU-OpenBlas | 130.7 | 3,814.6 |
|  | VulkanDNN FP32 | 65.8 | 1,985.1 |
|  | VulkanDNN FP16 | 42.3 | — ¹ |
|  | MediaTek-Neuron | 22.8 | 1,996.4 |

1. Detic returned 2 detections instead of 27 on the FP16 Vulkan environments, so the output is not valid and the time is not shown. Detic needs FP32.

The SM7635 NPU does not support FP16, so the ailia SDK QNN environment is not measured on it, as in the app. The SM8475 Vulkan driver exposes no FP16 environment.

On SM8475, Detic with QNN took about 374 seconds from environment enumeration to the end of the 10 timed calls. The calls took 30.5 seconds in total. The remaining 343 seconds, including model loading and warm-up, are excluded from the mean. Android logged Scudo memory allocation warnings during setup. The run completed with 27 detections.

For ONNX Runtime with the NeuroPilot execution provider on the MT6991, see [ort](ort/README.md).

## Test setup

- All devices used ailia MODELS Kotlin on the `qnn_neuron` branch with `Ailia.MULTITHREAD_AUTO`. SM7635 and MT6991 used ailia SDK 1.7.0 from `ailia-sdk-jni` at `11ca7bb`.
- SM8475 used `qnn_neuron` at `8072334` with the Android `arm64-v8a` Release binary from [ailia-sdk-jni at `9e8de4e`](https://github.com/ailia-ai/ailia-sdk-jni/commit/9e8de4e354e38e6537f43ff7946fcb47e31432b4). This build of ailia SDK 1.7.0 (`1b28596427`) enables QNN, Neuron Adapter, Vulkan and OpenBLAS. The test app used the package ID `ai.ailia.ailia_kotlin_qnn.benchmark`.
- YOLOX-S: `yolox_s.opt.onnx` and [input.jpg](https://github.com/ailia-ai/ailia-models/blob/1ebf26dfc4c0c2642db92c0e9518b7b860a4667a/object_detection/yolox/input.jpg) from ailia-models at `1ebf26df`.
- Detic: `Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx` and [desk.jpg](https://github.com/ailia-ai/ailia-models/blob/1ebf26dfc4c0c2642db92c0e9518b7b860a4667a/object_detection/detic/desk.jpg) from ailia-models at `1ebf26df`.

## Measurement procedure

[ObjectDetectionBenchmarkTest.kt](../app/src/androidTest/java/jp/axinc/ailia_kotlin/ObjectDetectionBenchmarkTest.kt) runs the measurement on each ailia SDK environment of the device.

1. Prepare the inputs once as in the Python samples.
   - YOLOX-S: apply the `yolox_utils.preproc` steps (fit into 640 × 640 keeping the aspect ratio, pad with 114, BGR, CHW).
   - Detic: resize the longer side to 800 (600 × 800 for `desk.jpg`, RGB, CHW) and pass the original image size `[960, 1280]` as `im_hw`. The memory settings follow `detic.py`: environment 0 (CPU) reuses intermediate buffers, and the other environments reduce them.
2. Time each call with `System.nanoTime()`: `AiliaModel.predict` for YOLOX-S, and setting both inputs, `update` and reading all four outputs for Detic, as `Net.predict` does in Python.
3. Exclude model loading, image preprocessing, application postprocessing and rendering. Operations inside the ONNX graph, including Detic mask generation, count toward latency.
4. To check the output, count the YOLOX-S detections with the ailia detector API (score 0.4, IoU 0.45) and the Detic detections with a score of 0.5 or more. The counts are in the per-run table.

Run it with:

```bash
adb shell am instrument -w -r -e benchmark true -e class jp.axinc.ailia_kotlin.ObjectDetectionBenchmarkTest ai.ailia.ailia_kotlin_qnn.test/androidx.test.runner.AndroidJUnitRunner
```

On the `main` branch the ailia SDK has no QNN or MediaTek Neuron environment, so the test measures the CPU and Vulkan environments, and the app package is `ai.ailia.ailia_kotlin`:

```bash
adb shell am instrument -w -r -e benchmark true -e class jp.axinc.ailia_kotlin.ObjectDetectionBenchmarkTest ai.ailia.ailia_kotlin.test/androidx.test.runner.AndroidJUnitRunner
```

`-e benchModels yolox,detic`, `-e benchEnv cpu,npu` and `-e benchRuns 10` select the models, environments and number of runs. The results are saved as `benchmark-yolox_s.json` and `benchmark-detic.json` in `/sdcard/Android/data/ai.ailia.ailia_kotlin_qnn/files/` (`ai.ailia.ailia_kotlin` on `main`). The files from this measurement are in [sm7635](sm7635), [sm8475](sm8475) and [mt6991](mt6991).

## Per-run times (ms)

| SoC | Model | Environment | Detections | Times |
| --- | --- | --- | ---: | --- |
| SM7635 | YOLOX-S | CPU | 17 | 254.5, 243.8, 242.0, 244.3, 253.0, 245.1, 240.4, 240.0, 240.3, 242.9 |
| SM7635 | YOLOX-S | CPU-OpenBlas | 17 | 246.4, 243.5, 244.1, 240.0, 241.5, 241.3, 241.4, 242.1, 241.4, 243.6 |
| SM7635 | YOLOX-S | VulkanDNN FP32 | 17 | 371.8, 367.4, 370.9, 372.7, 377.3, 370.4, 372.4, 373.3, 372.1, 372.7 |
| SM7635 | YOLOX-S | VulkanDNN FP16 | 17 | 243.6, 246.7, 244.1, 243.7, 243.3, 241.1, 238.7, 241.5, 240.8, 243.7 |
| SM8475 | YOLOX-S | CPU | 17 | 187.8, 203.4, 187.9, 175.4, 211.7, 196.0, 208.0, 200.7, 220.5, 185.8 |
| SM8475 | YOLOX-S | CPU-OpenBlas | 17 | 191.6, 189.8, 198.0, 196.1, 184.1, 211.2, 222.6, 230.5, 196.2, 231.8 |
| SM8475 | YOLOX-S | VulkanDNN FP32 | 17 | 169.3, 109.0, 102.1, 102.1, 101.9, 101.8, 102.0, 102.0, 102.0, 102.2 |
| SM8475 | YOLOX-S | QNN (HTP) | 17 | 29.4, 35.1, 37.8, 35.9, 39.3, 36.9, 37.5, 36.4, 37.9, 36.1 |
| MT6991 | YOLOX-S | CPU | 17 | 135.5, 135.2, 129.3, 125.5, 125.7, 135.6, 125.6, 126.2, 129.2, 126.6 |
| MT6991 | YOLOX-S | CPU-OpenBlas | 17 | 167.5, 130.2, 135.0, 125.7, 124.6, 124.8, 125.8, 125.9, 124.1, 123.5 |
| MT6991 | YOLOX-S | VulkanDNN FP32 | 17 | 70.0, 63.2, 65.7, 66.2, 65.2, 64.7, 66.2, 66.4, 65.8, 64.5 |
| MT6991 | YOLOX-S | VulkanDNN FP16 | 17 | 54.0, 36.8, 39.3, 41.4, 41.0, 41.9, 41.7, 41.1, 41.1, 44.8 |
| MT6991 | YOLOX-S | MediaTek-Neuron | 17 | 21.6, 20.6, 24.5, 24.1, 22.0, 22.1, 21.6, 24.5, 24.0, 22.9 |
| SM7635 | Detic SwinB LVIS | CPU | 27 | 4588.3, 4504.8, 4551.8, 4543.4, 4483.8, 4541.1, 4526.8, 4502.6, 4510.5, 4522.8 |
| SM7635 | Detic SwinB LVIS | CPU-OpenBlas | 27 | 10073.4, 10140.9, 10108.6, 10076.9, 10260.1, 10003.5, 10105.1, 10130.5, 10028.7, 10168.0 |
| SM7635 | Detic SwinB LVIS | VulkanDNN FP32 | 27 | 8451.7, 8164.1, 8178.7, 8289.9, 8162.9, 8104.1, 8158.4, 8047.3, 8145.9, 8094.1 |
| SM7635 | Detic SwinB LVIS | VulkanDNN FP16 | 2 | 4102.0, 3799.5, 3839.5, 3744.8, 3753.9, 3862.9, 3752.2, 3824.4, 3942.0, 3860.5 |
| SM8475 | Detic SwinB LVIS | CPU | 27 | 4278.7, 4199.6, 4148.6, 4229.4, 4210.7, 4194.2, 4173.5, 4177.8, 4160.1, 4156.3 |
| SM8475 | Detic SwinB LVIS | CPU-OpenBlas | 27 | 7488.1, 7160.1, 7190.3, 7188.1, 7254.4, 7291.4, 7177.4, 7153.5, 7226.9, 7190.1 |
| SM8475 | Detic SwinB LVIS | VulkanDNN FP32 | 27 | 3593.3, 3612.7, 3499.6, 3416.1, 3529.9, 3396.8, 3495.7, 3338.5, 3362.6, 3399.1 |
| SM8475 | Detic SwinB LVIS | QNN (HTP) | 27 | 2964.1, 3056.9, 3151.4, 2852.3, 3156.8, 3132.1, 3129.0, 2959.0, 3028.9, 3069.8 |
| MT6991 | Detic SwinB LVIS | CPU | 27 | 2779.5, 2694.6, 2685.5, 2697.5, 2701.5, 2686.6, 2687.4, 2684.8, 2730.1, 2697.9 |
| MT6991 | Detic SwinB LVIS | CPU-OpenBlas | 27 | 3769.0, 3787.7, 3853.7, 3823.7, 3824.4, 3782.7, 3827.8, 3841.0, 3771.9, 3863.8 |
| MT6991 | Detic SwinB LVIS | VulkanDNN FP32 | 27 | 1928.6, 1964.3, 1930.1, 2007.1, 1898.9, 2126.7, 2011.1, 2057.5, 1922.7, 2003.9 |
| MT6991 | Detic SwinB LVIS | VulkanDNN FP16 | 2 | 1117.7, 1093.6, 1030.1, 1068.8, 1030.6, 1041.8, 1060.6, 1044.4, 1067.4, 1020.9 |
| MT6991 | Detic SwinB LVIS | MediaTek-Neuron | 27 | 1976.0, 1976.4, 1959.1, 2004.9, 1979.2, 2056.7, 2016.8, 1983.9, 2002.4, 2008.2 |
