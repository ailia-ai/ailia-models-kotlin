# Android inference benchmarks

Mean inference latency in milliseconds for one image with the ailia SDK on Android. Lower is faster. Each result excludes the first inference and averages the next 10 calls on the same model instance. The procedure follows the ailia-models benchmarks for Genio 520, Apple M2 and i.MX 95 (`benchmark/genio520`, `benchmark/m2` and `benchmark/imx95`).

| Device | Environment | YOLOX-S 640 × 640 | Detic SwinB LVIS 600 × 800 |
| --- | --- | ---: | ---: |
| Qualcomm SM7635 (SHARP SH-M33, Android 17) | CPU | 243.0 | 4,438.6 |
|  | CPU-OpenBlas | 241.9 | 10,357.4 |
|  | VulkanDNN FP32 | 370.5 | 8,961.3 |
|  | VulkanDNN FP16 | 243.8 | — ¹ |
| Qualcomm SM8475 (ASUS ASUS_AI2202, Android 14) | CPU | 205.4 | 4,221.6 |
|  | CPU-OpenBlas | 202.2 | 7,914.8 |
|  | VulkanDNN FP32 | 110.0 | 4,511.0 |
|  | QNN (HTP) | 56.8 | error ² |
| MediaTek MT6991 (OPPO CPH2651, Android 16) | CPU | 131.5 | 2,685.3 |
|  | CPU-OpenBlas | 164.5 | 3,771.5 |
|  | VulkanDNN FP32 | 64.9 | 2,012.1 |
|  | VulkanDNN FP16 | 42.2 | — ¹ |
|  | MediaTek-Neuron | 20.6 | 2,002.8 |

1. Detic returned 2 detections instead of 27 on the FP16 Vulkan environments, so the output is not valid and the time is not shown. Detic needs FP32.
2. Detic failed on the SM8475 QNN environment with `QNN graphExecute failed (error=6001): QNN_GRAPH_ERROR_INVALID_HANDLE` in a QNN segment. A second run in a new process failed the same way.

The SM7635 NPU does not support FP16, so the ailia SDK QNN environment is not measured on it, as in the app. The SM8475 Vulkan driver exposes no FP16 environment.

## Test setup

- ailia MODELS Kotlin, branch `qnn_neuron`, with the ailia SDK 1.7.0 library that adds the QNN and MediaTek Neuron environments (`ailia-sdk-jni` at `fcf577e`). The models use `Ailia.MULTITHREAD_AUTO`.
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

`-e benchModels yolox,detic`, `-e benchEnv cpu,npu` and `-e benchRuns 10` select the models, environments and number of runs. The results are saved as `benchmark-yolox_s.json` and `benchmark-detic.json` in `/sdcard/Android/data/ai.ailia.ailia_kotlin_qnn/files/`. The files from this measurement are in [sm7635](sm7635), [sm8475](sm8475) and [mt6991](mt6991).

## Per-run times (ms)

| SoC | Model | Environment | Detections | Times |
| --- | --- | --- | ---: | --- |
| SM7635 | YOLOX-S | CPU | 17 | 252.6, 240.5, 241.1, 245.2, 238.4, 243.9, 240.9, 240.0, 242.5, 245.4 |
| SM7635 | YOLOX-S | CPU-OpenBlas | 17 | 254.0, 241.7, 239.1, 243.3, 239.2, 241.2, 238.5, 239.0, 243.2, 240.2 |
| SM7635 | YOLOX-S | VulkanDNN FP32 | 17 | 371.7, 369.9, 369.4, 371.5, 369.0, 375.1, 371.8, 368.0, 370.0, 368.4 |
| SM7635 | YOLOX-S | VulkanDNN FP16 | 17 | 244.7, 242.3, 243.8, 245.5, 243.2, 243.3, 244.7, 243.7, 243.9, 242.4 |
| SM8475 | YOLOX-S | CPU | 17 | 231.3, 205.4, 189.8, 191.7, 198.5, 181.3, 203.2, 231.0, 195.7, 225.8 |
| SM8475 | YOLOX-S | CPU-OpenBlas | 17 | 208.8, 195.5, 221.2, 197.7, 195.8, 196.1, 221.7, 207.7, 189.1, 188.3 |
| SM8475 | YOLOX-S | VulkanDNN FP32 | 17 | 171.0, 111.6, 102.0, 102.6, 102.2, 102.2, 102.5, 101.9, 101.9, 102.2 |
| SM8475 | YOLOX-S | QNN (HTP) | 17 | 51.0, 52.9, 55.3, 57.9, 58.6, 57.3, 57.5, 60.1, 59.2, 58.6 |
| MT6991 | YOLOX-S | CPU | 17 | 147.4, 121.7, 123.1, 129.9, 120.0, 188.0, 132.0, 116.6, 117.3, 118.6 |
| MT6991 | YOLOX-S | CPU-OpenBlas | 17 | 147.3, 127.6, 169.6, 178.4, 184.3, 169.6, 129.1, 191.6, 160.6, 187.1 |
| MT6991 | YOLOX-S | VulkanDNN FP32 | 17 | 67.8, 63.4, 63.3, 66.0, 64.0, 66.0, 65.6, 63.2, 65.6, 63.7 |
| MT6991 | YOLOX-S | VulkanDNN FP16 | 17 | 53.4, 40.2, 38.2, 40.5, 42.5, 42.2, 42.9, 40.7, 40.4, 41.4 |
| MT6991 | YOLOX-S | MediaTek-Neuron | 17 | 14.9, 17.5, 20.1, 22.5, 22.2, 18.1, 19.5, 22.5, 24.1, 24.3 |
| SM7635 | Detic SwinB LVIS | CPU | 27 | 4492.8, 4430.2, 4474.6, 4447.7, 4441.8, 4408.4, 4453.4, 4397.7, 4438.9, 4400.9 |
| SM7635 | Detic SwinB LVIS | CPU-OpenBlas | 27 | 10142.1, 10323.0, 10432.5, 10361.3, 10196.8, 10413.6, 10480.6, 10336.6, 10404.3, 10483.0 |
| SM7635 | Detic SwinB LVIS | VulkanDNN FP32 | 27 | 9038.2, 8959.9, 8897.3, 8957.2, 8912.8, 8941.6, 9012.2, 8990.1, 8920.5, 8983.5 |
| SM7635 | Detic SwinB LVIS | VulkanDNN FP16 | 2 | 4512.5, 4332.5, 4283.9, 4294.6, 4303.9, 4320.3, 4306.1, 4299.1, 4292.6, 4334.4 |
| SM8475 | Detic SwinB LVIS | CPU | 27 | 4283.3, 4109.7, 4149.5, 4240.0, 4265.5, 4280.6, 4208.9, 4241.1, 4221.7, 4215.8 |
| SM8475 | Detic SwinB LVIS | CPU-OpenBlas | 27 | 7577.1, 7549.4, 7406.9, 7421.4, 7619.6, 7624.1, 7468.8, 7580.7, 7479.5, 11420.7 |
| SM8475 | Detic SwinB LVIS | VulkanDNN FP32 | 27 | 4649.1, 4746.4, 4655.7, 4431.4, 4589.6, 4472.1, 4355.1, 4391.7, 4388.5, 4429.9 |
| MT6991 | Detic SwinB LVIS | CPU | 27 | 2821.9, 2659.9, 2639.6, 2694.3, 2684.5, 2693.1, 2660.7, 2665.7, 2697.6, 2635.5 |
| MT6991 | Detic SwinB LVIS | CPU-OpenBlas | 27 | 3759.8, 3921.0, 3842.0, 3649.1, 3697.7, 3804.4, 3734.8, 3726.1, 3830.2, 3750.0 |
| MT6991 | Detic SwinB LVIS | VulkanDNN FP32 | 27 | 2028.8, 1990.4, 1946.4, 2004.5, 2022.6, 2033.9, 2003.9, 2010.8, 2067.3, 2012.0 |
| MT6991 | Detic SwinB LVIS | VulkanDNN FP16 | 2 | 1110.5, 991.6, 1041.0, 1027.4, 997.1, 992.6, 1017.3, 1004.2, 1076.5, 1012.7 |
| MT6991 | Detic SwinB LVIS | MediaTek-Neuron | 27 | 1925.9, 2024.5, 1993.7, 2028.4, 2023.2, 1915.8, 2051.9, 1961.4, 2031.4, 2072.2 |
