# ONNX Runtime benchmark on Android

Mean inference latency in milliseconds for one image with ONNX Runtime 1.24.3, to compare with the [ailia SDK results](../README.md) on the same phone. Lower is faster. Each result excludes the first inference and averages the next 10 calls on the same session.

| Device | Framework | Environment | Threads | YOLOX-S 640 × 640 | Detic SwinB LVIS 600 × 800 |
| --- | --- | --- | --- | ---: | ---: |
| MediaTek MT6991 (OPPO CPH2651, Android 16) | ONNX Runtime | CPU | 8 | 163.9 | 2,617.8 |
|  | ONNX Runtime | NeuroPilot | 8 | 26.3 | 2,482.5 |
|  | ONNX Runtime | CPU | default | 264.6 | 4,219.4 |
|  | ailia SDK ¹ | CPU | 8 | 129.4 | 2,704.5 |
|  | ailia SDK ¹ | MediaTek-Neuron | 8 | 22.8 | 1,996.4 |

1. From [the ailia SDK benchmark](../README.md), measured in the app. `Ailia.MULTITHREAD_AUTO` uses all 8 logical processors of this SoC. The ONNX Runtime default took as long as 4 threads, so compare the rows with 8 threads.

The ONNX Runtime program runs from `adb shell`, not in an app.

## Output checks

The NeuroPilot outputs are compared with the ONNX Runtime CPU outputs, matching boxes one-to-one by descending IoU (minimum 0.5).

| Model | CPU detections | NeuroPilot detections | Same class | Mean box IoU |
| --- | ---: | ---: | ---: | ---: |
| YOLOX-S | 21 | 21 | 21 | 0.999 |
| Detic SwinB LVIS | 27 | 27 | 27 | 1.000 |

YOLOX-S detections are counted with a score of 0.4 and class-wise NMS at an IoU of 0.45. The count differs from the 17 of the app, which uses its own preprocessing and the ailia detector API.

## Configuration

- [ONNX Runtime 1.24.3](https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime-android/1.24.3/) (`onnxruntime-android`), with all graph optimizations.
- [NeuroPilot Execution Provider 0.4.0](https://github.com/onnxruntime/onnxruntime-ep-neuropilot/releases/tag/v0.4.0) with `NEURON_FLAG_USE_FP16=1` and `NEURON_FLAG_CPU_DISABLED=1`.
- YOLOX-S: 275 of 281 nodes run on NeuroPilot.
- Detic: the input dimensions are fixed to 600 × 800 in every environment. On NeuroPilot, `NEURON_FLAG_FORCE_SKIP_OPS_STRING` leaves only convolutions to the NPU (39 of 3,143 nodes). This was the fastest configuration that ran correctly:
  - With every supported operator on the NPU, the first inference returned an error.
  - With the settings of the ailia-models Genio 520 benchmark (`Gather`, `Pow` and `Resize` on the CPU, minimum group size 20), Detic took 2,829.5 ms (8 threads, 5 calls).
- The models and images are the same as in [the ailia SDK benchmark](../README.md#test-setup).

## How to run

1. Install the Android NDK (r28c was used), and `numpy`, `opencv-python` and `pillow` for Python.
2. Get [ailia-models](https://github.com/ailia-ai/ailia-models) and run the `yolox` and `detic` samples once, which download `yolox_s.opt.onnx` and `Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx`.
3. Download and extract `onnxruntime-android-1.24.3.aar` (a zip file) and `onnxruntime-ep-neuropilot-v0.4.0-android-arm64-v8a.tar.gz` from the links above.
4. Connect the phone and run:

```bash
ANDROID_NDK=/path/to/ndk \
AILIA_MODELS=/path/to/ailia-models \
ORT_AAR=/path/to/extracted/aar \
NEUROPILOT_EP=/path/to/onnxruntime-ep-neuropilot-v0.4.0-android-arm64-v8a \
./run.sh [adb serial]
```

`run.sh` builds `ort_benchmark.cpp`, prepares the inputs with `prepare_inputs.py`, runs each configuration in a temporary directory on the phone, removes that directory and writes the results to `<soc>/` with `summarize.py`. The files from this measurement are in [mt6991](mt6991), with the time of each call and the number of nodes per execution provider.
