# ailia MODELS Kotlin

Android Studio sample collection for running ailia SDK models from Kotlin. Each `Ailia*Sample.kt` keeps model download, preprocessing, inference, postprocessing, and resource release close together so one model can be copied into another application without bringing `MainActivity` with it.

The app opens with a searchable model list grouped by feature. Under **Language Models**, choose a model from **LLM**, **VLM**, **ALM**, or **ToolUse**. Tap a model to open its sample. Models with NPU support on this device show **QNN** or **Neuron**. Use Android Back or the toolbar arrow to return to the list and switch models. Tap the three dots (…) in the upper-right corner of the list to open **Settings**. Under **Display language**, choose **System default**, **日本語**, or **English**. This setting controls instructions and messages across all samples, including Voice Agent. Categories, controls and short status labels stay in English.

For **MobileNetV2**, **ResNet50**, **YOLOX-S** and **YOLOX-S + ByteTrack**, select **ONNX** (default) or **TFLite** after opening the sample. Choose a backend next to **Run** and tap **Run** to start inference.

Under **Voice Agent**, select **ailia Voice Agent** to configure speech recognition, the LLM, and speech synthesis together.

## Test environment

- macOS / Windows 11
- Android Studio 2025.1.3
- Gradle 8.13.2
- Kotlin 1.8.22
- minSdk 21 / targetSdk 35
- ailia SDK 1.5.0

## Setup

Fetch the JNI modules, then open the repository root in Android Studio.

```shell
git submodule update --init --recursive
```

Models bundled in `res/raw` run without a download. Other models are downloaded when Run, Record, Generate, or Send is pressed and are stored in the application's durable model directory. A progress bar is shown while a transfer is active.

## Supported models

| Category | Model sample | Runtime |
| --- | --- | --- |
| Anomaly Detection | [PaDiM](app/src/main/java/jp/axinc/ailia_kotlin/AiliaPadimSample.kt) (ResNet18 / Wide ResNet50-2) | ailia SDK + CameraX |
| Pose Estimation | [Lightweight Human Pose Estimation](app/src/main/java/jp/axinc/ailia_kotlin/AiliaPoseEstimatorSample.kt) | ailia SDK |
| Object Detection | [YOLOX TFLite](app/src/main/java/jp/axinc/ailia_kotlin/AiliaTFLiteObjectDetectionSample.kt), [YOLOX ONNX](app/src/main/java/jp/axinc/ailia_kotlin/AiliaOnnxObjectDetectionSample.kt), [DETR ResNet50](app/src/main/java/jp/axinc/ailia_kotlin/AiliaDetrSample.kt), [Detic Swin-B (LVIS 1203 classes, instance masks)](app/src/main/java/jp/axinc/ailia_kotlin/AiliaDeticSample.kt) | ailia TFLite Runtime / ailia SDK |
| Object Tracking | [ByteTrack](app/src/main/java/jp/axinc/ailia_kotlin/AiliaTrackerSample.kt) with YOLOX | ailia Tracker + detector runtime |
| Image Classification | [MobileNetV2 / ResNet50 TFLite](app/src/main/java/jp/axinc/ailia_kotlin/AiliaTFLiteClassificationSample.kt), [MobileNetV2 / ResNet50 / ViT-B/16 ONNX](app/src/main/java/jp/axinc/ailia_kotlin/AiliaOnnxClassificationSample.kt) | ailia TFLite Runtime / ailia SDK |
| Background Removal | [U-2-Net](app/src/main/java/jp/axinc/ailia_kotlin/AiliaU2NetSample.kt) | ailia SDK |
| Zero-Shot Classification | [multilingual-MiniLMv2 L12](app/src/main/java/jp/axinc/ailia_kotlin/AiliaMiniLMv2Sample.kt) | ailia Tokenizer + ailia SDK |
| Speech to Text | [Whisper / SenseVoice Small](app/src/main/java/jp/axinc/ailia_kotlin/AiliaSpeechSample.kt) | ailia AI Speech (CPU / QNN / Neuron on MT6991 / MT8391) |
| Speaker Verification | [WeSpeaker ResNet34 (VoxCeleb)](app/src/main/java/jp/axinc/ailia_kotlin/AiliaWeSpeakerSample.kt) | ailia SDK |
| Voice Filtering | [VoiceFilter + GE2E](app/src/main/java/jp/axinc/ailia_kotlin/AiliaVoiceFilterSample.kt) | ailia SDK |
| Text to Speech | [GPT-SoVITS V1 / V2 / V3 / V2-Pro / V2-Pro Distill (Tiny / Small / Base), Qwen3-TTS 0.6B / Qwen3-TTS Streaming 0.6B](app/src/main/java/jp/axinc/ailia_kotlin/AiliaVoiceSample.kt) | ailia AI Voice (CPU / V2-Pro and Qwen3-TTS on QNN SM7635 / SM8475 / SM8735 / Neuron MT6991 / MT8391) |
| LLM | [Gemma 4 E2B / E4B / Gemma 2 2B](app/src/main/java/jp/axinc/ailia_kotlin/AiliaLLMSample.kt) | ailia LLM (CPU / QNN / Neuron on MT6991 / MT8391) |
| Multimodal LLM (VLM) | [Gemma 4 E2B / E4B + mmproj](app/src/main/java/jp/axinc/ailia_kotlin/AiliaMultimodalLLMSample.kt) | ailia LLM (CPU / QNN / Neuron on MT6991 / MT8391) |
| Audio LLM (ALM) | [Gemma 4 E2B / E4B + mmproj](app/src/main/java/jp/axinc/ailia_kotlin/AiliaMultimodalLLMSample.kt) | ailia LLM (CPU / QNN / Neuron on MT6991 / MT8391) |
| Tool Use | [Gemma 4 E2B / E4B + air conditioner tool](app/src/main/java/jp/axinc/ailia_kotlin/AiliaToolUseSample.kt) | ailia LLM (CPU / QNN / Neuron on MT6991 / MT8391) |
| Voice Agent | [ailia Voice Agent](app/src/main/java/jp/axinc/ailia_kotlin/AiliaVoiceAgentSample.kt) (Whisper Medium / Large V3 / Large V3 Turbo → Gemma 4 E2B / E4B → GPT-SoVITS V2-Pro Distill Tiny / V2-Pro (NPU) / Qwen3-TTS 0.6B (streaming)) | ailia AI Speech + ailia LLM + ailia AI Voice |

## Speech and voice quantization

With ailia Speech and ailia Voice 1.8.0, **Quantization** defaults to **None**. Select **INT8 (CPU)** for Whisper, SenseVoice Small, GPT-SoVITS V2-Pro or any V2-Pro Distill size. This selects CPU (ID 0) and uses the original ONNX files. Choosing another backend resets quantization to **None**. The next Run, Record or Generate action reopens the model with the selected mode.

[ailia Voice Agent](voiceagent.md) has separate controls for recognition and synthesis. Qwen3-TTS always streams on CPU, CPU INT8 and precompiled QNN or Neuron packages.

## Live anomaly detection with PaDiM

1. Open **Anomaly Detection → PaDiM**. Select `resnet18` (default, 47 MB) or `wide_resnet50_2` (275 MB) and a backend. Tap **Start camera** to download the model on first use and open the preview.
2. Choose a camera exposed by Android CameraX. Keep the camera and lighting fixed, with a normal scene in the preview. Tap **RECORD 5SEC**. The app retains 30 evenly spaced frames in memory. A slower camera may take longer to supply 30 distinct frames.
3. After learning the reference distribution, the app automatically scores live frames. Yellow to red highlights increasing deviation above the threshold. Lower the threshold to detect smaller changes. Raise it if normal variation triggers alerts.
4. Use **Record again** to replace the reference, or **Stop** to change the camera or backbone. Stopping, leaving the screen or rotating the device ends the session.

This sample follows the [ailia PaDiM example](https://github.com/ailia-ai/ailia-models/tree/master/anomaly_detection/padim) ([license](oss/LICENSE_PADIM.txt)). It combines three intermediate tensors at a 56 × 56 patch resolution and selects 100 or 550 feature channels. The network uses `memory_mode = 0` with layer fusion disabled to retain intermediate tensors. QNN and Neuron are excluded. [PadimDistribution.kt](app/src/main/java/jp/axinc/ailia_kotlin/PadimDistribution.kt) computes regularized Mahalanobis distances in the 30-frame sample space. The initial threshold is estimated from held-out reference scores. The score is the peak of the smoothed map, in distance units.

## Documents

- [ailia Voice Agent](voiceagent.md): Voice Agent sample usage, test mode and internal design
- [Running the LLM samples on the NPU (QNN)](qnn.md): QNN backend for ailia LLM, supported SoCs and FP16 support
- [Detic](detic.md): Detic open-vocabulary detection and segmentation (LVIS 1203 classes), inference steps and license
- [Android inference benchmarks](benchmark/README.md): YOLOX-S and Detic latency on each ailia SDK environment (CPU, Vulkan, QNN, MediaTek Neuron) and how to measure it

## Copying one sample into an application

Add only the JNI modules needed by the selected sample.

| Sample | Required Gradle modules |
| --- | --- |
| ONNX vision, U-2-Net, DETR, Detic, PaDiM | `ailia-sdk-jni` |
| TFLite vision | `ailia-tflite-jni` |
| ByteTrack | `ailia-tracker-jni` plus the selected detector runtime |
| multilingual-MiniLMv2 | `ailia-sdk-jni`, `ailia-tokenizer-jni` |
| Whisper / SenseVoice | `ailia-speech-jni` |
| WeSpeaker | `ailia-sdk-jni` |
| VoiceFilter | `ailia-sdk-jni` |
| GPT-SoVITS / Qwen3-TTS | `ailia-voice-jni`, `ailia-audio-jni`, `ailia-sdk-jni` |
| Gemma text or multimodal | `ailia-llm-jni` |

For a downloadable model, also copy [ModelDownloader.kt](app/src/main/java/jp/axinc/ailia_kotlin/ModelDownloader.kt). It uses a temporary file, validates HTTP status and size, records a SHA-256 sidecar, and only then moves the model into place. The sample constructors require a model directory so storage ownership is explicit.

```kotlin
val modelDirectory = ModelDownloader.modelDirectory(context)
val sample = AiliaDetrSample(modelDirectory)

executor.execute {
    if (sample.downloadModel() && sample.initialize(environmentId)) {
        val inference = sample.detect(bitmap)
        val detections: List<DetectionResult> = inference?.value.orEmpty()
    }
}
```

Run native initialization, inference, and release on the same serial executor. Do not release a model from the UI thread while inference is active.

The inference-facing result classes are independent of the SDK wrappers:

- Detection and tracking: `DetectionResult.kt`, `ModelInferenceResult.kt`, `CocoLabels.kt`, and `CategoryColors.kt`
- Classification: `ClassificationResult.kt`, `ModelInferenceResult.kt`, and `ImageNetLabels.kt`
- Background removal: `ModelInferenceResult.kt` (`SegmentationMask`)
- Speaker verification: `SpeakerVerificationAudio.kt` and the session-only `SpeakerProfileStore.kt`
- Voice filtering: `VoiceFilterAudio.kt` and the session-only `SpeakerProfileStore.kt`

`detect`, `classify`, and `predictMask` return typed results without drawing. `drawDetections` and `drawMask` are optional Android renderers. The `process...` methods remain small compatibility wrappers used by the demo UI.

Models in `res/raw` must be copied with their sample. Downloaded filenames and URLs are declared beside each model enum or at the top of its sample class. `INTERNET` is required for those downloads; `CAMERA` and `RECORD_AUDIO` are requested only when the corresponding feature is used.

## Screenshots

| | | |
| :---: | :---: | :---: |
| Pose Estimation | Object Detection | Tracking |
| <img src="./demo/pose_estimation.png" width="240"> | <img src="./demo/object_detection.png" width="240"> | <img src="./demo/tracking.png" width="240"> |
| Classification | Zero-Shot Classification | Speech to Text |
| <img src="./demo/classification.png" width="240"> | <img src="./demo/tokenizer.png" width="240"> | <img src="./demo/speech_to_text.png" width="240"> |
| Text to Speech | LLM | Multimodal LLM |
| <img src="./demo/text_to_speech.png" width="240"> | <img src="./demo/llm.png" width="240"> | <img src="./demo/multimodal_llm.png" width="240"> |
