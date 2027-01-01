# ailia MODELS Kotlin

Run vision, speech and language models on Android with Kotlin and ailia. Browse the [supported models](#supported-models) to find the sample code or [copy a sample into your own app](#copying-one-sample-into-an-application).

## Setup

1. Install Android Studio with Android SDK Platform 35 and a JDK 17 toolchain.
2. From the repository root, fetch the JNI modules at the revisions pinned by this checkout. Repeat this step after switching branches if the submodule revisions change.

   ```shell
   git submodule update --init --recursive
   ```

3. Open the repository root in Android Studio, sync Gradle and run the `app` configuration on an Android device. The Language Models and Voice Agent samples require **arm64-v8a**, the only ABI included in the ailia LLM module.

From the repository root, build the debug APK and run the local unit tests with the Gradle wrapper. On Windows, use `gradlew.bat` in place of `./gradlew`.

```shell
./gradlew :app:assembleDebug :app:testDebugUnitTest
```

The APK is written to `app/build/outputs/apk/debug/app-debug.apk`.

### Build configuration

| Component | Version |
| --- | --- |
| Android SDK | minSdk 21, compileSdk 35, targetSdk 35 |
| Java toolchain | 17 |
| Gradle wrapper | 8.13 |
| Android Gradle Plugin | 8.13.2 |
| Kotlin | 1.8.22 |
| ailia SDK and ailia LLM | 1.7.0 |
| ailia AI Speech and ailia AI Voice | 1.8.0 |

## Running a sample

- **Find a model.** Search the home screen by category or model name, then tap a result. Use Android Back or the toolbar arrow to return to the list and switch models.
- **Choose a runtime.** MobileNetV2, ResNet50, YOLOX-S and YOLOX-S + ByteTrack offer **ONNX** (default) and **TFLite** inside the sample. For vision samples with an **Image Mode** or **Camera Mode** selector, choose the input and environment, then tap **Run**.
- **Check NPU support.** A **QNN** or **Neuron** badge indicates an available NPU backend for a model on the current device. Available environments vary by model and runtime.
- **Configure Voice Agent.** Open **Voice Agent → ailia Voice Agent** to choose speech recognition, a language model and speech synthesis for the same session. See the [Voice Agent guide](voiceagent.md) for Talk, Agent and synthesized test queries.
- **Change the display language.** Open the three-dot menu in the upper-right corner of the model list and select **Settings → Display language**. Choose **System default**, **日本語** or **English** for instructions and messages. Category names, buttons and short status labels stay in English. Voice Agent has separate settings for speech recognition and synthesis languages.

### Downloads and permissions

The app includes [sample images, audio and text](app/src/main/res/raw). It downloads model files on first use and reuses them from app-specific storage. If you switch models or backends, the app may need additional files. In **Settings**, you can review and delete downloaded NPU packages for speech recognition and language models.

The app uses `INTERNET` for downloads. It requests `CAMERA` or `RECORD_AUDIO` when a feature needs the camera or microphone. Speaker profiles enrolled in **Speaker Verification** and **Voice Filter** are kept in memory until the app process ends.

### Speech and voice quantization

In the standalone Speech2Text and Text2Speech samples, **Quantization** defaults to **None**. Select **INT8 (CPU)** for Whisper, SenseVoice Small, GPT-SoVITS V2-Pro or any V2-Pro Distill size. This selects CPU (ID 0) and uses the original ONNX files. Choosing another backend resets quantization to **None**. The next Run, Record or Generate action reopens the model with the selected mode.

[ailia Voice Agent](voiceagent.md) has separate controls for recognition and synthesis. On CPU, Whisper Large V3 Turbo and GPT-SoVITS V2-Pro Distill Small default to **INT8 (CPU)**. Qwen3-TTS always streams on CPU, CPU INT8 and precompiled QNN or Neuron packages.

## Supported models

Categories follow the order in the app. Under **Language Models**, choose **LLM**, **VLM**, **ALM** or **ToolUse**. In the runtime and JNI columns, `/` separates alternative runtimes or modules and `+` joins those used together.

| Category | Model sample | Runtime |
| --- | --- | --- |
| Anomaly Detection | [PaDiM](app/src/main/java/jp/axinc/ailia_kotlin/AiliaPadimSample.kt) (ResNet18 / Wide ResNet50-2) | ailia SDK |
| Background Removal | [U-2-Net](app/src/main/java/jp/axinc/ailia_kotlin/AiliaU2NetSample.kt) | ailia SDK |
| Classification | [MobileNetV2, ResNet50](app/src/main/java/jp/axinc/ailia_kotlin/AiliaTFLiteClassificationSample.kt) (TFLite) and [MobileNetV2, ResNet50, ViT-B/16](app/src/main/java/jp/axinc/ailia_kotlin/AiliaOnnxClassificationSample.kt) (ONNX) | ailia TFLite Runtime / ailia SDK |
| Language Models → LLM | [Gemma 2 2B, Gemma 4 E2B, Gemma 4 E4B](app/src/main/java/jp/axinc/ailia_kotlin/AiliaLLMSample.kt) (text) | ailia LLM |
| Language Models → VLM | [Gemma 4 E2B, Gemma 4 E4B](app/src/main/java/jp/axinc/ailia_kotlin/AiliaMultimodalLLMSample.kt) (image and text) | ailia LLM |
| Language Models → ALM | [Gemma 4 E2B, Gemma 4 E4B](app/src/main/java/jp/axinc/ailia_kotlin/AiliaMultimodalLLMSample.kt) (audio and text) | ailia LLM |
| Language Models → ToolUse | [Gemma 4 E2B, Gemma 4 E4B](app/src/main/java/jp/axinc/ailia_kotlin/AiliaToolUseSample.kt) (simulated air conditioner) | ailia LLM |
| Object Detection | [YOLOX-S](app/src/main/java/jp/axinc/ailia_kotlin/AiliaTFLiteObjectDetectionSample.kt) (TFLite), [YOLOX-S](app/src/main/java/jp/axinc/ailia_kotlin/AiliaOnnxObjectDetectionSample.kt) (ONNX), [DETR ResNet50](app/src/main/java/jp/axinc/ailia_kotlin/AiliaDetrSample.kt) and [Detic Swin-B LVIS](app/src/main/java/jp/axinc/ailia_kotlin/AiliaDeticSample.kt) (ONNX) | ailia TFLite Runtime / ailia SDK |
| Pose Estimation | [LightweightHumanPose](app/src/main/java/jp/axinc/ailia_kotlin/AiliaPoseEstimatorSample.kt) | ailia SDK |
| Speaker Verification | [WeSpeaker ResNet34 (VoxCeleb)](app/src/main/java/jp/axinc/ailia_kotlin/AiliaWeSpeakerSample.kt) | ailia SDK |
| Speech2Text | [SenseVoice Small](app/src/main/java/jp/axinc/ailia_kotlin/AiliaSpeechSample.kt) and [Whisper](app/src/main/java/jp/axinc/ailia_kotlin/AiliaSpeechSample.kt) (Tiny, Base, Small, Medium, Large V3, Large V3 Turbo) | ailia AI Speech |
| Text2Speech | [GPT-SoVITS](app/src/main/java/jp/axinc/ailia_kotlin/AiliaVoiceSample.kt) V1, V2, V3, V2-Pro and V2-Pro Distill (Tiny, Small, Base)<br>[Qwen3-TTS and Qwen3-TTS Streaming](app/src/main/java/jp/axinc/ailia_kotlin/AiliaVoiceSample.kt) (0.6B) | ailia AI Voice |
| Tokenize | [Multilingual MiniLMv2 (L12)](app/src/main/java/jp/axinc/ailia_kotlin/AiliaMiniLMv2Sample.kt) (zero-shot text classification) | ailia Tokenizer + ailia SDK |
| Tracking | YOLOX-S + [ByteTrack](app/src/main/java/jp/axinc/ailia_kotlin/AiliaTrackerSample.kt) | ailia Tracker + (ailia TFLite Runtime / ailia SDK) |
| Voice Agent | [ailia Voice Agent](app/src/main/java/jp/axinc/ailia_kotlin/AiliaVoiceAgentSample.kt)<br>**Recognition** — SenseVoice Small or Whisper (Medium, Large V3, Large V3 Turbo)<br>**LLM** — Gemma 4 E2B or E4B<br>**Synthesis** — GPT-SoVITS V2-Pro Distill Small (CPU), GPT-SoVITS V2-Pro (NPU) or streaming Qwen3-TTS (0.6B) | ailia AI Speech + ailia LLM + ailia AI Voice |
| Voice Filter | [ailia Voice Filter](app/src/main/java/jp/axinc/ailia_kotlin/StreamingVoiceFilter.kt) (speaker extraction, 48 kHz)<br>[DeepFilterNet v3](app/src/main/java/jp/axinc/ailia_kotlin/StreamingVoiceFilter.kt) (noise reduction, 48 kHz)<br>[VoiceFilter + GE2E](app/src/main/java/jp/axinc/ailia_kotlin/AiliaVoiceFilterSample.kt) (speaker extraction, 16 kHz) | ailia SDK |

## Copying one sample into an application

### JNI modules

Add the required modules to your project's [settings.gradle](settings.gradle) and declare them as dependencies in [app/build.gradle](app/build.gradle). Where the table lists alternatives, choose `ailia-tflite-jni` for TFLite or `ailia-sdk-jni` for ONNX.

| Category | Required JNI modules |
| --- | --- |
| Anomaly Detection | `ailia-sdk-jni` |
| Background Removal | `ailia-sdk-jni` |
| Classification | `ailia-tflite-jni` / `ailia-sdk-jni` |
| Language Models → LLM | `ailia-llm-jni` |
| Language Models → VLM | `ailia-llm-jni` |
| Language Models → ALM | `ailia-llm-jni` |
| Language Models → ToolUse | `ailia-llm-jni` |
| Object Detection | `ailia-tflite-jni` / `ailia-sdk-jni` |
| Pose Estimation | `ailia-sdk-jni` |
| Speaker Verification | `ailia-sdk-jni` |
| Speech2Text | `ailia-speech-jni` + `ailia-sdk-jni` + `ailia-audio-jni` + `ailia-tokenizer-jni` |
| Text2Speech | `ailia-voice-jni` + `ailia-sdk-jni` + `ailia-audio-jni` + `ailia-tokenizer-jni` |
| Tokenize | `ailia-tokenizer-jni` + `ailia-sdk-jni` |
| Tracking | `ailia-tracker-jni` + (`ailia-tflite-jni` / `ailia-sdk-jni`) |
| Voice Agent | `ailia-speech-jni` + `ailia-llm-jni` + `ailia-voice-jni` + `ailia-sdk-jni` + `ailia-audio-jni` + `ailia-tokenizer-jni` |
| Voice Filter | `ailia-sdk-jni` |

### Source files and resources

Start with the linked sample class and the helper files it uses. Copy any referenced files from [`res/raw`](app/src/main/res/raw) if you want to keep the sample inputs. Include the permissions your app uses in its [manifest](app/src/main/AndroidManifest.xml).

For model downloads, see [ModelDownloader.kt](app/src/main/java/jp/axinc/ailia_kotlin/ModelDownloader.kt) and [ModelDownloadListener.kt](app/src/main/java/jp/axinc/ailia_kotlin/ModelDownloadListener.kt). The downloader checks new files against the expected size and the server's MD5 checksum when available. It reuses existing nonempty files without downloading or hashing them again.

The table above lists runtime dependencies. Shared Kotlin helpers may import additional libraries. For example, [QnnSupport.kt](app/src/main/java/jp/axinc/ailia_kotlin/QnnSupport.kt) imports both ailia LLM and ailia Speech. For the standalone DETR example below, omit `downloadNpuLLMModel`, `isNpuLLMModelDownloaded` and `npuLLMModelSpec` from your copy of the downloader to avoid this dependency.

| Feature | Supporting files |
| --- | --- |
| Anomaly Detection | `PadimDistribution.kt` |
| Background Removal | `ModelInferenceResult.kt` (includes `SegmentationMask`) |
| Classification | `ClassificationResult.kt`, `ModelInferenceResult.kt`, `ImageNetLabels.kt` |
| Object Detection and Tracking | `DetectionResult.kt`, `ModelInferenceResult.kt`, `CategoryColors.kt`, `CocoLabels.kt`, and `LvisLabels.kt` for Detic |
| Speaker Verification | `SpeakerVerificationAudio.kt`, `SpeakerProfileStore.kt` |
| Voice Filter | `StreamingVoiceFilter.kt`, `VoiceFilterAudio.kt`, `SpeakerVerificationAudio.kt`, `SpeakerProfileStore.kt` |

### Running DETR on one image

Place this function in the same package as [AiliaDetrSample.kt](app/src/main/java/jp/axinc/ailia_kotlin/AiliaDetrSample.kt). Call it on a background thread with an environment ID from `AiliaModel.getEnvironments()`. It returns detections without drawing on the bitmap. A failed download, initialization or inference raises `IllegalStateException`.

```kotlin
import android.content.Context
import android.graphics.Bitmap

fun detectOnce(context: Context, bitmap: Bitmap, environmentId: Int): List<DetectionResult> {
    val sample = AiliaDetrSample(ModelDownloader.modelDirectory(context))
    try {
        check(sample.downloadModel()) { "DETR download failed" }
        check(sample.initialize(environmentId)) { "DETR initialization failed" }
        return checkNotNull(sample.detect(bitmap)) { "DETR inference failed" }.value
    } finally {
        sample.release()
    }
}
```

For video, initialize the model once, reuse it across frames and release it after the last inference. Keep initialization, inference and release on the same serial executor. The vision samples separate inference (`detect`, `classify`, `predictMask`) from optional rendering (`drawDetections`, `drawMask`).

## Further reading

- [Voice Filter](voicefilter.md) covers speaker extraction and noise reduction with sample clips or microphone input.
- [Voice Agent](voiceagent.md) covers setup, testing and the speech pipeline.
- [QNN for language models](qnn.md) lists supported model packages and explains backend selection.
- [Detic](detic.md) describes open-vocabulary detection and instance segmentation.
- [Android inference benchmarks](benchmark/README.md) and [ONNX Runtime benchmarks](benchmark/ort/README.md) report YOLOX-S and Detic latency.
- See the [ailia license](https://ailia.ai/en/license/) and [third-party license files](oss) for the SDK and models.

## Screenshots

| | | |
| :---: | :---: | :---: |
| Pose Estimation | Object Detection | Tracking |
| <img src="./demo/pose_estimation.png" alt="Pose Estimation sample" width="240"> | <img src="./demo/object_detection.png" alt="Object Detection sample" width="240"> | <img src="./demo/tracking.png" alt="Tracking sample" width="240"> |
| Classification | Tokenize | Speech2Text |
| <img src="./demo/classification.png" alt="Classification sample" width="240"> | <img src="./demo/tokenizer.png" alt="Tokenize sample" width="240"> | <img src="./demo/speech_to_text.png" alt="Speech2Text sample" width="240"> |
| Text2Speech | LLM | VLM |
| <img src="./demo/text_to_speech.png" alt="Text2Speech sample" width="240"> | <img src="./demo/llm.png" alt="LLM sample" width="240"> | <img src="./demo/multimodal_llm.png" alt="VLM sample" width="240"> |
