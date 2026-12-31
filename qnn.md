# Running the LLM samples on the NPU (QNN)

The LLM / VLM / ALM / Tool Use samples can run Gemma 4 on the Qualcomm NPU through the ailia LLM QNN backend.
The following SoCs have converted models for the default QNN format (v1.6.0).

| SoC | Gemma 4 E2B | Gemma 4 E4B | Activation precision |
| --- | --- | --- | --- |
| `sm8475` | Yes | No | FP16 |
| `sm7635` | Yes | Yes | INT16 |
| `sm8735` (SH-M35) | Yes | Yes | INT16 |

On `sm8475`, E4B exceeds the 2 GB context binary limit of Hexagon v69.
On `sm8735`, only v1.6.0 is available. Selecting v1.5.0 or v1.5.1 in debug settings falls back to CPU.
The backend selector defaults to QNN when the detected SoC, model and format have a matching package
(see [QnnSupport.kt](app/src/main/java/jp/axinc/ailia_kotlin/QnnSupport.kt)).

For example, the v1.6.0 download names for E2B on `sm8735` are
`gemma4-e2b-sm8735-int16-mtp.qnn` for prefill and decode,
`gemma4-e2b-sm8735-int16-mtp-assistant.qnn` for optional speculative decoding, and
`gemma4-e2b-sm8735-int16-mmproj.qnn` for image and audio input. The context
length is fixed at conversion time, so the samples open them with `n_ctx = 0`.

The LLM sample also has a `2048 tok` button next to Send. It pastes an ailia introduction text taken from
[ailia.ai](https://ailia.ai/) ([ailia_intro.txt](app/src/main/res/raw/ailia_intro.txt)), trimmed with the model
tokenizer to 2048 tokens, and clears the chat history so the next Send measures the prefill of that text alone.
After generation the status line reports the measured prefill throughput (PPS) and decode throughput, for example
`Prefill 2065 tokens 259.45 tokens/s (7959 ms) / Decode 894 tokens 7.48 tokens/s`.

On `sm8735`, Voice Agent offers `QNN (NPU) sm8735` for Whisper Medium, Large V3 and Large V3 Turbo.
SenseVoice Small has no QNN package. Speech2Text also supports Whisper Tiny, Base and Small on QNN.
Text2Speech offers QNN for GPT-SoVITS V2-Pro, Qwen3-TTS and Qwen3-TTS Streaming.
The Whisper v1.6.0, ailia Voice v1.7.0 and Gemma packages use INT16 and remain available even when the
general ailia SDK environment shows an FP16 warning.

The ailia SDK QNN backend requires FP16 on the NPU. On SoCs without FP16 support the environment list shows
`This SoC QNN FP16 not supported` and the QNN entries cannot be selected. FP16 support does not follow the
Hexagon version (SM8550 supports it while SM7635 and SM8635 do not, although all three are v73), so
[QnnSupport.kt](app/src/main/java/jp/axinc/ailia_kotlin/QnnSupport.kt) carries the per-SoC list taken from the
QAIRT 2.47 SDK (`libPyBackendInfo`: `PyBackendInfo("HTP", soc).get_soc_info_subset().supportsFp16`).

In the model list, ONNX samples show **QNN** or **Neuron** when the matching ailia SDK environment is selectable.
The label applies to ONNX only for models that also offer TFLite. QNN-GPU and devices without HTP FP16 support
do not qualify for the ONNX QNN label. Speech, voice and Gemma labels depend on their own device-specific packages.

On MediaTek SoCs the ailia SDK environment list also shows `MediaTek-Neuron`, the Neuron Adapter backend of
the ailia SDK, so the ONNX samples (YOLOX, classification, U-2-Net, DETR and others) can run on the MediaTek NPU.
ONNX samples select Neuron by default when available, including when switching back from TFLite.
You can choose a different environment in the sample.
It loads the device library `libneuronusdk_adapter.mtk.so` (or `libneuronusdk_adapter.8.mtk.so`,
`libneuronusdk_adapter.9.mtk.so`, or the unsuffixed `libneuronusdk_adapter.so`, declared for devices such as Genio 520 / mt8391), which the app declares with
`<uses-native-library android:required="false">` in [AndroidManifest.xml](app/src/main/AndroidManifest.xml).
The QNN and Neuron environments of the ailia SDK are not used by ailia AI Speech, so the Speech2Text and
Voice Agent speech backend lists leave them out.
