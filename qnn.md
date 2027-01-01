# Running the LLM samples on the NPU (QNN)

The LLM / VLM / ALM / Tool Use samples can run Gemma 4 on the Qualcomm NPU through the ailia LLM QNN backend.
The app selects the following models for the default QNN format (v1.6.0).

| SoC | Gemma 4 E2B | Gemma 4 E4B | Activation precision |
| --- | --- | --- | --- |
| `sm7475` | Yes | No | FP16 |
| `sm8475` | Yes | No | FP16 |
| `sm7635` | Yes | Yes | INT16 |
| `sm8735` (SH-M35) | Yes | Yes | INT16 |

On `sm7475` and `sm8475`, E4B exceeds the 2 GB context binary limit of Hexagon v69.
On `sm7475` and `sm8735`, the app only supports the default Gemma format. Selecting v1.5.0 or v1.5.1 in debug settings falls back to CPU.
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

### SM7475 deployment

Only Gemma 4 E2B uses QNN on SM7475. The app downloads the following FP16 packages from
`gs://ailia-models/gemma/qnn/v1.6.0/` and adds `-v1.6.0` before the local `.qnn` extension.

- `gemma4-e2b-sm7475-fp16-mtp.qnn`
- `gemma4-e2b-sm7475-fp16-mtp-assistant.qnn`
- `gemma4-e2b-sm7475-fp16-mmproj.qnn`

The ailia LLM backend selects these packages independently of the general ailia SDK FP16 check.
Graph Switching defaults to on for VLM, ALM and Voice Agent on SM7475.

### Speech and voice

On `sm8735`, Voice Agent offers `QNN (NPU) sm8735` for Whisper Medium, Large V3 and Large V3 Turbo.
SenseVoice Small has no QNN package. Speech2Text also supports Whisper Tiny, Base and Small on QNN.
Text2Speech offers QNN for GPT-SoVITS V2-Pro, Qwen3-TTS and Qwen3-TTS Streaming.
The Whisper v1.6.0, ailia Voice v1.7.0 and Gemma packages use INT16 and remain available even when the
general ailia SDK environment shows an FP16 warning.

### FP16 support

The ailia SDK QNN backend requires FP16 on the NPU. On SoCs without FP16 support the environment list shows
`This SoC QNN FP16 not supported` and the QNN entries cannot be selected. FP16 support does not follow the
Hexagon version (SM8550 supports it while SM7635 and SM8635 do not, although all three are v73), so
[QnnSupport.kt](app/src/main/java/jp/axinc/ailia_kotlin/QnnSupport.kt) carries the per-SoC list taken from the
QAIRT 2.47 SDK (`libPyBackendInfo`: `PyBackendInfo("HTP", soc).get_soc_info_subset().supportsFp16`).
