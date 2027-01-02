# Speech and voice quantization on Android

These measurements compare **None** and **INT8** in ailia Speech and ailia Voice 1.8.0 on CPU (environment ID 0). Both modes use the same ONNX files. The [benchmark](../app/src/androidTest/java/jp/axinc/ailia_kotlin/QuantizationBenchmarkTest.kt) measures the speech and synthesis stages independently. It excludes model loading, reference preparation, playback and LLM generation.

Each time is the median of three calls after one warm-up per model and mode, with None first. Speedup is the median time with None divided by the median time with INT8. Device temperature and clock speed can affect the results.

## Recognition

Whisper transcribed the bundled 10.512-second English recording `demo.wav` with automatic language detection. Timing includes VAD, transcription and reading the results.

| Model | Device | None (ms) | INT8 (ms) | Speedup |
| --- | --- | ---: | ---: | ---: |
| Whisper Tiny | SH-M33 (SM7635) | 2,604.5 | 719.8 | 3.62× |
| Whisper Tiny | CPH2651 (MT6991) | 1,465.8 | 506.9 | 2.89× |
| Whisper Tiny | ASUS_AI2202 (SM8475) | 2,117.9 | 474.5 | 4.46× |
| Whisper Medium | SH-M33 (SM7635) | 40,869.2 | 6,010.8 | 6.80× |
| Whisper Medium | CPH2651 (MT6991) | 18,342.7 | 3,260.9 | 5.63× |
| Whisper Medium | ASUS_AI2202 (SM8475) | 34,758.0 | 3,993.3 | 8.70× |

## Synthesis

Both models synthesized “こんにちは。今日はいい天気ですね。” with the bundled `reference_audio_girl.wav`. Timing includes Japanese text conversion. V2-Pro takes the reference audio directly. Distill Tiny uses the GE model from Voice Agent and reuses one unquantized reference export for both modes.

The real-time factor (RTF) is processing time divided by generated audio duration. The table shows the median of the three per-call RTFs. Values below 1 mean that synthesis was faster than playback. Output duration can vary between runs, so the RTF comparison complements the time for the fixed text.

| Model | Device | None (ms) | INT8 (ms) | Speedup | None RTF | INT8 RTF |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GPT-SoVITS V2-Pro | SH-M33 (SM7635) | 9,454.2 | 1,498.4 | 6.31× | 3.891 | 0.528 |
| GPT-SoVITS V2-Pro | CPH2651 (MT6991) | 5,599.3 | 853.9 | 6.56× | 2.267 | 0.301 |
| GPT-SoVITS V2-Pro | ASUS_AI2202 (SM8475) | 7,386.8 | 1,324.7 | 5.58× | 3.078 | 0.466 |
| V2-Pro Distill Tiny (GE) | SH-M33 (SM7635) | 3,284.1 | 547.3 | 6.00× | 1.283 | 0.221 |
| V2-Pro Distill Tiny (GE) | CPH2651 (MT6991) | 1,635.4 | 261.5 | 6.25× | 0.610 | 0.105 |
| V2-Pro Distill Tiny (GE) | ASUS_AI2202 (SM8475) | 2,580.8 | 405.0 | 6.37× | 1.008 | 0.163 |

## Reproduce

Install the debug and Android test APKs. The benchmark downloads missing models on the first run. To select a device, add `-s SERIAL` after `adb`.

```sh
adb shell am instrument -w -r -e quantizationBenchmark true \
  -e class jp.axinc.ailia_kotlin.QuantizationBenchmarkTest \
  ai.ailia.ailia_kotlin.test/androidx.test.runner.AndroidJUnitRunner
```

Each `benchmark=` entry lists the model, mode, iteration, elapsed milliseconds and audio milliseconds. Discard iteration 0 before calculating medians. Add `-e int8First true` to reverse the order of the two modes. This test checks for nonempty output. It does not measure recognition accuracy or voice quality.
