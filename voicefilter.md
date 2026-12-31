# Voice Filter

Open **Voice Filter** in the model list and choose a model. Tap **Filter Wav** for the sample clip, or select **Mic**, record a clip and tap **Filter**. Compare the results with **Play Before** and **Play After**.

| Model | Task | Sample WAV |
| --- | --- | --- |
| ailia Voice Filter | Extract the selected speaker at 48 kHz (`-m voicefilter`) | `voicefilter_mixed.wav` with `ref-voice` |
| DeepFilterNet v3 | Reduce background noise at 48 kHz without a reference speaker (`-m deepfilternet`) | `voicefilter_babble_15db.wav` |
| VoiceFilter + GE2E | Extract the selected speaker at 16 kHz | `voicefilter_mixed.wav` with `ref-voice` |

The two 48 kHz models process the clip in 10 ms steps following the [Python sample](https://github.com/ailia-ai/ailia-models/tree/master/audio_processing/ailia_voice_filter). The speaker encoders differ, so each speaker extraction model keeps its own enrolled profiles for the session.

The [mixed and reference clips](http://swpark.me/voicefilter/) and the [babble noise example](https://jmvalin.ca/demo/rnnoise/) come from the sample. See the licenses for [ailia Voice Filter](oss/LICENSE_AILIA_VOICE_FILTER.txt), [DeepFilterNet](oss/LICENSE_DEEPFILTERNET.txt) and the [speaker encoder](oss/LICENSE_GE2E3K.txt).
