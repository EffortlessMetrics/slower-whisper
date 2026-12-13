# Audio feature enrichment

Start with [one saved transcript](QUICKSTART_AUDIO_ENRICHMENT.md) and its
matching normalized mono WAV. The transcriber writes the JSON into
`whisper_json/` and the waveform into `input_audio/`. Both files must describe
the same timeline. Enrichment reads each segment’s audio interval and adds
measurements under `segments[].audio_state`.

## What the fields mean

| Group | Inputs and interpretation |
| --- | --- |
| `prosody.pitch` | Estimated fundamental frequency in hertz, variation and contour. Silence and unvoiced sounds can yield a null frequency. |
| `prosody.energy` | Frame energy in dB RMS. Recording gain and distance affect the result. |
| `prosody.rate` | The segment duration and transcript text determine words and estimated syllables per second. Recognition errors and language affect the estimate. |
| `prosody.pauses` | Count and duration of quiet intervals. A quiet interval alone cannot identify a speaker change. |
| `emotion.valence`, `emotion.arousal`, `emotion.dominance` | Estimated dimensions with a numeric `score` in [0, 1] and a categorical `level`. These are outputs of a regression model. |
| `emotion.categorical` | A different model supplies the leading labels and per-label probabilities. Use `primary` and `secondary` for rank. Displayed probabilities can tie after rounding. |

Emotion predictions can vary with the language, recording, speaker and model.
They do not establish a person’s feelings, intentions or health. Use a
[benchmark with appropriate references](BENCHMARKS.md) to measure quality.
The separate [semantic pass](LLM_SEMANTIC_ANNOTATOR.md) operates on text.

### Speaker baselines

The normal audio pass uses a sample of segments from the **recording** for
relative prosody levels. In a conversation that sample can contain several
voices. Inspect `meta.audio_enrichment.speaker_baseline` and
`speaker_baseline_computed`. For one speaker, select that speaker’s segments
before calling the [prosody helpers](PROSODY_QUICK_REFERENCE.md).

## Installation and setup

Use Linux with Python 3.12 or 3.13 for the regular
[installed checks](INSTALLED_PRODUCT.md). To reproduce the source candidate,
install its wheel or use a locked checkout. A package index may have an
earlier version.

### Step 1: Install Dependencies

For pitch, energy, rate and pauses, install the prosody extra. This path runs on CPU without model downloads.

```bash
python -m pip install 'slower-whisper[enrich-prosody]'
```

To include emotion recognition and its resampler, use `python -m pip install 'slower-whisper[enrich-prosody,emotion]'`. The `full` extra includes speaker diarization as well.

### Step 2. Check prosody

Run this CPU check with `enrich-prosody`. It measures a synthetic 200 Hz tone with a silent interval. The text supplies the syllables for the rate calculation.

```bash
python - <<'PY'
import numpy as np
from transcription.prosody import extract_prosody

sr = 16000
audio = (0.3 * np.sin(2 * np.pi * 200 * np.arange(2 * sr) / sr)).astype(np.float32)
audio[12000:20000] = 0
features = extract_prosody(audio, sr, "Check the sound after the pause.")
assert 195 < features["pitch"]["mean_hz"] < 205
assert np.isfinite(features["energy"]["db_rms"])
assert features["rate"]["syllables_per_sec"] > 0
assert features["pauses"]["count"] >= 1
print("Pitch, energy, rate and pause checks passed.")
PY
```

### Step 3. Check emotion only if you installed `emotion`

On first use, the default models download from Hugging Face. Allow about 2.5 GB for `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` and `ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition`. The following test runs both models on synthetic input. The predictions on noise have no emotional meaning.

```bash
python - <<'PY'
import numpy as np
from transcription.emotion import extract_emotion_dimensional, extract_emotion_categorical

audio = np.random.default_rng(0).normal(0, 0.1, 16000).astype(np.float32)
dim = extract_emotion_dimensional(audio, 16000)
cat = extract_emotion_categorical(audio, 16000)
for key in ("valence", "arousal", "dominance"):
    assert np.isfinite(dim[key]["score"])
assert cat["categorical"]["primary"]
print("Both emotion models returned results.")
PY
```

## Read an interval in seconds

The example reads seconds 10 through 20 from a recording at least 20 seconds
long. SoundFile’s `start` and `stop` arguments count **frames**. Use the
segment extractor to convert seconds to frame positions and read only that
part of the normalized WAV.

```python
from transcription.audio_utils import AudioSegmentExtractor
from transcription.prosody import extract_prosody

reader = AudioSegmentExtractor("input_audio/meeting1.wav")
audio, sr = reader.extract_segment(10.0, 20.0, clamp=False)
assert len(audio) == 10 * sr
text = "Replace this with the words spoken in the interval."
prosody = extract_prosody(audio, sr, text)
print(prosody["pitch"]["mean_hz"], prosody["pauses"]["count"])
```

The [low-level emotion functions](#step-3-check-emotion-only-if-you-installed-emotion)
expect a nonempty mono waveform and a positive integer sample rate.
The recognizer resamples to 16 kHz. It rejects nonfinite audio and classifier
scores. Very short utterances can provide too few samples for a model.

## Enrich a recording from Python

This example measures prosody on CPU and writes a **separate** output file.
Use an unused destination or keep a copy of earlier output before running it
again. The public API reuses WAV readers and can process multiple segments
without loading the full recording for every segment.

```python
from transcription import EnrichmentConfig, enrich_transcript, load_transcript, save_transcript

source = load_transcript("whisper_json/meeting1.json", strict=True)
config = EnrichmentConfig(
    device="cpu",
    skip_existing=False,
    enable_prosody=True,
    enable_emotion=False,
)
result = enrich_transcript(source, "input_audio/meeting1.wav", config)
if not result.segments:
    raise ValueError("No audio segments to measure")
for segment in result.segments:
    state = segment.audio_state or {}
    if state.get("extraction_status", {}).get("prosody") != "success":
        raise RuntimeError(f"Check the audio for segment {segment.id}")
save_transcript(result, "review/prosody.json")
```

To request both emotion models, install the `emotion` extra and set
`enable_emotion=True` and `enable_categorical_emotion=True`. Check the two
additional status entries before saving. The
[checkout example](../examples/emotion_integration.py) shows that policy
and summarizes a saved file. Its default output is the sibling file
`meeting1_enriched.json`. Use `--output` to keep review files outside future
directory runs.

## Check the saved result

- Read `meta.audio_enrichment` for the feature switches and counts of
  successful, partial and failed segments. Check the requested features
  individually before using their values.
- Each `audio_state.extraction_status` contains `prosody`,
  `emotion_dimensional`, `emotion_categorical` and an error list. A skipped
  or failed feature supplies no measurement. If one model fails, another
  can still succeed. See the [schema example](SCHEMA.md) for the full shape.
- The [CLI](CLI_REFERENCE.md) can save a partial result and retries an
  earlier total failure. Use `--no-skip-existing` to refresh partial
  measurements. The [optional cache](CONFIGURATION.md#reuse-segment-measurements)
  excludes incomplete measurements.

## Troubleshooting

- **No model available.** Check the installed extra, available disk space,
  access to the [model cache](MODEL_CACHE.md) and the two model repositories
  below. For a pass without emotion weights, use `--no-enable-emotion` and
  leave categorical emotion disabled.
- **GPU memory pressure.** Select `--device cpu` for enrichment or set
  `device="cpu"` in the configuration. First use still needs the weights.
- **No pitch.** Check for a voiced interval in the matching WAV and install
  `enrich-prosody`. Verify the setup using the [tone check](#step-2-check-prosody).
- **Unexpected timings.** Check the recording and segment boundaries before
  interpreting features. Compare the same file, models, device and cache
  state when [measuring performance](PERFORMANCE.md).

## Model references

- [Dimensional Wav2Vec2 model](https://huggingface.co/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim)
- [Categorical Wav2Vec2 model](https://huggingface.co/ehcalabres/wav2vec2-lg-xlsr-en-speech-emotion-recognition)
- [Praat via Parselmouth](https://parselmouth.readthedocs.io/) for pitch
- [librosa](https://librosa.org/) for emotion input resampling
