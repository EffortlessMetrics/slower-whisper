# Prosody Module - Quick Reference Card

## Installation
```bash
python -m pip install 'slower-whisper[enrich-prosody]'
```

## Basic Usage
```python
import numpy as np
from transcription.prosody import extract_prosody

sr = 16000
audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)).astype(np.float32)
text = "A short test"
features = extract_prosody(audio, sr, text)
# Returns: {'pitch': {...}, 'energy': {...}, 'rate': {...}, 'pauses': {...}}
```

## Function Signatures

Pass a mono NumPy array, a sample rate in Hz and the corresponding text.
The optional start and end times label log messages. Slice the array first
to limit the measurement to a segment.

```text
extract_prosody(audio, sr, text, speaker_baseline=None, start_time=0.0, end_time=None)
compute_speaker_baseline(segments_data, min_samples_for_good=5, min_samples_for_low=2)
baseline_from_prosody(measurements, min_samples_for_good=5, min_samples_for_low=2)
```

### Helper Functions

```text
extract_pitch_features(audio, sr)
extract_energy_features(audio, sr)
extract_speech_rate(audio, sr, text, duration)
extract_pause_features(audio, sr, duration)
count_syllables(text)
detect_pauses(audio, sr, silence_threshold=-40, min_pause_duration=0.15)
categorize_value(value, thresholds)
normalize_to_baseline(value, baseline_median, baseline_std=None)
```

## Output Schema
```jsonc
{
  "pitch": {
    "level": "high",              // Category
    "mean_hz": 245.3,             // Average pitch
    "std_hz": 32.1,               // Pitch variation
    "variation": "moderate",      // Low/moderate/high
    "contour": "rising"           // Rising/falling/flat
  },
  "energy": {
    "level": "loud",              // Category
    "db_rms": -8.2,               // Loudness in dB
    "variation": "low"            // Low/moderate/high
  },
  "rate": {
    "level": "fast",              // Category
    "syllables_per_sec": 6.3,    // Speech rate
    "words_per_sec": 3.1          // Word rate
  },
  "pauses": {
    "count": 2,                   // Number of pauses
    "longest_ms": 320,            // Longest pause
    "density": "sparse"           // Pause frequency
  }
}
```

## Categories (5-level)
- **Pitch:** very_low, low, neutral, high, very_high
- **Energy:** very_quiet, quiet, normal, loud, very_loud
- **Rate:** very_slow, slow, normal, fast, very_fast
- **Pauses:** very_sparse, sparse, moderate, frequent, very_frequent

## Thresholds

Use the module constants to check the current cutoffs. Each threshold is an
exclusive upper bound. To experiment with a different cutoff, copy the table
and pass it to `categorize_value`.

```python
from transcription.prosody import PITCH_THRESHOLDS, categorize_value

thresholds = {**PITCH_THRESHOLDS, "neutral": 190}
assert categorize_value(185, thresholds) == "neutral"
assert categorize_value(185, PITCH_THRESHOLDS) == "high"
```

The other tables are `ENERGY_THRESHOLDS`, `RATE_THRESHOLDS` and
`PAUSE_DENSITY_THRESHOLDS`. A speaker baseline changes how the pitch, energy
and rate levels are assigned.

## Common Patterns

### Extract from segment
```python
start, end = 0.0, 0.75
segment_audio = audio[int(start * sr):int(end * sr)]
features = extract_prosody(segment_audio, sr, text)
```

### With speaker baseline
```python
from transcription.prosody import compute_speaker_baseline

# Substitute several distinct segments from one speaker for a useful baseline.
segments = [{"audio": audio, "sr": sr, "text": text}]
baseline = compute_speaker_baseline(segments)
assert baseline["quality"] == "insufficient"
features = extract_prosody(audio, sr, text, speaker_baseline=baseline)
```

If you already have a list of dictionaries returned by `extract_prosody`,
pass it to `baseline_from_prosody` to avoid measuring the audio twice.

### Access specific features
```python
pitch_level = features["pitch"]["level"]
pitch_hz = features["pitch"]["mean_hz"]
energy_db = features["energy"]["db_rms"]
rate_syl = features["rate"]["syllables_per_sec"]
pause_count = features["pauses"]["count"]
```

## Dependencies and performance

The `enrich-basic` extra supplies NumPy and SoundFile. Pitch values are unavailable without Parselmouth. Empty audio has no energy measurement. The frame calculations run on CPU. See [the enrichment benchmark](../benchmarks/INTERPRETING_RESULTS.md) for a reproducible measurement.

## Examples
```bash
# Quick start
python3 examples/prosody_quickstart.py

# Full demo
python3 examples/prosody_demo.py

# Tests
python3 -m pytest tests/test_prosody.py -v
```

## Documentation

- [Prosody guide](PROSODY.md)
- [Feature extraction](../transcription/prosody.py)
- [Energy and pause tests](../tests/test_prosody_frames.py)
