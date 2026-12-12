# LibriCSS Dataset Setup for Diarization Evaluation

This guide explains how to set up the **LibriCSS (LibriSpeech Continuous Speech Separation)** dataset for evaluating slower-whisper's diarization performance, especially in overlapping speech scenarios.

## Quick Reference

**Expected root:** `~/.cache/slower-whisper/benchmarks/libricss/` (or `SLOWER_WHISPER_BENCHMARKS/libricss/`)

**Iterator:** `transcription.benchmarks.iter_libricss()`

## Overview

LibriCSS is commonly used to test diarization under realistic overlap conditions. It is derived from LibriSpeech and includes multi-speaker sessions with overlapping segments.

**Primary evaluation task:** Speaker diarization (DER/JER)
**Audio format:** WAV (recommended) or other standard audio formats
**Reference format:** RTTM for speaker turns

## Setup Instructions

### Step 1: Download LibriCSS

LibriCSS is distributed separately from LibriSpeech. Follow the official dataset instructions for download and licensing.

```
https://github.com/chenzhuo1011/libri_css
```

> Note: LibriCSS licensing and redistribution terms follow the upstream sources. Always review the official documentation before use.

### Step 2: Stage the Data

slower-whisper expects LibriCSS to be staged under your benchmarks cache:

```bash
# Default location
~/.cache/slower-whisper/benchmarks/libricss/

# Or set a custom location
export SLOWER_WHISPER_BENCHMARKS=/path/to/benchmarks
```

**Required directory structure:**

```
benchmarks/libricss/
├── audio/
│   ├── <recording_id>.wav
│   └── ...
├── rttm/
│   ├── <recording_id>.rttm
│   └── ...
└── splits/
    ├── test.txt
    ├── dev.txt
    └── train.txt
```

**Key conventions:**
- `recording_id` must match between audio and RTTM (e.g., `meeting_001.wav` + `meeting_001.rttm`).
- Put one recording ID per line in `splits/test.txt`. If both `A.wav` and `A.flac` are staged, specify the exact filename to select one of them. Both use `A.rttm` and the same recording ID. A bare `A` is ambiguous. Choose distinct IDs across sessions and overlap conditions. A directory with no split files is treated as one local test set, in sorted order. A named split must exist if another split has already been defined.

### Step 3: Provide RTTM Reference Annotations

Diarization metrics require reference speaker turns in RTTM format. The iterator will parse RTTM files when present.

**RTTM format:**
```
SPEAKER <file_id> <channel> <start> <duration> <NA> <NA> <speaker_id> <NA> <NA>
```

Provide valid RTTM turns for every selected recording. Missing references, mismatched recording IDs, empty annotations or incomplete speaker rows stop the run. Two simultaneous speakers keep separate tracks, even when their boundaries coincide.

### Step 4: Verify Setup

```bash
uv run --locked python scripts/fetch_datasets.py verify --dataset libricss
uv run --locked slower-whisper benchmark --track diarization --dataset libricss --dry-run
```

These commands check the prepared selection. Keep your channel selection, preprocessing instructions, overlap conditions and reference conversion with the results. Credit Chen et al., *Continuous Speech Separation. Dataset and Analysis* (ICASSP 2020).

```python
from transcription.benchmarks import iter_libricss

for sample in iter_libricss(split="test", limit=3):
    print(sample.id, sample.audio_path)
```

You should see valid paths for the first few samples.

## Troubleshooting

**"LibriCSS not found"**
- Confirm the dataset is staged under `SLOWER_WHISPER_BENCHMARKS/libricss/`
- Check that the `audio/` directory exists and contains files

**"No reference speakers"**
- Ensure RTTM files exist under `rttm/` with matching `recording_id`
- Verify RTTM formatting and speaker IDs

## Related Documentation

- [BENCHMARKS.md](BENCHMARKS.md) - Benchmark CLI usage
- [SPEAKER_DIARIZATION.md](SPEAKER_DIARIZATION.md) - Diarization design and metrics
- [CALLHOME_SETUP.md](CALLHOME_SETUP.md) - RTTM-based diarization setup pattern
