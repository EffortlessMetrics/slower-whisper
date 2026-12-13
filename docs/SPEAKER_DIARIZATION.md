# Speaker Diarization in slower-whisper

Use batch diarization to label speakers within one recording. Persistent
names require separate, experimental [speaker matching](SPEAKER_IDENTITY.md).
Live speaker attribution is unavailable. The design notes and historical
measurements below describe earlier versions. For the current support matrix
see [Installed product checks](INSTALLED_PRODUCT.md).

**Requirements:**
- Install diarization dependencies: `uv sync --extra diarization`
- FFmpeg for normalizing raw inputs. The diarizer accepts a normalized 16 kHz mono WAV.
- HuggingFace token with access to pyannote models when using the real backend (`auto`): `export HF_TOKEN=...` (not needed for `stub`/`missing`)

**Backend modes (env: `SLOWER_WHISPER_PYANNOTE_MODE`, default `auto`):**
- `auto`: real pyannote if installed (requires HF_TOKEN)
- `stub` assigns synthetic speakers to the first and second halves of a recording. This test mode needs no token or model download for diarization. ASR still needs its own model.
- `missing`: simulate missing dependency/import error for graceful-failure paths

Check `meta.diarization.backend` before using a speaker label. The value
`stub` marks a simulation. A successful simulation has status `ok` even
when no segments were assigned. Turns cite only their own segments.

With `auto` and `--enable-diarization`, resuming a saved simulation requests
new labels without repeating ASR. A failed replacement leaves the previous
JSON intact. Successful replacement clears speaker statistics, identity
links and chunks based on the old labels. Use `--enable-chunking` to
rebuild chunks in that pass. When turns cover only part of the speech,
the builder groups the original segments in order. Unassigned passages
keep their text without acquiring a speaker. Regenerate other
speaker-derived data before use.

Older versions could label simulations as `pyannote.audio`. If you ran
those versions in test mode, reprocess the original in a clean project.

### Reading audio

The simulation uses the PCM WAV header or the benchmark decoder for
formats such as FLAC in a prepared LibriCSS split. It requires a positive
duration and reports failure if it cannot measure one.

The installed diarization extra uses `pyannote.audio` 4. When TorchCodec
is available the pipeline receives the file path. Otherwise SoundFile loads
the normalized recording into memory as float32 samples and the pipeline
receives the waveform and sample rate. Allow about 220 MiB of sample memory
per hour at 16 kHz mono, plus model and processing overhead.

If preloading fails or the file has no samples, `Diarizer.run` reports the
read error. Check the WAV before retrying. A silent recording with samples
is valid input. Installed checks exercise the real waveform reader and
compare samples. The model results in those checks use fixture annotations.

---

## Measure diarization on the generated recordings

Run the fixture check from the repository root. It evaluates all three
recordings, reads the saved report back and checks the simulated backend
and manifest. It writes reports in a temporary directory.

```bash
uv run --locked --extra dev python benchmarks/check_diarization_stub.py
```

For a measured result, first arrange access to the model and configure
`HF_TOKEN` in your environment. Use separate output paths so that a new
run preserves earlier evidence.

```bash
uv run --locked --extra dev --extra diarization python benchmarks/eval_diarization.py \
  --dataset benchmarks/data/diarization \
  --pyannote-mode auto --device cpu --gate \
  --output-md results/diarization.md \
  --output-json results/diarization.json
```

Compare the measurement, backend and input digests in each receipt.
A simulated run checks assignment and scoring. A measured run on
generated voices still cannot establish accuracy on real meetings.

### CI coverage

Pull requests exercise the stub on the committed fixtures without a Hub
token. The weekly and manual [model checks](CI_CHECKS.md#model-checks)
run real pyannote when gated access is available. A skipped evaluation
provides no diarization error rate.

---

## Overview

Speaker diarization answers the question **"who spoke when?"** by:

1. Identifying distinct speakers in an audio file
2. Attributing each ASR segment to a speaker
3. Building a global `speakers[]` table with metadata
4. Enabling downstream turn structure and speaker-aware analysis

**Design principle:** Never re-run ASR. Diarization operates on existing transcripts + audio.

---

## Design Decisions (v1.1)

These decisions are **locked contracts** for v1.1. Implementation must follow these rules.

### 1. Speaker ID Format

**Decision:** Normalize all speaker IDs to `spk_N` format (`spk_0`, `spk_1`, ...).

**Rationale:**
- Predictable, transport-safe, decoupled from backend (pyannote, future alternatives)
- Raw backend IDs (e.g. pyannote's `SPEAKER_00`) are implementation details, not part of the schema
- Debugging support via `meta.diarization.raw_speaker_ids` if needed (optional)

**Implementation:**
```python
def _normalize_speaker_id(raw_id: str, speaker_map: dict[str, int]) -> str:
    """Map backend speaker IDs to spk_N format."""
    if raw_id not in speaker_map:
        speaker_map[raw_id] = len(speaker_map)
    return f"spk_{speaker_map[raw_id]}"
```

---

### 2. Segment-to-Speaker Assignment Strategy

**Decision:** Max overlap duration wins, with 0.3 confidence threshold for unknown.

**Algorithm:**
1. For each ASR segment `[s_start, s_end]`:
   - Compute overlap duration with all `SpeakerTurn`s
   - Choose speaker with **max overlap duration**
   - Compute `overlap_ratio = overlap_duration / segment_duration`
2. If `overlap_ratio >= 0.3`: assign speaker
3. Else: `segment.speaker = None` (unknown)

**Edge cases:**
- **No overlap** (silence/pause): `segment.speaker = None`
- **Equal overlap** (unlikely): choose first speaker ID alphabetically (deterministic)
- **Partial overlap** (<30%): treat as unknown, don't guess

**Why 0.3?**
- Below 30% overlap, attribution is unreliable
- Better to say "unknown" than mislabel
- LLMs handle `null` speaker fields gracefully

**Configurability:**
- `overlap_threshold` is a parameter (default 0.3)
- Not exposed via CLI in v1.1 (may add `--min-speaker-confidence` in v1.2)

---

### 3. Confidence Semantics

**Decision:** Confidence = normalized overlap ratio (NOT backend's internal confidence).

**Formula:**
```python
segment.speaker.confidence = overlap_duration / segment_duration
# Range: [0.0, 1.0]
# 1.0 = segment fully contained in one speaker turn
# <0.3 = unknown (segment.speaker = None)
```

**Why not use pyannote/backend confidence?**
- Backend confidence is frame-level, not segment-level
- Overlap ratio is a clearer signal for segment attribution
- Easier to interpret, debug, and document

**Schema:**
```json
{
  "speaker": {
    "id": "spk_0",
    "confidence": 0.87
  }
}
```

**Note:** This is NOT a calibrated probability. It represents "fraction of segment dominated by this speaker."

---

### 4. Unknown Segment Handling

**Decision:** `segment.speaker = None` for low-confidence assignments.

**When this occurs:**
- Overlap ratio < 0.3
- Segment in silence/pause region (no diarization output)
- Diarization backend failure (graceful degradation)

**Turn building behavior:**
- Skip `None` speaker segments when building `turns[]`
- Log count of unknown segments for debugging

**Rationale:**
- `None` is cleaner than `"spk_unknown"` (known vs. unknown semantic)
- Easier to filter in downstream code
- Explicit "unknown" speaker ID would imply "someone outside the set"

---

### 5. Turn Structure (v1.1 Minimal)

**Decision:** Start new turn on speaker change; minimal metadata in v1.1.

**v1.1 Turn fields:**
```json
{
  "id": "turn_0",
  "speaker_id": "spk_0",
  "start": 0.0,
  "end": 4.2,
  "segment_ids": [0, 1, 2],
  "text": "concatenated segment text"
}
```

**Turn building rules:**
- Group contiguous segments with same `speaker_id`
- Ignore segments with `speaker = None`
- Sort by start time (should already be sorted from ASR)
- Text concatenation: `" ".join(seg.text.strip() for seg in turn_segments)`

**Deferred to v1.2:**
- `interruption_count`, `question_count`, `sentiment_summary`
- `pause_before_ms`, `pause_after_ms`
- Overlap detection and flagging

---

### 6. Per-Speaker Prosody Baselines

**Decision:** Compute after diarization, store in `meta.audio_enrichment.speaker_baselines`.

**Storage location:**
```json
{
  "meta": {
    "audio_enrichment": {
      "speaker_baselines": {
        "spk_0": {"pitch_median_hz": 120.5, "energy_median_db": -22.3},
        "spk_1": {"pitch_median_hz": 215.8, "energy_median_db": -20.1}
      }
    }
  }
}
```

**Behavior:**
- If `len(transcript.speakers) > 0`: compute per-speaker baselines
- Else: use global baseline (current v1.0 behavior)
- Enrichment still runs if diarization disabled (no breaking changes)

---

### 7. Error Handling & Graceful Degradation

**Decision:** Diarization failures don't block transcription.

**Failure modes:**
1. **Backend not installed** (pyannote missing): Log warning, proceed with `speakers = None`
2. **Diarization crashes**: Log error, proceed with `speakers = None`
3. **0 speakers detected**: Log warning, set `speakers = []` (valid but surprising)
4. **>10 speakers detected**: Log warning (likely incorrect), proceed anyway

**Logging:**
```python
logger.warning(
    f"Diarization failed for {wav_path}: {exc}. "
    "Proceeding with speakers=None."
)
```

**Metadata tracking:**
```json
{
  "meta": {
    "diarization": {
      "status": "success" | "skipped" | "failed",
      "backend": "pyannote.audio",
      "model_version": "3.1.1",
      "num_speakers": 2
    }
  }
}
```

---

## Architecture

### Components

**1. Diarization Engine** (`transcription/diarization.py`)
- **Model:** pyannote.audio 4 with the 3.1 diarization pipeline by default (https://github.com/pyannote/pyannote-audio)
- **Input:** Normalized 16kHz mono WAV (from `input_audio/`)
- **Output:** List of `SpeakerTurn` objects with (start, end, speaker_id, confidence)

**2. Speaker-to-Segment Assignment** (`transcription/diarization.py::assign_speakers_to_segments()`)
- **Input:** ASR segments + diarization speaker turns
- **Logic:** Assign speaker with maximum overlap (IoU or duration-based)
- **Output:** Segments with `speaker` field populated + `speakers[]` metadata

**3. Turn Builder** (`transcription/turns.py::build_turns()`)
- **Input:** Speaker-attributed segments
- **Logic:** Group contiguous segments by same speaker
- **Output:** `turns[]` array with turn-level structure

**4. CLI Integration** (`transcription/cli.py`)
- **Flag:** `--enable-diarization` (experimental in v1.1)
- **Behavior:** Run diarization after ASR, before enrichment

### Data Flow

```
┌────────────────┐
│  ASR (Stage 1) │  → transcript.json (speaker = null)
└────────┬───────┘
         │
    --enable-diarization?
         │
         ▼
┌─────────────────────┐
│  Diarization (L2)   │  → SpeakerTurn[]
│  (pyannote.audio)   │     (start, end, speaker_id)
└────────┬────────────┘
         │
         ▼
┌──────────────────────────┐
│  Assign Speakers (L2)    │  → transcript.json
│  (overlap-based)         │     + speakers[] array
│                          │     + segment.speaker populated
└────────┬─────────────────┘
         │
         ▼
┌──────────────────────────┐
│  Build Turns (L2)        │  → transcript.json
│  (group by speaker)      │     + turns[] array
└──────────────────────────┘
```

---

## Schema Impact

### Before Diarization (v1.0 / v1.1 default)

```json
{
  "schema_version": 2,
  "file": "meeting.wav",
  "language": "en",
  "segments": [
    {"id": 0, "start": 0.0, "end": 2.5, "text": "Hello everyone.", "speaker": null},
    {"id": 1, "start": 2.7, "end": 5.0, "text": "Thanks for joining.", "speaker": null}
  ],
  "speakers": null,
  "turns": null
}
```

### After Diarization (v1.1 with --enable-diarization)

```json
{
  "schema_version": 2,
  "file": "meeting.wav",
  "language": "en",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 2.5,
      "text": "Hello everyone.",
      "speaker": {"id": "spk_0", "confidence": 0.92}
    },
    {
      "id": 1,
      "start": 2.7,
      "end": 5.0,
      "text": "Thanks for joining.",
      "speaker": {"id": "spk_1", "confidence": 0.89}
    }
  ],
  "speakers": [
    {
      "id": "spk_0",
      "label": null,
      "total_speech_time": 2.5,
      "num_segments": 1
    },
    {
      "id": "spk_1",
      "label": null,
      "total_speech_time": 2.3,
      "num_segments": 1
    }
  ],
  "turns": [
    {
      "id": "turn_0",
      "speaker_id": "spk_0",
      "start": 0.0,
      "end": 2.5,
      "segment_ids": [0],
      "text": "Hello everyone."
    },
    {
      "id": "turn_1",
      "speaker_id": "spk_1",
      "start": 2.7,
      "end": 5.0,
      "segment_ids": [1],
      "text": "Thanks for joining."
    }
  ]
}
```

**Key changes:**
- `segment.speaker` populated with `{id, confidence}` (e.g. `{"id": "spk_0", "confidence": 0.92}`)
- `speakers[]` array with per-speaker aggregates
- `turns[]` array grouping segments by speaker

**Backward compatibility:**
- Schema version remains `2` (adding optional fields)
- v1.0 consumers ignore `speakers` and `turns` (graceful degradation)
- v1.0 transcripts load into v1.1+ (null speakers/turns)

---

## Implementation Plan (v1.1)

### Phase 1: Skeleton API ✅ Completed

**Completed:**
- [x] `transcription/diarization.py` with `Diarizer` class
- [x] `transcription/turns.py` with `build_turns()` function
- [x] `--enable-diarization` CLI flag (shows experimental warning)
- [x] BDD scenarios for nullable speaker fields
- [x] Schema updated with `speakers` and `turns` fields

### Phase 2: pyannote Integration ✅ Completed

**Completed:**
1. [x] pyannote.audio dependency added (optional extra: `diarization`)
2. [x] `Diarizer.run()` implemented
   - Lazy model loading with GPU/CPU device selection
   - Runs diarization on 16kHz mono WAV
   - Converts pyannote output to `List[SpeakerTurn]`
   - Handles min/max speaker constraints
3. [x] `assign_speakers_to_segments()` implemented
   - Overlap-based assignment with 0.3 threshold
   - Builds `SpeakerInfo` aggregates
   - Handles low-confidence cases (speaker = null)
4. [x] Wired into `transcribe_directory()` in `api.py`
   - Runs after ASR completes when diarization enabled
   - Assigns speakers to segments
   - Updates transcript with speakers and turns
5. [x] Tested on synthetic 2-speaker audio
   - `tests/fixtures/synthetic_2speaker.wav` generated
   - 14 assignment tests + 28 turn tests passing

### Phase 3: Turn Building ✅ Completed

**Completed:**
1. [x] `build_turns()` implemented
   - Groups contiguous segments by speaker
   - Handles segments with no speaker attribution
   - Populates basic turn metadata (id, speaker_id, start, end, segment_ids, text)
2. [x] Wired into pipeline after speaker assignment
3. [x] Tested on synthetic multi-turn conversation

### Phase 4: Real-World Validation (Future: v1.2+)

**Tasks:**
1. Acquire AMI Meeting Corpus subset (5-10 excerpts, 30-60s each)
2. Run diarization benchmark
3. Measure DER, speaker count accuracy, segment attribution F1
4. Document failure modes (overlaps, noise, etc.)
5. Tune overlap threshold if needed

---

## Test fixtures

The WAV in `tests/fixtures/synthetic_2speaker.wav` contains a sequence of
tones. It has no reference speech. The resume test pairs it with four known
segments and checks the two resulting groups. The ASR scenarios instead use
silence and `benchmarks/data/diarization/meeting_dual_voice.wav`, a generated
meeting. Check the [testing strategy](TESTING_STRATEGY.md#layer-2-speaker-diarization-v11)
for the distinction between assignment tests and model evaluation.

## Configuration

```python
from transcription import TranscriptionConfig

config = TranscriptionConfig(
    enable_diarization=True,
    diarization_device="cpu",
    min_speakers=2,
    max_speakers=4,
    overlap_threshold=0.3,
)
```

### CLI Usage

```bash
# Transcribe with diarization (v1.1 experimental)
uv run slower-whisper transcribe --enable-diarization

# Transcribe with speaker count hint
uv run slower-whisper transcribe \
  --enable-diarization \
  --min-speakers 2 \
  --max-speakers 4

# Diarization on a CUDA device
uv run slower-whisper transcribe \
  --enable-diarization \
  --diarization-device cuda
```

---

## Batch resume and errors

The batch command reads existing JSON from `whisper_json/`. It normally
reuses successful speaker labels. Before processing another recording
with the same filename or changing model settings, check your output
directory. Use a separate project to keep both results. The option
`--no-skip-existing-json` reruns transcription and can replace existing files.

`meta.diarization.status` records whether diarization was disabled, skipped,
successful (`ok`) or failed (`error`). Check the backend and error type as
well as the status. A successful run can have no assignments. When assignment
fails, prior segment labels, speakers and turns are restored. A failed
attempt to replace a saved simulation is a batch file error so the previous
file can be retried.

## Future Enhancements (v1.2+)

**v1.2: Speaker Analytics**
- Turn-level metadata (questions, interruptions, pauses, disfluency)
- Per-speaker sentiment/emotion aggregation
- `speaker_stats[]` with interaction patterns

**v1.8: Word-Level Alignment** (Implemented)
- Word-level timestamps with `--word-timestamps` flag
- Word-level speaker alignment via `assign_speakers_to_words()` function
- Segment speaker derived from dominant word-level speaker

**v1.9+: Advanced Diarization**
- Overlapping speech detection and handling
- Speaker embedding extraction for re-identification

**v2.0: Speaker Identification**
- Optional speaker identification (not just diarization)
- User-provided speaker embeddings or voice samples
- "Speaker A is John" vs "SPEAKER_00 is John"

---

## Reproduce an assignment issue

Include the package version, input format, device, backend, status and a
small synthetic example in a [bug report](https://github.com/EffortlessMetrics/slower-whisper/issues).
Keep access tokens, private recordings, speaker profiles and transcripts
out of the report.

---

**Document History:**
- 2026-02-17: Add CI coverage section (diarization nightly, stub regression check)
- 2025-11-17: Initial speaker diarization design (v1.1 skeleton)
