"""Resolve workflow input from either an explicit report folder or the CLI project."""

from pathlib import Path
from typing import Any

from transcription import Segment, Transcript, load_transcript

PREREQUISITES = """From the project root, put the recording under raw_audio/ and run
  slower-whisper transcribe --root . --model base --device cpu
  slower-whisper enrich --root . --device cpu --enable-prosody --no-enable-emotion
Install the enrich-prosody extra for the second step. Emotion scores are optional.
Rerun the workflow with --audio raw_audio/<recording> after processing."""


def read_workflow_transcript(audio: Path, output_dir: Path) -> Transcript:
    """Prefer an explicit transcript, then the directory produced by transcription."""
    name = f"{audio.stem}.json"
    for directory in (output_dir, Path("whisper_json")):
        candidate = directory / name
        if candidate.is_file():
            return load_transcript(candidate)
    raise FileNotFoundError(f"Missing {name} in {output_dir} or whisper_json/.\n{PREREQUISITES}")


def feature_groups(segment: Segment) -> dict[str, Any]:
    """Read nested v2 audio features or older flat groups without inventing observations."""
    state = segment.audio_state or {}
    prosody = state.get("prosody") or state
    groups = {k: prosody[k] for k in ("pitch", "energy", "rate", "pauses") if prosody.get(k)}
    emotion = state.get("emotion") or {}
    dimensions = emotion.get("dimensional") or emotion
    scores = {k: dimensions[k] for k in ("arousal", "valence") if dimensions.get(k)}
    features = {}
    if scores:
        features["dimensional"] = scores
    if emotion.get("categorical"):
        features["categorical"] = emotion["categorical"]
    if features:
        groups["emotion"] = features
    return groups


def transcript_extent(transcript: Transcript) -> float:
    """Return the latest segment end even for overlapping segments or silence."""
    return max((segment.end for segment in transcript.segments), default=0.0)
