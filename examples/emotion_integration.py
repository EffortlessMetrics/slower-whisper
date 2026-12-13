"""Enrich a saved transcript and inspect the model outputs without printing speech."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean

from transcription import (
    EnrichmentConfig,
    EnrichmentError,
    enrich_transcript,
    load_transcript,
    save_transcript,
)
from transcription._file_io import require_distinct_output
from transcription.exceptions import SlowerWhisperError


def load_audio_segment(audio_file: Path, start: float, end: float) -> tuple:
    """Read one interval in seconds, averaging stereo channels for this helper."""
    import soundfile as sf

    if not 0 <= start < end < float("inf"):
        raise ValueError("Expected an increasing interval in seconds")
    with sf.SoundFile(audio_file) as audio:
        rate = audio.samplerate
        first = min(int(start * rate), audio.frames)
        audio.seek(first)
        frames = audio.read(int(end * rate) - first, dtype="float32", always_2d=True)
    return frames.mean(axis=1), rate


def enrich_transcript_with_emotions(
    json_file: Path, audio_file: Path, output_file: Path | None = None
) -> Path:
    """Write a separate schema-v2 file only after both models succeed on every segment."""
    target = output_file or json_file.with_stem(json_file.stem + "_enriched")
    for source in (json_file, audio_file):
        require_distinct_output(source, target)
    transcript = load_transcript(json_file)
    if not transcript.segments:
        raise EnrichmentError("No segments to analyze")
    config = EnrichmentConfig(
        device="cpu",
        skip_existing=False,
        enable_prosody=False,
        enable_emotion=True,
        enable_categorical_emotion=True,
    )
    result = enrich_transcript(transcript, audio_file, config)
    for segment in result.segments:
        state = segment.audio_state or {}
        status = state.get("extraction_status", {})
        if any(
            status.get(key) != "success" for key in ("emotion_dimensional", "emotion_categorical")
        ):
            raise EnrichmentError(
                f"Segment {segment.id} lacks complete emotion measurements. "
                "Check the emotion extra, both models and the WAV file."
            )
    save_transcript(result, target)
    return target


def _fields(value: object) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Expected an object in the saved audio measurements")
    return value


def analyze_transcript_emotions(json_file: Path) -> None:
    """Count measured labels and average each available dimension independently."""
    document = json.loads(json_file.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or not isinstance(document.get("segments"), list):
        raise ValueError("Expected a transcript with a segments array")

    counts: Counter[str] = Counter()
    dimensions: dict[str, list[float]] = {"valence": [], "arousal": [], "dominance": []}
    legacy = False
    for segment in document["segments"]:
        if not isinstance(segment, dict):
            raise ValueError("Expected a transcript segment")
        state = _fields(segment.get("audio_state"))
        # The earlier example put a separate emotion object on each segment.
        if "emotion" not in state and segment.get("emotion"):
            state = {"emotion": segment["emotion"]}
            legacy = True
        emotion = _fields(state.get("emotion"))
        status = _fields(state.get("extraction_status"))
        category = _fields(emotion.get("categorical")).get("primary")
        if (
            isinstance(category, str)
            and category.strip()
            and status.get("emotion_categorical", "success") == "success"
        ):
            counts[category] += 1
        if status.get("emotion_dimensional", "success") != "success":
            continue
        scores = _fields(emotion.get("dimensional")) or emotion
        for name, values in dimensions.items():
            score = _fields(scores.get(name)).get("score")
            if type(score) in (float, int) and 0 <= score <= 1:
                values.append(score)

    if not counts and not any(dimensions.values()):
        raise ValueError("No emotion measurements found")
    if legacy:
        print("This legacy example file has no model status. Verify the original run.")
    print(f"Segments: {len(document['segments'])}")
    classified = counts.total()
    for label, count in counts.most_common():
        print(f"{label}: {count}/{classified} classified segments")
    for name, values in dimensions.items():
        if values:
            print(f"Mean {name}: {fmean(values):.3f} ({len(values)} segments)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    enrich = commands.add_parser("enrich", help="Write a separate copy with emotion scores")
    enrich.add_argument("transcript", type=Path)
    enrich.add_argument("audio", type=Path)
    enrich.add_argument("--output", type=Path, help="Default is <stem>_enriched.json")
    analyze = commands.add_parser("analyze", help="Summarize a saved transcript")
    analyze.add_argument("transcript", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "enrich":
            print(enrich_transcript_with_emotions(args.transcript, args.audio, args.output))
        else:
            analyze_transcript_emotions(args.transcript)
    except (OSError, ValueError, SlowerWhisperError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
