"""Read user-staged meeting selections and their per-recording annotations."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".m4a")
MEETING_SPLITS = ("test", "dev", "train", "all")


def ami_root(corpora: Path, *, annotated: bool = False) -> Path:
    """Keep legacy annotated meetings available when the headset corpus is also installed."""
    legacy = corpora / "ami"
    headset = corpora / "diarization" / "ami-headset"
    if annotated or (legacy.is_dir() and not any((headset / "audio").glob("*.wav"))):
        return legacy
    return headset


def read_ami_annotation(path: Path) -> tuple[dict[str, Any], list[str]]:
    """Normalize legacy names in memory. Never discard an ambiguous reference."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("meeting_id", path.stem) != path.stem:
        raise ValueError(f"Invalid recording identity in {path.name}")
    renamed = []
    for name in ("transcript", "summary", "speakers"):
        alias = f"reference_{name}"
        if alias in data:
            if name in data and data[name] != data[alias]:
                raise ValueError(f"Conflicting {name} fields in {path.name}")
            data[name] = data.pop(alias)
            renamed.append(f"{alias} → {name}")
    for field in ("transcript", "summary"):
        if data.get(field) is not None and not isinstance(data[field], str):
            raise ValueError(f"Expected text for {field} in {path.name}")
    if not isinstance(data.get("metadata", {}), dict):
        raise ValueError(f"Invalid metadata in {path.name}")
    return data, renamed


def _recording_id(name: str) -> str:
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"Invalid recording identifier {name!r}")
    if Path(name).suffix.lower() in AUDIO_SUFFIXES:
        name = Path(name).stem
    return name.removesuffix(".Mix-Headset")


def recordings(
    root: Path, split: str, limit: int | None, *, suffixes: tuple[str, ...] = (".wav",)
) -> Iterator[tuple[str, Path]]:
    """Respect split order, refuse ambiguous matches and never substitute another split."""
    directory = root / "audio"
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing audio directory at {directory}")
    if split not in MEETING_SPLITS:
        raise ValueError(f"Unknown split {split!r}")
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")

    files: dict[str, list[Path]] = {}
    for path in directory.iterdir():
        if path.suffix.lower() in suffixes and path.is_file():
            key = _recording_id(path.name)
            files.setdefault(key, []).append(path)

    split_dir = root / "splits"
    split_file = split_dir / f"{split}.txt"
    if split_file.is_file():
        entries = split_file.read_text(encoding="utf-8").splitlines()
        selected = [(_recording_id(row.strip()), row.strip()) for row in entries if row.strip()]
    elif split == "all" or (split == "test" and not any(split_dir.glob("*.txt"))):
        # A legacy directory with no split files represents one local test selection.
        selected = [(key, "") for key in sorted(files)]
    else:
        raise FileNotFoundError(f"No selection for split {split!r} at {split_file}")
    if not selected or len({key for key, _ in selected}) != len(selected):
        raise ValueError(f"Empty or duplicate recording selection at {root} ({split})")
    for key, entry in selected[:limit]:
        options = files.get(key, [])
        if Path(entry).suffix.lower() in AUDIO_SUFFIXES:
            options = [path for path in options if path.name == entry]
        if not options:
            raise FileNotFoundError(f"Missing audio for {key} in {directory}")
        if len(options) > 1:
            raise ValueError(f"Ambiguous audio for {key} in {directory}")
        yield key, options[0]


def _speaker_turns(turns: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Also accept the speaker-grouped segments used by older AMI evaluations."""
    for row in turns:
        if "segments" in row:
            for segment in row["segments"]:
                yield {**segment, "speaker_id": row["id"]}
        else:
            yield row


def validate_turns(turns: Iterable[dict[str, Any]], recording: str) -> list[dict[str, Any]]:
    validated = []
    for turn in _speaker_turns(turns):
        start, end = float(turn["start"]), float(turn["end"])
        speaker = turn["speaker_id"]
        if (
            not 0 <= start < end
            or not math.isfinite(end)
            or not isinstance(speaker, str)
            or not speaker.strip()
        ):
            raise ValueError(f"Invalid speaker turn in {recording}")
        validated.append({"speaker_id": speaker, "start": start, "end": end})
    if not validated:
        raise ValueError(f"No speaker turns for {recording}")
    return validated


def speaker_annotation(turns: Iterable[tuple[float, float, str]]) -> Any:
    """Keep simultaneous speakers on distinct tracks when segment boundaries coincide."""
    from pyannote.core import Annotation, Segment

    annotation = Annotation()
    for start, end, speaker in turns:
        annotation[Segment(start, end), speaker] = speaker
    return annotation


def diarization_runtime(diarizer: Any) -> dict[str, str]:
    """Describe only a loaded pipeline, keeping stub and real runs distinct."""
    if getattr(diarizer, "_pipeline_is_stub", False):
        return {"backend": "stub"}
    pipeline = getattr(diarizer, "_pipeline", None)
    if pipeline is None:
        return {}
    runtime = {
        "backend": "pyannote.audio",
        "model": os.environ.get(
            "SLOWER_WHISPER_PYANNOTE_MODEL", "pyannote/speaker-diarization-3.1"
        ),
    }
    device = getattr(pipeline, "device", None)
    if device is not None:
        runtime["device"] = str(device)
    return runtime


def read_rttm(path: Path, recording: str) -> list[dict[str, Any]]:
    """A broken reference must not silently become a shorter conversation."""
    turns = []
    with path.open(encoding="utf-8") as stream:
        for number, row in enumerate(stream, 1):
            parts = row.split()
            if not parts or parts[0].startswith(("#", ";;")) or parts[0] == "SPKR-INFO":
                continue
            if len(parts) < 8 or parts[0] != "SPEAKER" or _recording_id(parts[1]) != recording:
                raise ValueError(f"Invalid speaker reference at {path.name} line {number}")
            start = float(parts[3])
            turns.append({"speaker_id": parts[7], "start": start, "end": start + float(parts[4])})
    return validate_turns(turns, recording)


_EMOTION_LABELS = {
    "ang": "angry",
    "hap": "happy",
    "sad": "sad",
    "neu": "neutral",
    "exc": "excited",
    "fru": "frustrated",
    "fea": "fearful",
    "sur": "surprised",
    "dis": "disgusted",
    "oth": "other",
}


DIMENSIONS = ("valence", "arousal", "dominance")


@dataclass(frozen=True)
class EmotionReference:
    label: str
    ratings: dict[str, float] | None


def parse_iemocap_dimensional(annotation_line: str) -> dict[str, float] | None:
    """Convert a valid 1–5 VAD triple into scores on the unit interval."""
    parts = annotation_line.strip().split("\t")
    if len(parts) < 4 or not parts[3].startswith("[") or not parts[3].endswith("]"):
        return None
    try:
        values = [float(item) for item in parts[3][1:-1].split(",")]
    except ValueError:
        return None
    if len(values) != 3 or any(not 1 <= value <= 5 for value in values):
        return None
    return {name: (v - 1) / 4 for name, v in zip(DIMENSIONS, values, strict=True)}


def dialogue_references(path: Path) -> dict[str, EmotionReference]:
    """Index the consensus rows of one IEMOCAP dialogue by exact clip ID."""
    labels: dict[str, EmotionReference] = {}
    if not path.is_file():
        return labels
    with path.open(encoding="utf-8") as stream:
        for row in stream:
            parts = row.strip().split("\t")
            if len(parts) < 3 or not parts[0].startswith("["):
                continue
            clip, code = parts[1].strip(), parts[2].strip()
            if clip in labels:
                raise ValueError(f"Ambiguous reference for {clip}")
            if code:
                labels[clip] = EmotionReference(
                    _EMOTION_LABELS.get(code, code), parse_iemocap_dimensional(row)
                )
    return labels
