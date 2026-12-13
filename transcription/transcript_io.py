"""
Public transcript I/O wrappers extracted from transcription.api.
"""

from __future__ import annotations

from pathlib import Path

from ._segment_ids import SegmentIdError
from .exceptions import ConfigurationError, TranscriptionError
from .models import Transcript
from .writers import load_transcript_from_json, transcript_from_dict, write_json


def load_transcript(json_path: str | Path, *, strict: bool = False) -> Transcript:
    json_path = Path(json_path)

    if not json_path.exists():
        raise TranscriptionError(
            f"Transcript file not found: {json_path}. "
            f"Ensure the file path is correct and the file exists."
        )

    try:
        if not strict:
            return load_transcript_from_json(json_path)

        from .validation import read_validated_transcript

        data, errors = read_validated_transcript(json_path)
        if errors:
            error_summary = "; ".join(errors[:3])
            if len(errors) > 3:
                error_summary += f" (and {len(errors) - 3} more)"
            raise ConfigurationError(error_summary)
        return transcript_from_dict(data)
    except ConfigurationError as exc:
        raise TranscriptionError(f"Schema validation failed for {json_path.name}: {exc}") from exc
    except Exception as e:
        raise TranscriptionError(
            f"Failed to load transcript from {json_path.name}: {e}. "
            f"The JSON file may be corrupted or have an invalid schema."
        ) from e


def save_transcript(transcript: Transcript, json_path: str | Path) -> None:
    json_path = Path(json_path)

    try:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(transcript, json_path)
    except SegmentIdError as exc:
        raise TranscriptionError(f"Cannot save transcript to {json_path}: {exc}") from exc
    except Exception as e:
        raise TranscriptionError(
            f"Failed to save transcript to {json_path}: {e}. "
            f"Check that you have write permissions and sufficient disk space."
        ) from e
