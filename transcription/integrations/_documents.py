"""Shared passage selection and metadata for the document readers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .. import writers
from .._segment_ids import validate_segment_ids
from ..chunking import ChunkingConfig, build_chunks
from ..exceptions import ConfigurationError, TranscriptionError
from ..models import Chunk, Transcript
from ..validation import load_json


def _read_recording(path: Path) -> Transcript:
    try:
        data = load_json(path)
    except ConfigurationError as exc:
        raise TranscriptionError(str(exc)) from exc

    # Check the wire format before Chunk.from_dict copies each field with
    # list(). Otherwise both "" and {} become valid-looking empty citations.
    chunks = data.get("chunks") if isinstance(data, dict) else None
    if chunks is not None:
        if not isinstance(chunks, list):
            raise ValueError("Expected chunks to be an array or null")
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                continue  # Non-objects pass through unchanged and fail in _passages.
            for field in ("segment_ids", "turn_ids", "speaker_ids"):
                if field in chunk and not isinstance(chunk[field], list):
                    raise ValueError(f"Expected chunks[{index}].{field} to be an array")

    try:
        return writers.transcript_from_dict(data)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise TranscriptionError(f"Failed to load transcript from {path.name}: {exc}") from exc


def _passages(transcript: Transcript, config: ChunkingConfig | None) -> Iterator[tuple[Chunk, str]]:
    if not transcript.chunks:
        for chunk in build_chunks(transcript, config or ChunkingConfig()):
            yield chunk, chunk.text
        return

    # Resolve saved citations by ID in the order supplied. Position and ID
    # can differ after editing. Validate links even when text is present.
    validate_segment_ids(segment.id for segment in transcript.segments)
    by_id = {hex(segment.id): segment.text for segment in transcript.segments}
    for index, saved in enumerate(transcript.chunks):
        if not isinstance(saved, Chunk):
            raise ValueError(f"Expected a chunk object at index {index}")
        parts: list[str] = []
        for position, key in enumerate(saved.segment_ids):
            if type(key) is not int or (text := by_id.get(hex(key))) is None:
                raise ValueError(
                    f"Invalid segment reference at chunks[{index}].segment_ids[{position}]"
                )
            if not saved.text and text:
                parts.append(text)
        yield saved, saved.text or " ".join(parts)


def document_parts(
    path: str | Path, config: ChunkingConfig | None
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Read one recording at a time and preserve the public metadata aliases."""
    source = Path(path)
    paths = sorted(source.glob("*.json")) if source.is_dir() else [source]
    for item in paths:
        transcript = _read_recording(item)
        for chunk, text in _passages(transcript, config):
            yield (
                text,
                {
                    "source": transcript.file_name,
                    "source_path": str(item),
                    "chunk_id": chunk.id,
                    "start": chunk.start,
                    "end": chunk.end,
                    "start_time": chunk.start,
                    "end_time": chunk.end,
                    "speakers": chunk.speaker_ids,
                    "speaker_ids": chunk.speaker_ids,
                    "turn_ids": chunk.turn_ids,
                    "segment_ids": chunk.segment_ids,
                    "language": transcript.language,
                },
            )
