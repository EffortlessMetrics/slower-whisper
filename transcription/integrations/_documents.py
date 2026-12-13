"""Shared passage selection and metadata for the document readers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .._segment_ids import validate_segment_ids
from ..chunking import ChunkingConfig, build_chunks
from ..models import Chunk, Transcript
from ..transcript_io import load_transcript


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
        transcript = load_transcript(item)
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
