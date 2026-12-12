"""Normalize transcript segments or turns one row at a time for file writers."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, NamedTuple

from .models import Transcript
from .speaker_id import get_speaker_label_or_id
from .turn_helpers import turn_to_dict


class ExportRow(NamedTuple):
    id: Any
    start: float
    end: float
    speaker: str
    text: str


def iter_rows(
    transcript: Transcript, unit: str = "segments", *, strip_text: bool = True
) -> Iterator[ExportRow]:
    """Fall back to segments when a transcript has no speaker turns."""
    if unit == "turns" and transcript.turns:
        for index, turn in enumerate(transcript.turns):
            try:
                data = turn_to_dict(turn)
            except TypeError:
                # Preserve the original fallback for unknown turn types.
                data = {"id": str(index)}
            text = str(data.get("text", ""))
            yield ExportRow(
                data.get("id", f"turn_{index}"),
                float(data.get("start", 0.0)),
                float(data.get("end", 0.0)),
                get_speaker_label_or_id(data.get("speaker_id")),
                text.strip() if strip_text else text,
            )
        return

    for index, segment in enumerate(transcript.segments):
        text = str(getattr(segment, "text", ""))
        yield ExportRow(
            getattr(segment, "id", index),
            float(getattr(segment, "start", 0.0)),
            float(getattr(segment, "end", 0.0)),
            get_speaker_label_or_id(getattr(segment, "speaker", None)),
            text.strip() if strip_text else text,
        )
