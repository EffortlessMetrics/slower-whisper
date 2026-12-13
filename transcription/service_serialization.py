"""Serialization helpers for transcripts and segments."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .models import SCHEMA_VERSION, Transcript
from .writers import _to_dict

if TYPE_CHECKING:
    from fastapi.responses import JSONResponse


def transcript_response(transcript: Transcript, *, include_words: bool) -> JSONResponse:
    """Project and encode the complete result on the caller's worker thread."""
    from fastapi.responses import JSONResponse

    return JSONResponse(content=_transcript_to_dict(transcript, include_words=include_words))


def _word_to_dict(word: Any) -> dict[str, Any]:
    """
    Convert a Word object to a JSON-serializable dictionary.

    Handles both Word dataclass instances and dict representations.
    Uses the canonical Word.to_dict() when available, otherwise
    extracts fields manually for compatibility.

    Args:
        word: Word object (dataclass or dict) to serialize

    Returns:
        Dictionary with word, start, end, probability, and optional speaker
    """
    if hasattr(word, "to_dict"):
        result: dict[str, Any] = word.to_dict()
        return result

    if isinstance(word, dict):
        return word

    out: dict[str, Any] = {}
    for key in ("word", "start", "end", "probability", "speaker"):
        val = getattr(word, key, None)
        if val is not None:
            out[key] = val

    if "word" not in out and hasattr(word, "text"):
        out["word"] = word.text

    return out


def _segment_to_dict(seg: Any, *, include_words: bool) -> dict[str, Any]:
    """
    Convert a Segment object to a JSON-serializable dictionary.

    Args:
        seg: Segment object to serialize
        include_words: If True, include word-level timestamps in output

    Returns:
        Dictionary representation of the segment
    """
    d: dict[str, Any] = {
        "id": seg.id,
        "start": seg.start,
        "end": seg.end,
        "text": seg.text,
        "speaker": seg.speaker,
        "tone": seg.tone,
        "audio_state": seg.audio_state,
    }

    if include_words and getattr(seg, "words", None) is not None:
        d["words"] = [_word_to_dict(w) for w in seg.words]

    return d


def _transcript_to_dict(
    transcript: Transcript,
    *,
    include_words: bool = False,
) -> dict[str, Any]:
    """Convert a transcript to the canonical v2 JSON response shape.

    ``file`` is the schema-authoritative key. ``file_name`` remains as a
    compatibility alias for existing REST clients and must equal ``file``.
    """
    data: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "file": transcript.file_name,
        "file_name": transcript.file_name,
        "language": transcript.language,
        "meta": transcript.meta or {},
        "segments": [
            _segment_to_dict(seg, include_words=include_words) for seg in transcript.segments
        ],
    }

    if transcript.annotations is not None:
        data["annotations"] = transcript.annotations
    if transcript.speakers is not None:
        data["speakers"] = transcript.speakers
    if transcript.turns is not None:
        data["turns"] = [_to_dict(turn) for turn in transcript.turns]
    if transcript.speaker_stats is not None:
        data["speaker_stats"] = [_to_dict(stats) for stats in transcript.speaker_stats]
    if transcript.chunks is not None:
        data["chunks"] = [_to_dict(chunk) for chunk in transcript.chunks]

    return data
