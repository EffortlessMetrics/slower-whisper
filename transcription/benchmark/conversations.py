"""Load and validate a matched pair of semantic fixtures without requiring audio."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..benchmarks import EvalSample
from .manifests import schema_validator

if TYPE_CHECKING:
    from ..models import Transcript


@dataclass(frozen=True)
class Conversation:
    transcript: Transcript
    gold: dict[str, Any]
    transcript_digest: str
    gold_digest: str


def _document(folder: Path, row: dict[str, Any], role: str) -> tuple[dict[str, Any], str]:
    """Score the exact bytes that were hashed, including all segment boundaries."""
    path = folder / row[role]
    if path.name != f"{row['id']}.json":
        raise ValueError(f"Mismatched {role} for {row['id']}")
    source = path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != row.get(f"{role}_sha256"):
        raise ValueError(f"SHA-256 mismatch for {role} of {row['id']}")
    data = json.loads(source)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid {role} for {row['id']}")
    return data, digest


def read_conversation(folder: Path, row: dict[str, Any]) -> EvalSample:
    """Require references to the selected meeting and existing, unique segments."""
    import jsonschema

    from ..writers import transcript_from_dict

    key = row["id"]
    data, transcript_digest = _document(folder, row, "transcript")
    gold, gold_digest = _document(folder, row, "gold")
    schema = folder.parents[2] / "gold/semantic/schema.json"
    try:
        schema_validator(schema.read_text(encoding="utf-8")).validate(gold)
    except (jsonschema.SchemaError, jsonschema.ValidationError) as error:
        raise ValueError(f"Invalid semantic labels for {key}") from error
    if gold["meeting_id"] != key or not (gold.get("summary") or "").strip():
        raise ValueError(f"Missing or mismatched reference for {key}")

    transcript = transcript_from_dict(data)
    segments = transcript.segments
    ids = {segment.id for segment in segments}
    if (
        len(ids) != len(segments)
        or not segments
        or any(
            type(s.id) is not int or not isinstance(s.text, str) or not s.text.strip()
            for s in segments
        )
    ):
        raise ValueError(f"Invalid transcript segments for {key}")
    referenced = {risk["segment_id"] for risk in gold["risks"]}
    for label in gold["topics"] + gold["actions"]:
        referenced.update(label.get("segment_ids", []))
    if not referenced.issubset(ids):
        raise ValueError(f"Unknown segment in semantic labels for {key}")
    return EvalSample(
        dataset="semantic-smoke",
        id=key,
        audio_path=None,
        reference_transcript="\n".join(s.text for s in segments),
        reference_summary=gold["summary"],
        conversation=Conversation(transcript, gold, transcript_digest, gold_digest),
    )
