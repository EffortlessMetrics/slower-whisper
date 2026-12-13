"""Keep v1 passage identities and evidence links intact during conversion."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any

from .exceptions import SchemaMigrationError


def _records(items: object) -> Iterator[dict[str, Any]]:
    if isinstance(items, list):
        yield from (item for item in items if isinstance(item, dict))


def _references(data: dict[str, Any]) -> Iterator[tuple[str, object]]:
    """Visit only known links. Extension data can use unrelated numbering."""
    annotations = data.get("annotations")
    if not isinstance(annotations, dict):
        annotations = {}
    semantic = annotations.get("semantic")
    if not isinstance(semantic, dict):
        semantic = {}
    for field, items in (
        ("turns", data.get("turns")),
        ("chunks", data.get("chunks")),
        ("actions", semantic.get("actions")),
    ):
        for item in _records(items):
            if "segment_ids" in item:
                ids = item["segment_ids"]
                if not isinstance(ids, list):
                    raise SchemaMigrationError("v1", "v2", f"Expected a reference list in {field}")
                for key in ids:
                    yield field, key
    for match in _records(semantic.get("matches")):
        if "segment_id" in match:
            yield "matches", match["segment_id"]
    identities = annotations.get("speaker_identity")
    if isinstance(identities, dict):
        for speaker in identities.values():
            evidence = speaker.get("evidence") if isinstance(speaker, dict) else None
            if isinstance(evidence, dict) and "segment_id" in evidence:
                yield "speaker_identity", evidence["segment_id"]


def migrate_segments(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Keep store-compatible keys and replace only unreferenced collisions."""
    segments = data.get("segments", [])
    if not isinstance(segments, list):
        raise SchemaMigrationError("v1", "v2", "Expected a list of segments")
    explicit: set[int] = set()
    for index, row in enumerate(segments):
        if not isinstance(row, dict):
            raise SchemaMigrationError("v1", "v2", f"Expected an object at segment {index}")
        if "id" in row:
            key = row["id"]
            if type(key) is not int or key < 0 or key in explicit:
                raise SchemaMigrationError(
                    "v1", "v2", f"Invalid or duplicate ID at segment {index}"
                )
            explicit.add(key)

    def positional(key: int) -> bool:
        # As in ConversationStore, a missing ID means the zero-based position.
        return 0 <= key < len(segments) and "id" not in segments[key]

    # Check the source before any fresh ID can give a broken link a new target.
    for field, ref in _references(data):
        if type(ref) is not int or ref < 0:
            raise SchemaMigrationError("v1", "v2", f"Invalid segment reference in {field}")
        if ref in explicit and positional(ref):
            raise SchemaMigrationError("v1", "v2", f"Ambiguous segment reference in {field}")
        if ref not in explicit and not positional(ref):
            raise SchemaMigrationError("v1", "v2", f"Missing segment reference in {field}")

    result = []
    next_id = 0
    for index, row in enumerate(segments):
        segment = copy.deepcopy(row)
        if "id" not in segment:
            if index in explicit:
                # The cursor advances only once through the occupied IDs.
                while next_id in explicit or positional(next_id):
                    next_id += 1
                segment["id"] = next_id
                next_id += 1
            else:
                segment["id"] = index
        segment.setdefault("start", 0.0)
        segment.setdefault("end", 0.0)
        segment.setdefault("text", "")
        for field in ("speaker", "tone", "audio_state", "words"):
            segment.setdefault(field, None)
        result.append(segment)
    return result
