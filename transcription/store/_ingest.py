"""Insert one transcript, its derived rows and the matching import receipt."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from .types import DuplicateError, IngestError, IngestOptions, IngestResult


def read_document(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise IngestError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise IngestError(f"Expected a transcript with a segments array in {path}")
    return data


def _speaker(segment: dict[str, Any]) -> tuple[str | None, float | None]:
    speaker = segment.get("speaker")
    if isinstance(speaker, dict):
        return speaker.get("id"), speaker.get("confidence")
    return speaker, None


def _validate_times(item: dict[str, Any], location: str) -> float:
    """SQLite numeric columns can store text. Check supplied times before replacing rows."""
    start, end = item.get("start", 0.0), item.get("end", 0.0)
    for value in (start, end):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise IngestError(f"Expected finite, nonnegative timestamps on {location}")
    if end < start:
        raise IngestError(f"End precedes start on {location}")
    return float(end)


def _segment_stats(segments: list[dict[str, Any]]) -> tuple[int, float, set[str]]:
    """Validate and measure in a single pass. Legacy text-only segments use their position."""
    word_count = 0
    duration = 0.0
    speakers: set[str] = set()
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            raise IngestError("Expected text on every transcript segment")
        segment_id = segment.get("id", index)
        if isinstance(segment_id, bool) or not isinstance(segment_id, int) or segment_id < 0:
            raise IngestError(f"Expected a nonnegative integer ID on segment {index}")
        duration = max(duration, _validate_times(segment, f"segment {index}"))
        words = segment.get("words")
        if words is not None and not isinstance(words, list):
            raise IngestError(f"Expected a word list on segment {index}")
        if words:
            for position, word in enumerate(words):
                if not isinstance(word, dict) or not isinstance(word.get("word"), str):
                    raise IngestError(f"Expected word text on segment {index}")
                _validate_times(word, f"segment {index}, word {position}")
            word_count += len(words)
        else:
            word_count += len(segment["text"].split())
        if speaker := _speaker(segment)[0]:
            speakers.add(speaker)
    return word_count, duration, speakers


def _segments(
    cursor: sqlite3.Cursor,
    transcript_id: str,
    segments: list[dict[str, Any]],
    options: IngestOptions,
) -> None:
    for index, segment in enumerate(segments):
        speaker_id, confidence = _speaker(segment)
        state = segment.get("audio_state")
        cursor.execute(
            """
            INSERT INTO segments (
                transcript_id, segment_index, start_time, end_time,
                text, speaker_id, speaker_confidence, tone, audio_state_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transcript_id,
                segment.get("id", index),
                segment.get("start", 0.0),
                segment.get("end", 0.0),
                segment["text"],
                speaker_id,
                confidence,
                segment.get("tone"),
                json.dumps(state) if state and options.store_audio_state else None,
            ),
        )
        if options.store_words and segment.get("words"):
            segment_id = cursor.lastrowid
            cursor.executemany(
                """
                INSERT INTO words (
                    segment_id, word_index, word, start_time, end_time, probability, speaker_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        segment_id,
                        position,
                        word.get("word", ""),
                        word.get("start", 0.0),
                        word.get("end", 0.0),
                        word.get("probability"),
                        word.get("speaker"),
                    )
                    for position, word in enumerate(segment["words"])
                ),
            )


def _details(
    cursor: sqlite3.Cursor,
    transcript_id: str,
    data: dict[str, Any],
    tags: list[str] | None,
    options: IngestOptions,
) -> int:
    for speaker in data.get("speakers") or []:
        cursor.execute(
            """
            INSERT INTO speakers (
                transcript_id, speaker_id, label, total_speech_time, num_segments
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                transcript_id,
                speaker.get("id", ""),
                speaker.get("label"),
                speaker.get("total_speech_time"),
                speaker.get("num_segments"),
            ),
        )

    for index, turn in enumerate(data.get("turns") or []):
        cursor.execute(
            """
            INSERT INTO turns (
                transcript_id, turn_id, speaker_id, start_time, end_time,
                text, segment_ids_json, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transcript_id,
                turn.get("id", f"turn_{index}"),
                turn.get("speaker_id", turn.get("speaker", "")),
                turn.get("start", 0.0),
                turn.get("end", 0.0),
                turn.get("text", ""),
                json.dumps(turn.get("segment_ids") or []),
                json.dumps(turn.get("metadata") or {}),
            ),
        )

    labels = list(dict.fromkeys(tag.strip() for tag in tags or [] if tag.strip()))
    if labels:
        cursor.execute(
            """
            INSERT INTO annotations (transcript_id, annotation_type, normalized_json)
            VALUES (?, 'store.tags', ?)
            """,
            (transcript_id, json.dumps(labels)),
        )

    if not options.extract_annotations:
        return 0
    semantic = (data.get("annotations") or {}).get("semantic") or {}
    actions = semantic.get("actions") or []
    for action in actions:
        cursor.execute(
            """
            INSERT INTO action_items (
                transcript_id, text, assignee, due, priority, confidence, segment_ids_json, pattern
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                transcript_id,
                action.get("text", ""),
                action.get("assignee") or action.get("speaker_id"),
                action.get("due"),
                action.get("priority"),
                action.get("confidence", 1.0),
                json.dumps(action.get("segment_ids") or []),
                action.get("pattern"),
            ),
        )
    return len(actions)


def _clear_details(cursor: sqlite3.Cursor, transcript_id: str) -> None:
    # Keep the parent row so historical receipts and stream events stay linked.
    # SQLite cascades words and maintains both full-text indexes through triggers.
    cursor.execute("DELETE FROM segments WHERE transcript_id = ?", (transcript_id,))
    cursor.execute("DELETE FROM speakers WHERE transcript_id = ?", (transcript_id,))
    cursor.execute("DELETE FROM turns WHERE transcript_id = ?", (transcript_id,))
    cursor.execute("DELETE FROM annotations WHERE transcript_id = ?", (transcript_id,))
    cursor.execute("DELETE FROM action_items WHERE transcript_id = ?", (transcript_id,))


def insert_document(
    cursor: sqlite3.Cursor,
    data: dict[str, Any],
    source: str,
    options: IngestOptions,
    start_ns: int,
    *,
    replace: bool = False,
    tags: list[str] | None = None,
) -> IngestResult:
    """Run within a single write transaction, including the duplicate decision."""
    file_name = data.get("file") or data.get("file_name") or source
    if not isinstance(file_name, str):
        raise IngestError("Expected a transcript file name")
    transcript_id = (
        str(uuid.uuid4())
        if options.generate_transcript_id
        else hashlib.sha256(file_name.encode()).hexdigest()[:16]
    )
    exists = cursor.execute(
        "SELECT 1 FROM transcripts WHERE transcript_id = ?", (transcript_id,)
    ).fetchone()
    if exists and not replace and not options.skip_duplicates:
        raise DuplicateError(transcript_id)

    result = IngestResult(
        transcript_id=transcript_id,
        status="skipped" if exists and not replace else "success",
        receipt_id=str(uuid.uuid4()),
    )
    if result.status == "success":
        segments = data["segments"]
        result.segment_count = len(segments)
        result.word_count, duration, speakers = _segment_stats(segments)
        for speaker in data.get("speakers") or []:
            if speaker.get("id"):
                speakers.add(speaker["id"])
        result.speaker_count = len(speakers)
        if exists:
            _clear_details(cursor, transcript_id)
        cursor.execute(
            """
            INSERT INTO transcripts (
                transcript_id, file_name, language, duration_seconds,
                word_count, segment_count, speaker_count, meta_json,
                annotations_json, source_path, source_schema_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(transcript_id) DO UPDATE SET
                file_name = excluded.file_name, language = excluded.language,
                duration_seconds = excluded.duration_seconds, word_count = excluded.word_count,
                segment_count = excluded.segment_count, speaker_count = excluded.speaker_count,
                meta_json = excluded.meta_json, annotations_json = excluded.annotations_json,
                source_path = excluded.source_path,
                source_schema_version = excluded.source_schema_version,
                ingested_at = datetime('now')
            """,
            (
                transcript_id,
                file_name,
                data.get("language", ""),
                duration,
                result.word_count,
                result.segment_count,
                result.speaker_count,
                json.dumps(data["meta"]) if data.get("meta") else None,
                json.dumps(data["annotations"]) if data.get("annotations") else None,
                options.source_path,
                data.get("schema_version", 1),
            ),
        )
        _segments(cursor, transcript_id, segments, options)
        result.action_item_count = _details(cursor, transcript_id, data, tags, options)

    result.duration_ms = (time.perf_counter_ns() - start_ns) // 1_000_000
    cursor.execute(
        """
        INSERT INTO receipts (
            receipt_id, transcript_id, operation, status, source,
            options_json, result_json, duration_ms
        ) VALUES (?, ?, 'ingest', ?, ?, ?, ?, ?)
        """,
        (
            result.receipt_id,
            transcript_id,
            result.status,
            source,
            json.dumps(
                {
                    "skip_duplicates": options.skip_duplicates,
                    "replace": replace,
                    "store_words": options.store_words,
                    "store_audio_state": options.store_audio_state,
                    "extract_annotations": options.extract_annotations,
                }
            ),
            json.dumps(
                {
                    "segment_count": result.segment_count,
                    "word_count": result.word_count,
                    "speaker_count": result.speaker_count,
                    "action_item_count": result.action_item_count,
                }
            ),
            result.duration_ms,
        ),
    )
    return result
