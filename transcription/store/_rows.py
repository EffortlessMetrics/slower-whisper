"""Map one SQLite row at a time to the two public result shapes."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from datetime import datetime

from ._query import Selection, select
from .types import (
    ConversationEntry,
    DateRangeQuery,
    QueryFilter,
    SegmentHit,
    SemanticQuery,
    SpeakerQuery,
    StoreQuery,
    TextQuery,
    TranscriptQuery,
)


def entry_selection(criteria: QueryFilter, *, recent: bool = False) -> Selection:
    query = StoreQuery(limit=criteria.limit, tags=criteria.tags)
    if criteria.text:
        query.text = TextQuery(criteria.text)
    if criteria.speaker_id:
        query.speakers = SpeakerQuery(speaker_ids=[criteria.speaker_id])
    if criteria.source_file:
        query.transcripts = TranscriptQuery(file_names=[criteria.source_file])
    if criteria.time_range:
        start, end = criteria.time_range.start, criteria.time_range.end
        query.date_range = DateRangeQuery(
            after=start.isoformat() if start else None,
            before=end.isoformat() if end else None,
            include_after=True,
            include_before=True,
        )
    if criteria.topic:
        query.semantic = SemanticQuery(topics=[criteria.topic])
    return select(query, recent=recent)


def entries(
    connection: sqlite3.Connection, selection: Selection, *, unlimited: bool = False
) -> Iterator[ConversationEntry]:
    for row in selection.rows(connection, entries=True, unlimited=unlimited):
        yield ConversationEntry(
            id=f"{row['transcript_id']}:{row['segment_index']}",
            text=row["text"],
            speaker_id=row["speaker_id"],
            start_time=row["start_time"],
            end_time=row["end_time"],
            source_file=row["file_name"],
            ingested_at=datetime.fromisoformat(row["ingested_at"]),
            tags=json.loads(row["tags"] or "[]"),
            topics=list(dict.fromkeys(json.loads(row["topics"] or "[]"))),
        )


def hits(
    connection: sqlite3.Connection,
    selection: Selection,
    *,
    unlimited: bool = False,
    annotations: bool = False,
    words: bool = False,
    audio: bool = True,
) -> Iterator[SegmentHit]:
    for row in selection.rows(
        connection, unlimited=unlimited, annotations=annotations, words=words, audio=audio
    ):
        state = None
        if audio and row["audio_state_json"]:
            try:
                state = json.loads(row["audio_state_json"])
            except json.JSONDecodeError:
                pass
        hit: SegmentHit = {
            "segment_id": row["segment_id"],
            "transcript_id": row["transcript_id"],
            "segment_index": row["segment_index"],
            "start_time": row["start_time"],
            "end_time": row["end_time"],
            "text": row["text"],
            "speaker_id": row["speaker_id"],
            "speaker_confidence": row["speaker_confidence"],
            "file_name": row["file_name"],
            "language": row["language"],
            "rank": row["rank"],
            "snippet": row["snippet"],
            "audio_state": state,
        }
        if annotations and row["annotations_json"]:
            hit["annotations"] = json.loads(row["annotations_json"])
        if words:
            hit["words"] = json.loads(row["words_json"] or "[]")
        yield hit
