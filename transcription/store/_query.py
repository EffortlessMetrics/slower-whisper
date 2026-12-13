"""Compile store filters once for search, entry counts and export cursors."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ._actions import action_filter
from .types import QueryError, SemanticQuery, StoreQuery

_ORDER = {
    "start_time": "s.start_time",
    "end_time": "s.end_time",
    "segment_index": "s.segment_index",
    "speaker_id": "s.speaker_id",
    "speaker_confidence": "s.speaker_confidence",
}

# Semantic labels can apply to a recording. Timed topics cover only the
# segments contained in that interval, just as in the retrieval exporter.
_TOPICS = """
    SELECT CASE topic.type
        WHEN 'object' THEN coalesce(
            json_extract(topic.value, '$.name'), json_extract(topic.value, '$.label')
        )
        WHEN 'text' THEN topic.value
    END AS label
    FROM (
        SELECT type, value FROM json_each(t.annotations_json, '$.topics')
        UNION ALL
        SELECT type, value FROM json_each(t.annotations_json, '$.semantic.topics')
    ) AS topic
    WHERE CASE WHEN topic.type = 'object' THEN
        s.start_time >= coalesce(json_extract(topic.value, '$.start'), s.start_time)
        AND s.end_time <= coalesce(json_extract(topic.value, '$.end'), s.end_time)
    ELSE 1 END
"""
_TAGS = """
    SELECT a.normalized_json FROM annotations a
    WHERE a.transcript_id = t.transcript_id AND a.annotation_type = 'store.tags'
    ORDER BY a.id DESC LIMIT 1
"""
_ENTRY_FIELDS = f"""
    t.ingested_at, ({_TAGS}) AS tags,
    (SELECT json_group_array(label) FROM ({_TOPICS}) WHERE label IS NOT NULL) AS topics
"""
_WORDS = """
    (SELECT json_group_array(json_object(
        'word', word, 'start', start_time, 'end', end_time,
        'probability', probability, 'speaker', speaker_id
    )) FROM (
        SELECT word, start_time, end_time, probability, speaker_id
        FROM words WHERE segment_id = s.id ORDER BY word_index
    )) AS words_json
"""
_HIT_FIELDS = """
    s.id AS segment_id, s.speaker_confidence, t.language
"""
_COMMON = """
    s.transcript_id, s.segment_index, s.start_time, s.end_time, s.text, s.speaker_id, t.file_name
"""


def _bound(value: str) -> str:
    """Ingestion times are UTC. Offset-free inputs follow the SQLite convention."""
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise QueryError(f"Invalid ingestion timestamp: {value}") from exc
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(UTC).replace(tzinfo=None)
    # Match the schema's UTC datetime('now') format. Keeping the indexed
    # column bare also avoids rounding submillisecond bounds to the next day.
    return parsed.isoformat(" ")


def _marks(values: list[str]) -> str:
    return ", ".join("?" for _ in values)


def _semantic(filters: SemanticQuery, clauses: list[str], args: list[Any]) -> None:
    if filters.topics:
        marks = _marks(filters.topics)
        clauses.append(f"EXISTS (SELECT 1 FROM ({_TOPICS}) WHERE label IN ({marks}))")
        args.extend(filters.topics)
    for path, labels in (
        ("$.semantic.risk_tags", filters.risk_tags),
        ("$.semantic.intents", filters.intents),
        ("$.semantic.sentiments", filters.sentiments),
    ):
        if labels:
            clauses.append(
                "EXISTS (SELECT 1 FROM json_each(t.annotations_json, ?) "
                f"WHERE value IN ({_marks(labels)}))"
            )
            args.extend((path, *labels))


@dataclass(frozen=True)
class Selection:
    """Use the same source, predicates and arguments for counts and rows."""

    source: str
    args: tuple[Any, ...]
    order: str
    ranked: bool
    limit: int
    offset: int

    def count(self, connection: sqlite3.Connection) -> int:
        try:
            row = connection.execute("SELECT COUNT(*) " + self.source, self.args).fetchone()
        except sqlite3.Error as exc:
            raise QueryError(f"Count query failed: {exc}") from exc
        return int(row[0])

    def rows(
        self,
        connection: sqlite3.Connection,
        *,
        entries: bool = False,
        unlimited: bool = False,
        annotations: bool = False,
        words: bool = False,
        audio: bool = True,
    ) -> Iterator[sqlite3.Row]:
        fields = _ENTRY_FIELDS if entries else _HIT_FIELDS
        if not entries:
            if audio:
                fields += ", s.audio_state_json"
            if annotations:
                fields += ", t.annotations_json"
            if words:
                fields += ", " + _WORDS
        if self.ranked:
            fields += ", bm25(segments_fts) AS rank"
            if not entries:
                fields += ", snippet(segments_fts, 0, '<mark>', '</mark>', '...', 32) AS snippet"
        elif not entries:
            fields += ", 0 AS rank, s.text AS snippet"
        sql = f"SELECT {_COMMON}, {fields} {self.source} ORDER BY {self.order}"
        params = self.args
        if not unlimited:
            sql += " LIMIT ? OFFSET ?"
            params += (self.limit, self.offset)
        cursor = connection.cursor()
        try:
            yield from cursor.execute(sql, params)
        except sqlite3.Error as exc:
            raise QueryError(f"Search query failed: {exc}") from exc
        finally:
            cursor.close()


def select(query: StoreQuery, *, recent: bool = False) -> Selection:
    if query.limit < 0 or query.offset < 0:
        raise QueryError("Limit and offset must be nonnegative")
    clauses: list[str] = []
    args: list[Any] = []
    ranked = bool(query.text and query.text.text.strip())
    if ranked:
        assert query.text is not None
        source = "FROM segments_fts JOIN segments s ON segments_fts.rowid = s.id"
        clauses.append("segments_fts MATCH ?")
        args.append(query.text.to_fts_query())
        if query.text.case_sensitive:
            text = query.text.text.strip()
            if query.text.match_type == "prefix":
                text = text.removesuffix("*")
            words = text.split() if query.text.match_type in ("any", "all") else [text]
            joiner = " OR " if query.text.match_type == "any" else " AND "
            clauses.append("(" + joiner.join("instr(s.text, ?) > 0" for _ in words) + ")")
            args.extend(words)
        order = "rank"
    else:
        source = "FROM segments s"
        if query.order_by not in _ORDER:
            raise QueryError(f"Invalid order_by column: {query.order_by}")
        order = _ORDER[query.order_by]
    source += " JOIN transcripts t ON s.transcript_id = t.transcript_id"

    if query.transcripts:
        for column, values in (
            ("t.transcript_id", query.transcripts.transcript_ids),
            ("t.file_name", query.transcripts.file_names),
            ("t.language", query.transcripts.languages),
        ):
            if values:
                clauses.append(f"{column} IN ({_marks(values)})")
                args.extend(values)
    if query.date_range:
        dates = query.date_range
        if dates.after:
            op = ">=" if dates.include_after else ">"
            clauses.append(f"t.ingested_at {op} ?")
            args.append(_bound(dates.after))
        if dates.before:
            op = "<=" if dates.include_before else "<"
            clauses.append(f"t.ingested_at {op} ?")
            args.append(_bound(dates.before))
    segment_filters = []
    if query.time_range:
        if query.time_range.start is not None:
            segment_filters.append("s.start_time >= ?")
            args.append(query.time_range.start)
        if query.time_range.end is not None:
            segment_filters.append("s.end_time <= ?")
            args.append(query.time_range.end)
    if query.speakers and query.speakers.speaker_ids:
        ids = query.speakers.speaker_ids
        match = f"s.speaker_id IN ({_marks(ids)})"
        if query.speakers.exclude:
            # Unattributed speech did not match any of the selected IDs.
            match = f"(s.speaker_id IS NULL OR NOT ({match}))"
        segment_filters.append(match)
        args.extend(ids)
    clauses.extend(segment_filters)
    if query.semantic and query.semantic.has_action_items is not None:
        # Restrict citation work to recordings with candidate segments.
        # Recording-only filters can use the transcript indexes directly.
        recordings = ""
        if clauses:
            scope = source if ranked or segment_filters else "FROM transcripts t"
            recordings = f"SELECT t.transcript_id {scope} WHERE " + " AND ".join(clauses)
            args.extend(tuple(args))
        clauses.append(action_filter(query.semantic.has_action_items, recordings))

    if query.semantic:
        _semantic(query.semantic, clauses, args)
    for tag in dict.fromkeys(query.tags):
        clauses.append(f"EXISTS (SELECT 1 FROM json_each(({_TAGS})) WHERE value = ?)")
        args.append(tag)

    if clauses:
        source += " WHERE " + " AND ".join(clauses)
    order += " DESC" if query.order_desc else " ASC"
    if recent:
        order = "t.ingested_at DESC, t.id DESC, s.segment_index"
    return Selection(source, tuple(args), order + ", s.id", ranked, query.limit, query.offset)
