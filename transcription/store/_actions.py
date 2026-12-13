"""Resolve the same passage citations for action lists and semantic search."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from typing import Any

from .types import ActionItem, ActionItemRow, ActionStatus

_STATUSES = tuple(status.value for status in ActionStatus if status != ActionStatus.UNKNOWN)

# Old databases can contain malformed JSON, scalars, objects or mixed arrays.
# json_each gives array elements integer keys. Check the JSON and SQLite
# types before comparison so booleans, numeric strings and reals cannot match.
# Expand each action first, then look up each passage by its unique key.
_LINKS = """
    json_each(CASE WHEN json_valid(ai.segment_ids_json) THEN ai.segment_ids_json END) AS ref
    CROSS JOIN segments AS passage
    WHERE typeof(ref.key) = 'integer' AND ref.type = 'integer'
      AND typeof(ref.value) = 'integer' AND ref.value >= 0
      AND passage.transcript_id = ai.transcript_id
      AND passage.segment_index = ref.value
"""


def action_filter(present: bool, recordings: str) -> str:
    """Build one set of non-null row IDs for the query, including for the inverse filter."""
    subset = f" AND ai.transcript_id IN ({recordings})" if recordings else ""
    operator = "IN" if present else "NOT IN"
    return f"s.id {operator} (SELECT passage.id FROM action_items AS ai, {_LINKS}{subset})"


def actions(
    connection: sqlite3.Connection,
    transcript_id: str | None,
    status: str | None,
    limit: int,
    offset: int,
) -> list[ActionItemRow]:
    """Select a page and resolve references in citation order in the same statement."""
    # Sort keys first. Expanding links while sorting would also visit rows
    # later displaced from the page by a newer item.
    page = """
        SELECT ai.id, t.file_name
        FROM action_items ai
        JOIN transcripts t ON ai.transcript_id = t.transcript_id
        WHERE 1=1
    """
    params: list[Any] = []
    if transcript_id:
        page += " AND ai.transcript_id = ?"
        params.append(transcript_id)
    if status == ActionStatus.UNKNOWN:
        marks = ", ".join("?" for _ in _STATUSES)
        page += f" AND (ai.status IS NULL OR ai.status NOT IN ({marks}))"
        params.extend(_STATUSES)
    elif status:
        page += " AND ai.status = ?"
        params.append(status)
    order = "ORDER BY ai.created_at DESC, ai.id DESC"
    query = f"""
        SELECT ai.id AS action_id, ai.transcript_id, ai.text, ai.assignee, ai.due,
               ai.priority, ai.confidence, ai.pattern, ai.status, ai.created_at,
               ai.updated_at, page.file_name,
               (SELECT json_group_array(segment_index) FROM (
                   SELECT passage.segment_index FROM {_LINKS} ORDER BY ref.key
               )) AS segment_ids_json
        FROM ({page} {order} LIMIT ? OFFSET ?) AS page
        JOIN action_items ai ON ai.id = page.id
        {order}
    """
    rows = connection.execute(query, (*params, limit, offset))
    return [
        ActionItemRow(
            action_id=row["action_id"],
            transcript_id=row["transcript_id"],
            text=row["text"],
            assignee=row["assignee"],
            due=row["due"],
            priority=row["priority"],
            confidence=row["confidence"],
            segment_ids=json.loads(row["segment_ids_json"]),
            pattern=row["pattern"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            file_name=row["file_name"],
        )
        for row in rows
    ]


def action_number(value: object) -> int | None:
    """Parse the printed ID or accept an integer supplied directly in Python."""
    if type(value) is int:
        return value
    if not isinstance(value, str) or not value.isascii() or not value.isdecimal():
        return None
    digits = value.lstrip("0")
    return int(digits) if 0 < len(digits) <= 19 else None


def update_status(cursor: sqlite3.Cursor, action_id: int, status: str) -> bool:
    """Change a single action, preserving the transition time on retries."""
    if type(action_id) is not int or not 0 < action_id < 2**63:
        return False
    if status not in _STATUSES:
        raise ValueError("Action status must be one of " + ", ".join(_STATUSES))
    cursor.execute(
        """
        UPDATE action_items SET status = ?, updated_at = datetime('now')
        WHERE id = ? AND status IS NOT ?
        """,
        (status, action_id, status),
    )
    if cursor.rowcount:
        return True
    # An idempotent retry succeeds without rewriting the full-text index.
    return (
        cursor.execute("SELECT 1 FROM action_items WHERE id = ?", (action_id,)).fetchone()
        is not None
    )


def _stored_time(value: str | None) -> datetime | None:
    """Never turn a missing or unreadable legacy date into the time of the query."""
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def legacy_action(row: ActionItemRow) -> ActionItem:
    """Keep the string field empty for an action without a known passage."""
    ids = row["segment_ids"]
    raw = row["status"]
    status = ActionStatus(raw) if raw in _STATUSES else ActionStatus.UNKNOWN
    return ActionItem(
        id=str(row["action_id"]),
        text=row["text"],
        status=status,
        source_entry_id=f"{row['transcript_id']}:{ids[0]}" if ids else "",
        source_file=row["file_name"],
        created_at=_stored_time(row["created_at"]),
        completed_at=_stored_time(row["updated_at"]) if status == ActionStatus.COMPLETED else None,
        assignee=row["assignee"],
        due_date=None,
        metadata={"stored_status": raw} if status == ActionStatus.UNKNOWN else {},
    )
