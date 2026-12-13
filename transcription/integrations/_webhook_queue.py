"""Read and atomically replace a single webhook destination's pending events."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .._file_io import atomic_text
from .._json_io import loads_finite
from ..exceptions import SlowerWhisperError
from .events import IntegrationEvent


class WebhookQueueError(SlowerWhisperError):
    """The configured delivery queue could not be read or saved."""


@dataclass
class DeadLetterEntry:
    """
    Entry in the dead letter queue for failed webhook deliveries.

    Attributes:
        event: The event that failed to send.
        error: Error message describing the failure.
        attempts: Number of delivery attempts made.
        last_attempt: Unix timestamp of last delivery attempt.
        url: Target webhook URL.
    """

    event: dict[str, Any]
    error: str
    attempts: int
    last_attempt: float
    url: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            "event": self.event,
            "error": self.error,
            "attempts": self.attempts,
            "last_attempt": self.last_attempt,
            "url": self.url,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeadLetterEntry:
        """Create from dictionary."""
        return cls(
            event=data["event"],
            error=data["error"],
            attempts=data["attempts"],
            last_attempt=data["last_attempt"],
            url=data["url"],
        )


def _valid_time(value: object) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def _load(path: Path, url: str) -> list[DeadLetterEntry]:
    try:
        records = loads_finite(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError("Expected a list")
        entries = []
        for record in records:
            entry = DeadLetterEntry.from_dict(record)
            if entry.url != url:
                raise WebhookQueueError("Use the original webhook URL for this queue")
            event = entry.event
            if (
                not isinstance(event, dict)
                or not isinstance(event.get("event_id"), str)
                or not event["event_id"]
                or not _valid_time(event.get("timestamp"))
                or not isinstance(event.get("source"), str)
                or not isinstance(event.get("payload"), dict)
                or not isinstance(event.get("metadata", {}), dict)
                or not isinstance(entry.error, str)
                or type(entry.attempts) is not int
                or entry.attempts < 1
                or not _valid_time(entry.last_attempt)
            ):
                raise ValueError("Invalid event or retry metadata")
            IntegrationEvent.from_dict(event)
            entries.append(entry)
    except (KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        raise WebhookQueueError(f"Cannot read webhook queue {path}. File left unchanged.") from exc
    return entries


class DeliveryQueue:
    """One owner per path. Publish pending events on a single failure or at a batch boundary."""

    def __init__(self, path: Path | None, url: str):
        self.path = path
        self.items: list[DeadLetterEntry] = []
        self._dirty = path is not None
        if path is not None and path.exists():
            self.items = _load(path, url)
            self._dirty = False

    def append(self, item: DeadLetterEntry) -> None:
        self.items.append(item)
        self._dirty = True

    def retire(self, retired: set[int]) -> None:
        """Preserve new failures, including replacements added during a retry."""
        if retired:
            self.items = [item for item in self.items if id(item) not in retired]
            self._dirty = True
        self.flush()

    def clear(self) -> int:
        previous = self.items
        self.items = []
        self._dirty = True
        try:
            self.flush()
        except WebhookQueueError:
            self.items = previous
            raise
        return len(previous)

    def flush(self) -> None:
        if self.path is None or not self._dirty:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_text(self.path) as stream:
                stream.write("[")
                for index, entry in enumerate(self.items):
                    if index:
                        stream.write(",")
                    json.dump(entry.to_dict(), stream, ensure_ascii=False, allow_nan=False)
                stream.write("]")
        except (OSError, TypeError, ValueError) as exc:
            raise WebhookQueueError(f"Cannot save webhook queue {self.path}") from exc
        self._dirty = False
