"""Select whole transcript segments for each annotated topic in source order."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from operator import attrgetter
from typing import TYPE_CHECKING

from .._json_io import finite_nonnegative

if TYPE_CHECKING:
    from ..models import Segment, Transcript


def _chronological(segments: list[Segment]) -> bool:
    previous = -math.inf
    for segment in segments:
        if not previous <= segment.start <= segment.end:
            return False
        previous = segment.start
    return True


def _contained(
    segments: list[Segment], start: float, end: float, ordered: bool
) -> Iterator[Segment]:
    first, stop = 0, len(segments)
    if ordered:
        # Ends can overlap and need not be sorted. A zero-length segment at
        # the right boundary still belongs to the range.
        key = attrgetter("start")
        first = bisect_left(segments, start, key=key)
        stop = bisect_right(segments, end, lo=first, key=key)
    for i in range(first, stop):
        segment = segments[i]
        if segment.start >= start and segment.end <= end:
            yield segment


def topic_ranges(transcript: Transcript) -> list[object]:
    """Distinguish absent or empty topic lists from malformed annotations."""
    annotations = transcript.annotations
    if annotations is None:
        return []
    if not isinstance(annotations, dict):
        raise ValueError("Expected an annotations object for topic export")
    topics = annotations.get("topics", [])
    if not isinstance(topics, list):
        raise ValueError("Expected a list of topic ranges")
    return topics


def topic_groups(
    transcript: Transcript, topics: list[object]
) -> Iterator[tuple[dict[str, str], Iterator[Segment]]]:
    """Preserve overlapping topics and the IDs produced by TopicSegmenter."""
    duration = transcript.duration
    ordered = _chronological(transcript.segments)
    for topic in topics:
        if not isinstance(topic, dict):
            raise ValueError("Each topic must be a range object")
        start = topic.get("start", 0)
        end = topic.get("end", duration)
        if (
            not finite_nonnegative(start)
            or not finite_nonnegative(end)
            or ("end" in topic and end < start)
        ):
            raise ValueError("Invalid topic time range")

        metadata: dict[str, str] = {}
        topic_id = topic.get("id")
        if isinstance(topic_id, str) and topic_id:
            metadata["topic_id"] = topic_id
        for field in ("name", "label", "id"):
            value = topic.get(field)
            if isinstance(value, str) and value:
                metadata["topic"] = value
                break
        else:
            metadata["topic"] = "unknown"
        yield metadata, _contained(transcript.segments, start, end, ordered)
