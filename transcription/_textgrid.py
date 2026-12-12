"""Lossless placement of overlapping transcript annotations on Praat tiers."""

from __future__ import annotations

import math
from collections.abc import Iterator
from heapq import heappop, heappush
from typing import IO

from ._export_rows import ExportRow, iter_rows
from .models import Transcript

_Tier = list[ExportRow]


def _partition(rows: list[ExportRow]) -> tuple[list[_Tier], list[_Tier]]:
    """Reuse the lowest free interval tier. Coincident points need separate point tiers."""
    intervals: list[_Tier] = []
    points: list[_Tier] = []
    active: list[tuple[float, int]] = []
    available: list[int] = []
    previous_point = -1.0
    offset = 0
    for row in rows:
        if row.start == row.end:
            offset = offset + 1 if row.start == previous_point else 0
            previous_point = row.start
            if offset == len(points):
                points.append([])
            points[offset].append(row)
            continue

        # Half-open intervals can touch. A new tier is necessary only when every
        # existing tier is occupied at this start time.
        while active and active[0][0] <= row.start:
            _, index = heappop(active)
            heappush(available, index)
        if available:
            index = heappop(available)
        else:
            index = len(intervals)
            intervals.append([])
        intervals[index].append(row)
        heappush(active, (row.end, index))
    return intervals, points


def _complete(tier: _Tier, end: float) -> Iterator[tuple[float, float, ExportRow | None]]:
    """Cover the entire domain of one interval tier, including empty gaps."""
    cursor = 0.0
    for row in tier:
        if cursor < row.start:
            yield cursor, row.start, None
        yield row.start, row.end, row
        cursor = row.end
    if cursor < end:
        yield cursor, end, None


def _label(row: ExportRow) -> str:
    label = f"{row.speaker}: {row.text}" if row.text else f"{row.speaker}:"
    return label.replace("\r\n", "\n").replace("\r", "\n").replace('"', '""')


def _write_intervals(stream: IO[str], tier: _Tier, end: float) -> None:
    # The file format puts the count before its entries. Count without buffering
    # formatted copies of all the labels.
    count = sum(1 for _ in _complete(tier, end))
    stream.write(f"        intervals: size = {count}\n")
    for index, (start, stop, row) in enumerate(_complete(tier, end), 1):
        label = _label(row) if row is not None else ""
        stream.write(
            f"        intervals [{index}]:\n"
            f"            xmin = {start}\n"
            f"            xmax = {stop}\n"
            f'            text = "{label}"\n'
        )


def _write_points(stream: IO[str], tier: _Tier) -> None:
    stream.write(f"        points: size = {len(tier)}\n")
    for index, row in enumerate(tier, 1):
        stream.write(
            f"        points [{index}]:\n"
            f"            number = {row.start}\n"
            f'            mark = "{_label(row)}"\n'
        )


def write_textgrid(stream: IO[str], transcript: Transcript, unit: str) -> None:
    """Write long text format with round-trippable times and doubled literal quotes."""
    rows = list(iter_rows(transcript, unit, strip_text=False))
    for row in rows:
        if not (0 <= row.start <= row.end and math.isfinite(row.end)):
            raise ValueError("TextGrid times must be finite, nonnegative and in order")
        if "\x00" in row.speaker or "\x00" in row.text:
            raise ValueError("TextGrid labels cannot contain NUL")
    rows.sort(key=lambda row: (row.start, row.end))
    intervals, points = _partition(rows)
    end = max((row.end for row in rows), default=0.0)
    name = "turns" if unit == "turns" and transcript.turns else "segments"
    stream.write(
        'File type = "ooTextFile"\n'
        'Object class = "TextGrid"\n\n'
        f"xmin = 0.0\nxmax = {end}\n"
        f"tiers? <exists>\nsize = {len(intervals) + len(points)}\nitem []:\n"
    )
    number = 0
    for kind, base, tiers in (
        ("IntervalTier", name, intervals),
        ("TextTier", f"{name}_points", points),
    ):
        for index, tier in enumerate(tiers, 1):
            number += 1
            suffix = f"_{index}" if index > 1 else ""
            stream.write(
                f"    item [{number}]:\n"
                f'        class = "{kind}"\n'
                f'        name = "{base}{suffix}"\n'
                f"        xmin = 0.0\n"
                f"        xmax = {end}\n"
            )
            if kind == "IntervalTier":
                _write_intervals(stream, tier, end)
            else:
                _write_points(stream, tier)
