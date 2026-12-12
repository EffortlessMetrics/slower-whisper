"""Ask Praat to read the exported annotations, including overlapping speech."""

from __future__ import annotations

import json
import random
from collections import Counter

import pytest

from transcription.cli import main
from transcription.exporters import export_textgrid
from transcription.models import Segment, Transcript

parselmouth = pytest.importorskip("parselmouth")
call = parselmouth.praat.call


def _read(path):
    grid = parselmouth.Data.read(str(path))
    end = call(grid, "Get end time")
    records = []
    names = []
    for tier in range(1, call(grid, "Get number of tiers") + 1):
        names.append(call(grid, "Get tier name", tier))
        if call(grid, "Is interval tier", tier):
            cursor = 0.0
            for index in range(1, call(grid, "Get number of intervals", tier) + 1):
                start = call(grid, "Get start time of interval", tier, index)
                stop = call(grid, "Get end time of interval", tier, index)
                assert start == cursor and start < stop
                cursor = stop
                label = call(grid, "Get label of interval", tier, index)
                if label:
                    records.append((start, stop, label))
            assert cursor == end
        else:
            previous = -1.0
            for index in range(1, call(grid, "Get number of points", tier) + 1):
                when = call(grid, "Get time of point", tier, index)
                assert previous < when <= end
                previous = when
                label = call(grid, "Get label of point", tier, index)
                records.append((when, when, label))
    return names, records, end


def _export(tmp_path, spans, unit="segments"):
    segments = [
        Segment(i, start, end, text, speaker={"id": "Case"})
        for i, (start, end, text) in enumerate(spans)
    ]
    transcript = Transcript("meeting.wav", "en", segments)
    path = tmp_path / "annotations" / "example.TextGrid"
    export_textgrid(transcript, path, unit)
    return _read(path)


@pytest.mark.parametrize(
    "spans",
    [
        [],
        [(0.0, 0.0, "point")],
        [(0.0, 0.0000001, "very short")],
        [(1, 2, "A"), (3, 4, "B")],
        [(1, 3, "last"), (0, 1, "first")],
        [(0, 3, "A"), (1, 2, "B"), (2, 3, "C")],
        [(0, 2, "first"), (0, 2, "second"), (0, 2, "second")],
        [(1, 1, "one"), (1, 1, "two"), (2, 2, "three")],
        [(0, 1, 'He said "yes"!'), (1, 2, '""')],
        [(0, 1, "line 1\r\nline 2\rline 3"), (1, 3, "مرحبا 日本語")],
        [(0, 1, ""), (1, 2, "next")],
        [(0, 1, "word"), (3, 3, "last point")],
    ],
)
def test_praat_preserves_count_labels_and_times(tmp_path, spans):
    names, records, end = _export(tmp_path, spans)
    assert end == max((row[1] for row in spans), default=0.0)
    expected = []
    for start, stop, text in spans:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        expected.append((start, stop, f"Case: {text}" if text else "Case:"))
    assert Counter(records) == Counter(expected)
    assert len(names) == len(set(names))
    if not spans:
        assert not names


def test_tiers_follow_actual_unit_and_share_touching_spans(tmp_path):
    spans = [(0, 3, "A"), (1, 2, "B"), (2, 3, "C"), (1, 1, "D"), (1, 1, "E")]
    names, records, _ = _export(tmp_path, spans, unit="turns")
    assert len(records) == len(spans)
    assert names == ["segments", "segments_2", "segments_points", "segments_points_2"]


def test_minimal_partitions_and_content_for_unsorted_overlaps(tmp_path):
    rng = random.Random(2039)
    spans = []
    for i in range(300):
        start = rng.randrange(80)
        spans.append((start, start + rng.randrange(9), f"event {i}"))
    rng.shuffle(spans)
    names, records, _ = _export(tmp_path, spans)
    assert Counter(records) == Counter((a, b, f"Case: {text}") for a, b, text in spans)
    peak_intervals = max(sum(a <= t < b for a, b, _ in spans) for t in range(80))
    peak_points = max(Counter(a for a, b, _ in spans if a == b).values())
    assert len(names) == peak_intervals + peak_points
    assert sum("points" in name for name in names) == peak_points


def test_cli_writes_the_selected_turn_tier(tmp_path):
    source = tmp_path / "meeting.json"
    document = {
        "schema_version": 2,
        "file": "meeting.wav",
        "language": "en",
        "segments": [{"id": 0, "start": 0, "end": 2, "text": "segment"}],
        "turns": [
            {
                "id": "t1",
                "speaker_id": "Jo",
                "start": 0,
                "end": 2,
                "text": 'said "hello"',
                "segment_ids": [0],
            }
        ],
    }
    source.write_text(json.dumps(document), encoding="utf-8")
    assert main(["export", str(source), "--format", "textgrid", "--unit", "turns"]) == 0
    names, records, end = _read(source.with_suffix(".TextGrid"))
    assert end == 2
    assert names == ["turns"]
    assert records == [(0, 2, 'Jo: said "hello"')]
