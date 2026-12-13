"""Detection, low-level replacements and the transcript report cover the same text."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from transcription import Segment, Transcript
from transcription.privacy import (
    PIIDetector,
    PIIMatch,
    PIIType,
    RedactionError,
    Redactor,
    SafeExporter,
)


@pytest.mark.parametrize("mode", ["mask", "hash", "placeholder"])
def test_name_overlapping_an_email_cannot_expose_the_domain(tmp_path, mode):
    prefix, value, suffix = "☕ I am ", "Kim contact@example.org", " and I can help."
    text = prefix + value + suffix
    detector = PIIDetector(use_spacy=False)
    [match] = detector.detect(text)
    assert match.type == PIIType.EMAIL
    assert text[match.start : match.end] == match.value == value
    assert match.confidence == 0.9
    redactor = Redactor(mode=mode, hash_salt="fixed")
    result = redactor.redact(text, [match])
    assert result.redacted == prefix + result.redaction_map[value] + suffix
    assert "example.org" not in result.redacted

    doc = Transcript("sample.wav", "en", [Segment(8, 0, 1, text)])
    path = tmp_path / "copy.json"
    SafeExporter(detector, redactor).export(doc, "redacted", path)
    assert json.loads(path.read_bytes())["segments"][0]["text"] == result.redacted
    report = path.with_suffix(".redaction_report.json")
    [row] = json.loads(report.read_bytes())["entity_details"]
    assert row["segment_id"] == 8 and row["type"] == "EMAIL"
    assert row["redacted_value"] == result.redaction_map[value]
    assert text[row["start"] : row["end"]] == value
    assert "example.org" not in report.read_text(encoding="utf-8")
    assert doc.segments[0].text == text


def test_nested_and_crossing_ranges_coalesce_but_adjacent_matches_stay_separate():
    text = "🌍 abcdefghijkl!"
    matches = [
        PIIMatch(PIIType.EMAIL, 5, 9, "defg", 0.9),
        PIIMatch(PIIType.NAME, 2, 6, "abcd", 0.6),
        PIIMatch(PIIType.PHONE, 8, 12, "ghij", 0.8),
        PIIMatch(PIIType.NAME, 3, 4, "b", 0.5),
        PIIMatch(PIIType.NAME, 12, 14, "kl", 0.8),
    ]
    original = [replace(m) for m in matches]
    for data in [matches, matches[::-1]]:
        result = Redactor("placeholder").redact(text, data)
        assert result.redacted == "🌍 [EMAIL][NAME]!"
        assert result.redaction_map == {"abcdefghij": "[EMAIL]", "kl": "[NAME]"}
        assert [(m.start, m.end, m.value) for m in result.matches] == [
            (2, 12, "abcdefghij"),
            (12, 14, "kl"),
        ]
    assert matches == original


def test_repeated_values_and_same_start_preserve_every_gap():
    text = "Ava, Ava!"
    candidates = [
        PIIMatch(PIIType.NAME, 5, 8, "Ava"),
        PIIMatch(PIIType.NAME, 0, 1, "A"),
        PIIMatch(PIIType.NAME, 0, 3, "Ava"),
    ]
    result = Redactor("hash", hash_salt="repeat").redact(text, candidates)
    label = result.redaction_map["Ava"]
    assert result.redacted == f"{label}, {label}!"
    assert len(result.matches) == 2


@pytest.mark.parametrize(
    ("start", "end", "value"),
    [
        (-1, 4, "Alex"),
        (0, 5, "Alex"),
        (0, 4, "Beth"),
        (3, 2, ""),
        (2, 2, ""),
        (False, 4, "Alex"),
        (0, 4.0, "Alex"),
    ],
)
def test_reject_stale_or_invalid_positions_without_printing_the_values(start, end, value):
    match = PIIMatch(PIIType.NAME, start, end, value)
    with pytest.raises(RedactionError, match="match") as caught:
        Redactor().redact("Alex", [match])
    assert "Alex" not in str(caught.value) and "Beth" not in str(caught.value)


def test_custom_detection_failure_keeps_the_last_transcript_and_report(tmp_path, monkeypatch):
    detector = PIIDetector(use_spacy=False)
    stale = PIIMatch(PIIType.EMAIL, 0, 5, "stale")
    monkeypatch.setattr(detector, "detect", lambda text: [stale])
    doc = Transcript("sample.wav", "en", [Segment(0, 0, 1, "other")])
    output = tmp_path / "review.json"
    report = output.with_suffix(".redaction_report.json")
    for path in (output, report):
        path.write_bytes(b"already reviewed")
    with pytest.raises(RedactionError):
        SafeExporter(detector).export(doc, "redacted", output)
    assert report.read_bytes() == output.read_bytes() == b"already reviewed"


@pytest.mark.parametrize("value", ["123 Main Street", "42 ParkAve", "101 Old Mill Road Apt 5"])
def test_addresses_with_one_or_more_words_and_attached_suffix(value):
    detector = PIIDetector(entity_types={PIIType.ADDRESS}, use_spacy=False)
    [match] = detector.detect(f"Meet at {value} tomorrow")
    assert match.value == value


def test_ordinary_counts_and_long_words_are_not_addresses():
    text = "We processed 2500 multilingual transcriptions for internationalization testing."
    assert not PIIDetector(use_spacy=False).detect(text)


def test_long_segment_preserves_all_literals_and_replacements():
    text = "Keep ☕ contact@example.org. " * 2500
    detector = PIIDetector(entity_types={PIIType.EMAIL}, use_spacy=False)
    matches = detector.detect(text)
    assert len(matches) == 2500
    assert Redactor("placeholder").redact(text, matches).redacted == "Keep ☕ [EMAIL]. " * 2500
