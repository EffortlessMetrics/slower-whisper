"""Read every field of the redacted transcript and the report saved beside it."""

from __future__ import annotations

import copy
import json
import re

import pytest

from transcription import cli, writers
from transcription.models import Chunk, Segment, Transcript, Word
from transcription.privacy import PIIDetector, RedactionReport, Redactor, SafeExporter

EMAIL = "contact@example.org"


def example():
    speaker = {"id": EMAIL, "name": EMAIL, "confidence": 0.75}
    return Transcript(
        file_name=f"{EMAIL}.wav",
        language="en",
        segments=[
            Segment(
                0,
                0,
                1,
                f"Email {EMAIL}",
                speaker=speaker,
                tone=EMAIL,
                audio_state={"rendering": EMAIL, "outcomes": [{"quote": EMAIL}], "pitch": 112},
                words=[Word(EMAIL, 0.1, 0.7)],
            ),
            Segment(1, 1, 2, "Thanks.", speaker=speaker, tone="neutral"),
            Segment(2, 2, 3, "Okay.", speaker={"id": "other", "confidence": 0.8}),
            Segment(3, 3, 4, "Goodbye."),
        ],
        speakers=[speaker],
        turns=[{"text": EMAIL, "speaker_id": EMAIL}],
        chunks=[Chunk("c", 0, 1, [0], text=EMAIL)],
        annotations={"text": EMAIL},
        speaker_stats=[{"label": EMAIL}],
        meta={"notes": EMAIL, "source": EMAIL},
    )


@pytest.mark.parametrize(
    ("action", "mode"),
    [
        ("redact", "mask"),
        ("redact", "placeholder"),
        ("redact", "hash"),
        ("export", "redacted"),
        ("export", "hashed"),
    ],
)
def test_redacted_files_exclude_replicas_and_validate(tmp_path, action, mode):
    source = tmp_path / "original.json"
    writers.write_json(example(), source)
    previous = source.read_bytes()
    output = tmp_path / "review" / "copy.json"
    command = ["privacy", action, str(source), "--mode", mode, "-o", str(output)]
    assert cli.main(command) == 0
    assert cli.main(["validate", str(output)]) == 0
    details = output.with_suffix(".redaction_report.json")
    for path in (output, details):
        assert EMAIL not in path.read_text(encoding="utf-8")
    assert source.read_bytes() == previous

    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["file"] == "redacted.wav" and result["meta"] == {}
    assert not {"speakers", "turns", "chunks", "annotations", "speaker_stats"} & result.keys()
    first, same, other, last = result["segments"]
    assert first["text"].startswith("Email [")
    assert first["speaker"] == same["speaker"] != other["speaker"]
    assert first["speaker"]["confidence"] == 0.75
    assert re.fullmatch(r"spk_[0-9]+", first["speaker"]["id"])
    assert first["tone"] is None and same["tone"] == "neutral"
    assert first["audio_state"] == {"pitch": 112} and "words" not in first
    assert last["speaker"] is None

    report = json.loads(details.read_text(encoding="utf-8"))
    assert report["entities_found"] == report["entities_redacted"] >= 1
    assert all("original_value" not in row for row in report["entity_details"])


def test_hashing_a_copy_never_relabels_the_callers_segments(tmp_path):
    doc = example()
    original = copy.deepcopy(doc)
    labels = []
    for index, salt in enumerate(("one", "one", "two")):
        path = tmp_path / f"{index}.json"
        exporter = SafeExporter(PIIDetector(use_spacy=False), Redactor(hash_salt=salt))
        report = exporter.export(doc, "hashed", path, include_report=False)
        assert report and EMAIL not in repr(report)
        assert not path.with_suffix(".redaction_report.json").exists()
        labels.append(writers.load_transcript_from_json(path).segments[0].speaker["id"])
        assert doc == original
    assert labels[0] == labels[1] != labels[2]


def test_serializing_an_older_report_omits_original_values():
    row = {"type": "EMAIL", "value": EMAIL, "original_value": EMAIL}
    report = RedactionReport("a", "b", 1, 1, "date", [row])
    assert report.to_dict()["entity_details"] == [{"type": "EMAIL"}]
    assert row["original_value"] == EMAIL


@pytest.mark.parametrize("action", ["redact", "export"])
def test_transcript_and_sidecar_must_be_distinct_from_source(tmp_path, action):
    source = tmp_path / "copy.redaction_report.json"
    writers.write_json(example(), source)
    original = source.read_bytes()
    command = ["privacy", action, str(source), "-o"]
    output = tmp_path / "copy.json"
    assert cli.main([*command, str(source)]) == 1
    assert cli.main([*command, str(output)]) == 1
    assert source.read_bytes() == original
    assert not output.exists()
    assert cli.main([*command, str(output), "--no-report"]) == 0
    assert source.read_bytes() == original and output.is_file()


def test_report_failure_preserves_prior_report_and_removes_staging_file(tmp_path, monkeypatch):
    source = tmp_path / "original.json"
    output = tmp_path / "copy.json"
    report = output.with_suffix(".redaction_report.json")
    report.write_bytes(b"existing")
    writers.write_json(example(), source)

    def fail(report):
        raise OSError("cannot generate report")

    monkeypatch.setattr(RedactionReport, "to_dict", fail)
    assert cli.main(["privacy", "export", str(source), "-o", str(output)]) == 1
    assert report.read_bytes() == b"existing"
    assert EMAIL not in output.read_text(encoding="utf-8")
    assert not list(tmp_path.glob(".slower-whisper-*"))


def test_raw_and_minimal_are_explicitly_unredacted(tmp_path):
    doc = example()
    assert "notes" in doc.meta
    for mode in ("minimal", "raw"):
        path = tmp_path / f"{mode}.json"
        assert SafeExporter().export(doc, mode, path) is None
        assert EMAIL in json.loads(path.read_text(encoding="utf-8"))["segments"][0]["text"]
        assert not path.with_suffix(".redaction_report.json").exists()
    assert doc.meta == {"notes": EMAIL, "source": EMAIL}


def test_report_directory_stops_export_before_replacing_a_previous_copy(tmp_path):
    source = tmp_path / "original.json"
    output = tmp_path / "copy.json"
    directory = output.with_suffix(".redaction_report.json")
    writers.write_json(example(), source)
    output.write_bytes(b"previous")
    directory.mkdir()
    args = ["privacy", "export", str(source), "-o", str(output)]
    assert cli.main(args) == 1
    assert directory.is_dir() and output.read_bytes() == b"previous"
    assert cli.main([*args, "--no-report"]) == 0
    assert directory.is_dir() and output.read_bytes() != b"previous"
    assert EMAIL not in output.read_text(encoding="utf-8")
