"""Exercise validation at the public file, command and strict loading boundaries."""

from __future__ import annotations

import builtins
import io
import json
import math
from pathlib import Path

import pytest

from transcription import load_transcript, save_transcript, validate_transcript_json
from transcription.cli import main
from transcription.exceptions import ConfigurationError, TranscriptionError
from transcription.models import Transcript
from transcription.schema import SchemaValidator, validate_data
from transcription.validation import DEFAULT_SCHEMA_PATH, validate_many


def document():
    return {"schema_version": 2, "file": "source.wav", "language": "fr", "segments": []}


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999", "-1e700"])
def test_invalid_numbers_never_pass_validation_or_strict_load(tmp_path, value):
    source = tmp_path / "transcript.json"
    text = json.dumps({**document(), "annotations": {"x": ["MARK"]}})
    source.write_text(text.replace('"MARK"', value), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="finite"):
        validate_transcript_json(source)
    with pytest.raises(TranscriptionError, match="finite"):
        load_transcript(source, strict=True)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_invalid_numbers_cannot_replace_a_saved_transcript(tmp_path, value):
    path = tmp_path / "saved.json"
    save_transcript(Transcript("first.wav", "fr", []), path)
    earlier = path.read_bytes()
    transcript = Transcript("later.wav", "fr", [], annotations={"metrics": [{"x": value}]})
    with pytest.raises(TranscriptionError, match="Failed to save transcript"):
        save_transcript(transcript, path)
    assert path.read_bytes() == earlier
    assert transcript.meta is None
    assert list(tmp_path.iterdir()) == [path]


def test_strict_loader_returns_the_document_it_validated(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(document()), encoding="utf-8")
    original = io.open
    reads = []

    def count(path, *args, **kwargs):
        if path == source:
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(io, "open", count)
    monkeypatch.setattr(builtins, "open", count)
    assert load_transcript(source, strict=True).file_name == "source.wav"
    assert reads == [source]


def test_many_files_share_one_schema_read_without_persisting_across_calls(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    source.write_text(json.dumps(document()), encoding="utf-8")
    original = Path.open
    reads = []

    def count(path, *args, **kwargs):
        if path == DEFAULT_SCHEMA_PATH:
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", count)
    assert validate_many(iter([])) == []
    assert not reads
    assert not validate_many(source for _ in range(8))
    assert len(reads) == 1
    assert not validate_many([source])
    assert len(reads) == 2


def test_cli_reports_all_bad_files_once_in_order(tmp_path, capsys):
    files = [tmp_path / name for name in ["absent.json", "invalid.json", "ok.json", "bad.json"]]
    files[1].write_text('{"score": NaN}', encoding="utf-8")
    files[2].write_text(json.dumps(document()), encoding="utf-8")
    files[3].write_text(json.dumps({**document(), "language": 5}), encoding="utf-8")
    assert main(["validate", *map(str, files)]) == 1
    messages = capsys.readouterr().out.splitlines()
    assert messages[0] == "Validation failed:"
    assert len(messages) == 4
    for line, path in zip(messages[1:], [files[0], files[1], files[3]], strict=True):
        assert line.count(str(path)) == 1
    assert "finite" in messages[2]
    assert "$.language" in messages[3]


def test_declared_draft_and_schema_changes_apply_to_the_entire_batch(tmp_path):
    schema = tmp_path / "custom.schema.json"
    content = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "dependentRequired": {"first": ["second"]},
    }
    schema.write_text(json.dumps(content), encoding="utf-8")
    path = tmp_path / "file.json"
    path.write_text('{"first": 42}', encoding="utf-8")
    ok, errors = validate_transcript_json(path, schema)
    assert not ok and "second" in errors[0]
    assert validate_many([path], schema) == [f"{path}: {errors[0]}"]
    schema.write_text('{"type": "object"}', encoding="utf-8")
    assert not validate_many([path], schema)


@pytest.mark.parametrize("bad", [{"$schema": "unknown"}, {"$schema": 12}, {"type": "missing"}, []])
def test_invalid_schema_is_a_configuration_error_even_if_input_is_valid(tmp_path, bad):
    schema = tmp_path / "bad.schema.json"
    schema.write_text(json.dumps(bad), encoding="utf-8")
    source = tmp_path / "source.json"
    source.write_text(json.dumps(document()), encoding="utf-8")
    with pytest.raises(ConfigurationError, match="schema"):
        validate_many([source], schema)


def test_unreadable_path_does_not_hide_the_next_failure(tmp_path):
    source = tmp_path / "invalid.json"
    source.write_text("null", encoding="utf-8")
    errors = validate_many([tmp_path, source])
    assert len(errors) == 2
    assert "Cannot read" in errors[0]
    assert str(source) in errors[1]


def test_strict_load_summarizes_additional_errors(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(TranscriptionError, match="and 1 more"):
        load_transcript(path, strict=True)


@pytest.mark.parametrize("bad", [7, 7.5, 3.0, False, -2])
def test_transcript_ids_must_name_one_passage_across_public_entry_points(tmp_path, bad):
    passage = {"id": 7, "start": 0, "end": 1, "text": "first"}
    data = {**document(), "segments": [passage, {**passage, "id": bad, "text": "second"}]}
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    original = path.read_bytes()

    ok, errors = validate_transcript_json(path)
    assert not ok and "$.segments[1].id" in errors[0]
    assert validate_many([path]) == [f"{path}: {item}" for item in errors]
    assert not validate_data(data, "transcript-v2", raise_on_error=False)
    diagnostics = SchemaValidator().validate_and_get_errors(data, "transcript-v2")
    assert diagnostics[0]["path"] == "segments -> 1 -> id"
    with pytest.raises(TranscriptionError, match="validation failed"):
        load_transcript(path, strict=True)

    # Permissive loading lets a caller inspect a legacy document before repairing it.
    source = load_transcript(path)
    with pytest.raises(TranscriptionError, match="segment"):
        save_transcript(source, path)
    assert path.read_bytes() == original


def test_editing_preserves_sparse_ids_in_source_order(tmp_path):
    order = [0, 5, 1, 3, 2, 4, 6, 10**10]
    data = document()
    data["segments"] = [
        {"id": key, "start": i, "end": i + 1, "text": "same words"} for i, key in enumerate(order)
    ]
    source = tmp_path / "edited.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    assert validate_data(data, "transcript-v2")
    save_transcript(load_transcript(source, strict=True), source)
    assert [row["id"] for row in json.loads(source.read_bytes())["segments"]] == order


@pytest.mark.parametrize("key", [1, 7, 2**128, 2**128 + 1])
def test_repeated_ids_after_filling_a_gap(tmp_path, key):
    order = [2**128, 1, 0, 7, 2, 4, 3, 6, 5, 2**128 + 1, key]
    data = document()
    data["segments"] = [
        {"id": i, "start": j, "end": j + 1, "text": "line"} for j, i in enumerate(order)
    ]
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    ok, errors = validate_transcript_json(path)
    assert not ok and "$.segments[10].id" in errors[0]
    assert "duplicate segment ID" in errors[0]


def test_custom_schema_does_not_inherit_transcript_constraints(tmp_path):
    spec = tmp_path / "transcript-v2.schema.json"
    spec.write_text('{"type": "object"}', encoding="utf-8")
    path = tmp_path / "document.json"
    path.write_text('{"segments":[{"id":0},{"id":0}]}', encoding="utf-8")
    assert validate_transcript_json(path, spec) == (True, [])
