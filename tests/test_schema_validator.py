"""Run the public schema helpers against installed and caller-provided JSON Schemas."""

from __future__ import annotations

import json
import sys

import pytest

from transcription.cli import main
from transcription.exceptions import ConfigurationError
from transcription.schema import (
    SchemaError,
    SchemaNotFoundError,
    SchemaRegistry,
    SchemaValidationError,
    SchemaValidator,
    SchemaVersionError,
    get_schema,
    get_schema_hash,
    get_schema_version,
    list_schemas,
    validate_data,
    verify_schema_integrity,
)
from transcription.validation import validate_many, validate_transcript_json


def test_shipped_schemas_can_be_looked_up_and_used():
    names = list_schemas()
    assert {"benchmark-result-v1", "receipt-v1", "stream_event", "transcript-v2"} <= set(names)
    info = get_schema("transcript-v2")
    assert info.version == get_schema_version("transcript-v2") == 2
    assert get_schema_hash("transcript-v2") == info.hash
    assert verify_schema_integrity("transcript-v2", info.hash)
    assert not verify_schema_integrity("transcript-v2", "different")
    assert validate_data(
        {"schema_version": 2, "file": "sample.wav", "language": "en", "segments": []},
        "transcript-v2",
    )
    event = {
        "event_id": 1,
        "stream_id": "str-11111111-2222-4333-8444-555555555555",
        "type": "PONG",
        "ts_server": 9,
        "payload": {"timestamp": 7, "server_timestamp": 9},
    }
    assert validate_data(json.dumps(event), "stream_event")
    event["payload"].pop("timestamp")
    assert not validate_data(event, "stream_event", raise_on_error=False)
    with pytest.raises(SchemaValidationError) as result:
        validate_data(event, "stream_event")
    assert result.value.errors[0]["path"] == "payload"


def test_validation_agrees_on_dialect_and_refreshes_with_registry(tmp_path):
    path = tmp_path / "project.schema.json"
    path.write_text(
        json.dumps(
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "dependentRequired": {"start": ["end"]},
            }
        ),
        encoding="utf-8",
    )
    registry = SchemaRegistry(tmp_path)
    validator = SchemaValidator(registry)
    instance = {"start": 1}
    source = tmp_path / "project.json"
    source.write_text(json.dumps(instance), encoding="utf-8")
    assert not validate_transcript_json(source, path)[0]
    assert not validator.validate(instance, "project", raise_on_error=False)
    errors = validator.validate_and_get_errors(json.dumps(instance), "project")
    assert len(errors) == 1 and errors[0]["validator"] == "dependentRequired"
    assert "end" in validator.format_errors(errors)
    assert validator.validate({"start": 1, "end": 2}, "project")
    path.write_text('{"type":"object"}', encoding="utf-8")
    registry.clear_cache()
    assert validator.validate(instance, "project")
    assert not validator.validate_and_get_errors(instance, "project")


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-1e800"])
@pytest.mark.parametrize("as_text", [True, False])
def test_nonfinite_values_fail_even_in_open_annotations(value, as_text):
    text = '{"file":"x.wav","language":"en","schema_version":2,"segments":[],"annotations":{"a":['
    text += value + "]}}"
    data = text if as_text else json.loads(text)
    validator = SchemaValidator()
    with pytest.raises(SchemaError, match="JSON"):
        validator.validate(data, "transcript-v2")
    assert validator.validate_and_get_errors(data, "transcript-v2")[0]["validator"] == "parse"


def test_missing_engine_never_reports_success(monkeypatch):
    with monkeypatch.context() as missing:
        missing.setitem(sys.modules, "jsonschema", None)
        validator = SchemaValidator()
        assert not validator.is_available
        with pytest.raises(SchemaError, match="jsonschema"):
            validator.validate({}, "transcript-v2")
        errors = validator.validate_and_get_errors({}, "transcript-v2")
        assert len(errors) == 1
        assert "jsonschema" in errors[0]["message"]
    assert SchemaValidator().is_available


def test_structured_schema_and_parse_errors_remain_distinct(tmp_path):
    validator = SchemaValidator(SchemaRegistry(tmp_path))
    with pytest.raises(SchemaNotFoundError):
        validator.validate({}, "absent")
    assert validator.validate_and_get_errors({}, "absent")[0]["validator"] == "schema_load"
    assert validator.validate_and_get_errors("{", "absent")[0]["validator"] == "parse"
    path = tmp_path / "example.schema.json"
    path.write_text('{"$schema":"missing"}', encoding="utf-8")
    with pytest.raises(SchemaError, match="dialect"):
        validator.validate({}, "example")
    assert validator.validate_and_get_errors({}, "example")[0]["validator"] == "schema_load"


@pytest.mark.parametrize(
    "content",
    ["[]", '{"example": NaN}', "invalid", '{"title":null}', '{"properties":["broken"]}'],
)
def test_malformed_schema_reports_a_schema_problem(tmp_path, content):
    (tmp_path / "bad.schema.json").write_text(content, encoding="utf-8")
    validator = SchemaValidator(SchemaRegistry(tmp_path))
    with pytest.raises(SchemaError):
        validator.validate({}, "bad")
    assert validator.validate_and_get_errors({}, "bad")[0]["validator"] == "schema_load"


@pytest.mark.parametrize(
    ("fields", "version"),
    [
        ({"title": "Meeting v12"}, 12),
        ({"schema_version": 1, "title": "Guide v2"}, 1),
        ({"properties": {"schema_version": {"const": "v7"}}}, 7),
        ({"properties": {"schema_version": True}}, 1),
    ],
)
def test_registry_uses_machine_readable_versions_before_title_hints(tmp_path, fields, version):
    (tmp_path / "custom.schema.json").write_text(json.dumps(fields), encoding="utf-8")
    assert SchemaRegistry(tmp_path).get_schema_version("custom") == version


@pytest.mark.parametrize("version", [False, 1.5, "bad", 1])
def test_transcript_title_cannot_override_a_wrong_version(tmp_path, version):
    schema = {"title": "Transcript v2", "properties": {"schema_version": {"const": version}}}
    (tmp_path / "transcript-v2.schema.json").write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(SchemaVersionError):
        SchemaRegistry(tmp_path).get_schema("transcript-v2")


def test_inconsistent_machine_readable_versions_are_rejected(tmp_path):
    schema = {"schema_version": 1, "properties": {"schema_version": {"const": 2}}}
    (tmp_path / "mixed.schema.json").write_text(json.dumps(schema), encoding="utf-8")
    with pytest.raises(SchemaVersionError):
        SchemaRegistry(tmp_path).get_schema("mixed")


@pytest.mark.parametrize(
    ("ref", "reason"),
    [("#/$defs/span", "reference"), ("#span", "reference"), ("#", "recursion")],
)
def test_reference_failure_is_a_schema_diagnostic_only_when_rule_applies(
    tmp_path, capsys, ref, reason
):
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "dependentSchemas": {"start": {"$ref": ref}},
    }
    path = tmp_path / "range.schema.json"
    path.write_text(json.dumps(schema), encoding="utf-8")
    registry = SchemaRegistry(tmp_path)
    validator = SchemaValidator(registry)
    source = tmp_path / "instance.json"
    doc = {"start": 1}
    source.write_text(json.dumps(doc), encoding="utf-8")

    assert validator.validate({}, "range")
    for raise_on_error in (True, False):
        with pytest.raises(SchemaError, match=reason):
            validator.validate(doc, "range", raise_on_error=raise_on_error)
    (error,) = validator.validate_and_get_errors(json.dumps(doc), "range")
    assert error["validator"] == "schema_load" and reason in error["message"]
    with pytest.raises(ConfigurationError, match=reason):
        validate_transcript_json(source, path)
    with pytest.raises(ConfigurationError, match=reason):
        validate_many([source], path)
    assert main(["validate", str(source), "--schema", str(path)]) == 1
    message = capsys.readouterr().err
    assert reason in message and "Unexpected error" not in message

    schema["dependentSchemas"] = {"start": {"$ref": "#/$defs/span"}}
    schema["$defs"] = {"span": {"required": ["end"]}}
    path.write_text(json.dumps(schema), encoding="utf-8")
    registry.clear_cache()
    (error,) = validator.validate_and_get_errors(doc, "range")
    assert error["validator"] == "required"
    assert validator.validate({"start": 1, "end": 2}, "range")


@pytest.mark.parametrize("version", [2.0, 2])
def test_whole_number_versions_agree_across_file_registry_and_cli(tmp_path, version):
    schema = {
        "schema_version": 2,
        "properties": {"schema_version": {"type": "integer", "const": version}},
    }
    path = tmp_path / "transcript-v2.schema.json"
    path.write_text(json.dumps(schema), encoding="utf-8")
    doc = {"schema_version": 2}
    source = tmp_path / "recording.json"
    source.write_text(json.dumps(doc), encoding="utf-8")
    assert main(["validate", str(source), "--schema", str(path)]) == 0
    registry = SchemaRegistry(tmp_path)
    detected = registry.get_schema_version("transcript-v2")
    assert type(detected) is int and detected == 2
    assert SchemaValidator(registry).validate(doc, "transcript-v2")
    assert registry.get_schema("transcript-v2").content == schema
