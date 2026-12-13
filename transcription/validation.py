"""Transcript validation helpers."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from ._json_io import loads_finite
from ._segment_ids import SegmentIdError, validate_segment_ids
from .exceptions import ConfigurationError

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "schemas" / "transcript-v2.schema.json"
ValidationRule = Callable[[Any], Iterable[Any]]


def load_json(path: Path) -> dict[str, Any]:
    """Load JSON with a helpful error on failure."""
    try:
        data: dict[str, Any] = loads_finite(path.read_text(encoding="utf-8"))
        return data
    except FileNotFoundError as exc:
        raise ConfigurationError(f"File not found: {path}") from exc
    except OSError as exc:
        raise ConfigurationError(f"Cannot read {path} ({exc.strerror})") from exc
    except ValueError as exc:
        raise ConfigurationError(f"Invalid JSON in {path}: {exc}") from exc


def _require_jsonschema() -> Any:
    """Import and return the jsonschema module, raising ConfigurationError if unavailable.

    Keep the dependency off the startup path for commands that do not validate JSON.

    Returns:
        The jsonschema module.

    Raises:
        ConfigurationError: If jsonschema is not installed.
    """
    try:
        import jsonschema
    except Exception as exc:  # noqa: BLE001
        raise ConfigurationError(
            "jsonschema is required for validation. Install with `uv pip install jsonschema` "
            "or add it to your environment."
        ) from exc
    return jsonschema


def schema_validator(schema: object, *, check_schema: bool = True) -> Any:
    """Honor a declared dialect and retain Draft 7 for schemas without one."""
    jsonschema = _require_jsonschema()
    if not isinstance(schema, (dict, bool)):
        raise ConfigurationError("Expected an object or boolean JSON schema")
    kind = jsonschema.Draft7Validator
    if isinstance(schema, dict) and "$schema" in schema:
        if not isinstance(schema["$schema"], str):
            raise ConfigurationError("Expected a string for $schema")
        kind = jsonschema.validators.validator_for(schema, default=None)
        if kind is None:
            raise ConfigurationError("Unsupported JSON schema dialect")
    if check_schema:
        try:
            kind.check_schema(schema)
        except jsonschema.exceptions.SchemaError as exc:
            raise ConfigurationError(f"Invalid JSON schema at {exc.json_path}") from exc
    return kind(schema)


def validation_rule(schema: object, *, path: Path) -> ValidationRule:
    """Report schema problems even when a conditional reference is evaluated late."""
    bundled_transcript = path.resolve() == DEFAULT_SCHEMA_PATH
    validator = schema_validator(schema, check_schema=not bundled_transcript)
    # jsonschema loads referencing. Keep both off the CLI startup path.
    from referencing.exceptions import Unresolvable

    def errors(document: Any) -> Iterator[Any]:
        try:
            yield from validator.iter_errors(document)
        except Unresolvable as exc:
            raise ConfigurationError("Cannot resolve a JSON schema reference") from exc
        except RecursionError as exc:
            raise ConfigurationError("JSON schema validation exceeded the recursion limit") from exc

    if not bundled_transcript:
        return errors

    def transcript_errors(document: Any) -> Iterator[Any]:
        # JSON Schema's uniqueItems compares whole objects, not their ID fields.
        valid = True
        for error in errors(document):
            valid = False
            yield error
        if not valid:
            return
        try:
            validate_segment_ids(row["id"] for row in document["segments"])
        except SegmentIdError as exc:
            jsonschema = _require_jsonschema()
            yield jsonschema.exceptions.ValidationError(
                str(exc), validator="segmentId", path=["segments", exc.index, "id"]
            )

    return transcript_errors


def _file_validator(schema_path: Path | None) -> ValidationRule:
    path = schema_path or DEFAULT_SCHEMA_PATH
    # Check custom schemas once per batch so that edits between calls take effect.
    return validation_rule(load_json(path), path=path)


def _errors(validator: ValidationRule, document: dict[str, Any]) -> list[str]:
    return [f"{err.message} at {err.json_path}" for err in validator(document)]


def read_validated_transcript(
    transcript_path: Path, schema_path: Path | None = None
) -> tuple[dict[str, Any], list[str]]:
    """Return the exact data checked so a strict loader never reopens the file."""
    validator = _file_validator(schema_path)
    document = load_json(transcript_path)
    return document, _errors(validator, document)


def validate_transcript_json(
    transcript_path: Path, schema_path: Path | None = None
) -> tuple[bool, list[str]]:
    """Validate a transcript JSON against the v2 schema.

    Returns:
        (is_valid, errors) where errors is a list of strings.
    """
    _, errors = read_validated_transcript(transcript_path, schema_path)
    return (len(errors) == 0, errors)


def validate_many(transcript_paths: Iterable[Path], schema_path: Path | None = None) -> list[str]:
    """Validate multiple transcript files, returning aggregated error strings."""
    failures: list[str] = []
    validator = None
    for path in transcript_paths:
        if validator is None:
            validator = _file_validator(schema_path)
        try:
            document = load_json(path)
        except ConfigurationError as exc:
            failures.append(str(exc))
            continue
        failures.extend(f"{path}: {error}" for error in _errors(validator, document))
    return failures
