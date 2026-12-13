"""Validate registry data with the dialect declared by each JSON Schema."""

from __future__ import annotations

import math
from typing import Any

from .._json_io import loads_finite
from ..exceptions import ConfigurationError
from ..validation import ValidationRule, _require_jsonschema, validation_rule
from .exceptions import SchemaError, SchemaValidationError
from .registry import SchemaInfo, SchemaRegistry, get_default_registry


def _check_numbers(value: Any) -> None:
    """Check open annotations too, without serializing the whole document again."""
    if isinstance(value, dict):
        for child in value.values():
            _check_numbers(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_numbers(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Expected a finite JSON number")


class SchemaValidator:
    """Validate JSON strings and decoded documents using a schema registry."""

    def __init__(self, registry: SchemaRegistry | None = None) -> None:
        self._registry = registry or get_default_registry()
        self._validators: dict[str, tuple[SchemaInfo, ValidationRule]] = {}

    @property
    def is_available(self) -> bool:
        """Whether the validation engine is installed and importable."""
        try:
            _require_jsonschema()
        except ConfigurationError:
            return False
        return True

    def _validator(self, name: str) -> ValidationRule:
        info = self._registry.get_schema(name)
        cached = self._validators.get(name)
        # Clearing the registry loads a new SchemaInfo, even for the same name.
        if cached is not None and cached[0] is info:
            return cached[1]
        validator = validation_rule(info.content, path=info.path)
        self._validators[name] = (info, validator)
        return validator

    def _errors(self, data: dict[str, Any] | str, schema_name: str) -> list[dict[str, Any]]:
        if isinstance(data, str):
            data = loads_finite(data)
        else:
            _check_numbers(data)
        try:
            validator = self._validator(schema_name)
            return [
                {
                    "path": " -> ".join(str(p) for p in error.path),
                    "message": error.message,
                    "validator": error.validator,
                }
                for error in validator(data)
            ]
        except ConfigurationError as exc:
            raise SchemaError(f"Cannot validate schema '{schema_name}': {exc}") from exc

    def validate(
        self,
        data: dict[str, Any] | str,
        schema_name: str,
        raise_on_error: bool = True,
    ) -> bool:
        """Return True only after successful validation.

        A schema mismatch raises SchemaValidationError unless raise_on_error
        is False. Invalid JSON, an unknown schema and an unavailable engine
        raise SchemaError even when mismatch reporting is disabled.
        """
        try:
            errors = self._errors(data, schema_name)
        except (ValueError, RecursionError) as exc:
            raise SchemaError(f"Failed to parse data as JSON: {exc}") from exc
        if errors and raise_on_error:
            raise SchemaValidationError(schema_name, errors)
        return not errors

    def validate_and_get_errors(
        self,
        data: dict[str, Any] | str,
        schema_name: str,
    ) -> list[dict[str, Any]]:
        """Return an empty list on success or structured diagnostics on failure."""
        try:
            return self._errors(data, schema_name)
        except (ValueError, RecursionError):
            return [{"path": "", "message": "Invalid JSON data", "validator": "parse"}]
        except SchemaError as exc:
            return [{"path": "", "message": str(exc), "validator": "schema_load"}]

    def format_errors(self, errors: list[dict[str, Any]]) -> str:
        """Format validation errors into a human-readable string.

        Args:
            errors: List of error dictionaries from validate_and_get_errors.

        Returns:
            Formatted error message string.

        Example:
            >>> validator = SchemaValidator()
            >>> errors = validator.validate_and_get_errors(data, "transcript-v2")
            >>> message = validator.format_errors(errors)
            >>> print(message)
        """
        if not errors:
            return "No validation errors."

        lines = ["Validation errors:"]
        for i, error in enumerate(errors, 1):
            path_str = error.get("path", "root")
            if path_str:
                lines.append(f"  {i}. [{path_str}] {error['message']}")
            else:
                lines.append(f"  {i}. {error['message']}")

        return "\n".join(lines)


# Global validator instance for convenience
_default_validator: SchemaValidator | None = None


def get_default_validator() -> SchemaValidator:
    """Get or create the default global schema validator.

    Returns:
        The global SchemaValidator instance.

    Example:
        >>> from transcription.schema.validator import get_default_validator
        >>> validator = get_default_validator()
        >>> validator.validate(data, "transcript-v2")
    """
    global _default_validator
    if _default_validator is None:
        _default_validator = SchemaValidator()
    return _default_validator


def validate_data(
    data: dict[str, Any] | str,
    schema_name: str,
    raise_on_error: bool = True,
) -> bool:
    """Convenience function to validate data against a schema.

    Args:
        data: The data to validate, either as a dict or JSON string.
        schema_name: The name of the schema to validate against.
        raise_on_error: If True, raises SchemaValidationError on failure.

    Returns:
        True if validation passes, False if validation fails and
        raise_on_error is False.

    Raises:
        SchemaNotFoundError: If the schema does not exist.
        SchemaValidationError: If validation fails and raise_on_error is True.
        SchemaError: If the data cannot be parsed.

    Example:
        >>> from transcription.schema.validator import validate_data
        >>> data = {"schema_version": 2, "file": "test.wav", "language": "en", "segments": []}
        >>> validate_data(data, "transcript-v2")
    """
    validator = get_default_validator()
    return validator.validate(data, schema_name, raise_on_error=raise_on_error)
