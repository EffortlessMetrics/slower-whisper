"""Read one JSON or YAML configuration mapping for either pipeline stage."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from typing import Any


def _read_yaml(text: str, path: Path) -> Any:
    try:
        yaml = import_module("yaml")
    except ModuleNotFoundError as exc:
        if exc.name != "yaml":
            raise
        raise ValueError(
            "YAML configuration requires PyYAML. Install PyYAML or supply a JSON file."
        ) from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        location = f" at line {mark.line + 1}, column {mark.column + 1}" if mark else ""
        raise ValueError(f"Invalid YAML in configuration file {path}{location}") from exc


def read_config_file(path: str | Path) -> dict[str, Any]:
    """Preserve the JSON interface for every suffix except .yaml and .yml."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Configuration file not found: {source}")

    text = source.read_text(encoding="utf-8")
    if source.suffix.lower() in {".yaml", ".yml"}:
        data = _read_yaml(text, source)
        if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
            raise ValueError(
                f"YAML configuration file {source} must contain a string-keyed mapping"
            )
        return data

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise json.JSONDecodeError(
            f"Invalid JSON in configuration file {source}: {exc.msg}", exc.doc, exc.pos
        ) from exc

    if not isinstance(data, dict):
        raise ValueError(
            f"Configuration file must contain a JSON object, got {type(data).__name__}"
        )
    return data
