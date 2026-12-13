"""Derive package metadata once from the committed version and the release channel."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

STABLE = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)")
CANDIDATE = re.compile(r"candidate-([1-9]\d*)-([1-9]\d{0,3})")


def build_identity(version: str, channel: str, ref: str, run_id: int, attempt: int) -> str:
    if run_id < 1 or not 1 <= attempt <= 9999:
        raise ValueError("Invalid workflow run or attempt")
    if channel not in {"qualification", "candidate", "release"}:
        raise ValueError("Unexpected publication channel")
    if channel != "qualification" and not STABLE.fullmatch(version):
        raise ValueError("Expected a canonical X.Y.Z project version")
    if channel == "release":
        if ref != f"refs/tags/v{version}":
            raise ValueError(f"Release tag must be v{version}")
        channel = f"release-{version}"
    return f"{channel}-{run_id}-{attempt}"


def artifact_version(project_version: str, build_id: str) -> str:
    """Attempt width prevents (run 1, attempt 23) colliding with (run 12, attempt 3)."""
    if build_id.startswith("candidate-"):
        match = CANDIDATE.fullmatch(build_id)
        if not match or not STABLE.fullmatch(project_version):
            raise ValueError("Invalid release candidate identity")
        run, attempt = match.groups()
        return f"{project_version}rc{run}{int(attempt):04d}"
    return project_version


def locked_project(lock: dict[str, Any], name: str, version: str) -> dict[str, Any]:
    """Identify the root of this single-project lock before stamping or accepting it."""
    roots = [
        p
        for p in lock.get("package", [])
        if isinstance(p, dict) and p.get("source") == {"editable": "."}
    ]
    if len(roots) != 1 or (roots[0].get("name"), roots[0].get("version")) != (name, version):
        raise ValueError("Expected one matching project in uv.lock")
    return roots[0]


def _candidate_lock(text: str, name: str, base: str, version: str) -> str:
    """Change only the root package, preserving dependency pins and the resolved cutoff."""
    expected = tomllib.loads(text)
    locked_project(expected, name, base)["version"] = version
    prefix = f'\nname = "{name}"\nversion = '
    updated = text.replace(f'{prefix}"{base}"\n', f'{prefix}"{version}"\n')
    if tomllib.loads(updated) != expected:
        raise ValueError("Could not set just the project version in uv.lock")
    return updated


def prepare_metadata(path: Path, project_version: str, build_id: str) -> str:
    """Edit only the disposable build copy and require all other TOML data to be unchanged."""
    text = path.read_text(encoding="utf-8")
    parsed = tomllib.loads(text)
    if parsed["project"]["version"] != project_version:
        raise ValueError("Source tree version differs from the candidate checkout")
    version = artifact_version(project_version, build_id)
    if version != project_version:
        updated, count = re.subn(
            rf'(?m)^version = "{re.escape(project_version)}"$', f'version = "{version}"', text
        )
        parsed["project"]["version"] = version
        if count != 1 or tomllib.loads(updated) != parsed:
            raise ValueError("Could not set just the project version")
        lock = path.with_name("uv.lock")
        locked = _candidate_lock(
            lock.read_text(encoding="utf-8"), parsed["project"]["name"], project_version, version
        )
        path.write_text(updated, encoding="utf-8")
        lock.write_text(locked, encoding="utf-8")
    return version
