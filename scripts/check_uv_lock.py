"""Check the release age evidence for every locked registry distribution, offline."""

from __future__ import annotations

import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

COOLDOWN = timedelta(days=14)
LOCK_HELP = (
    "For an updater proposal, run ./scripts/regenerate-requirements.sh --refresh-lock. "
    "See docs/DEV_ENV_NIX.md for targeted resolution."
)


def _timestamp(value: Any, field: str) -> datetime:
    if isinstance(value, str) and value.endswith("Z"):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError(f"Expected a UTC timestamp for {field}")


def validate(settings: dict[str, Any], lock: dict[str, Any], now: datetime) -> int:
    """Check both the moving project policy and the concrete cutoff for this graph."""
    if settings.get("required-version") != ">=0.9.17":
        raise ValueError("Expected required-version >=0.9.17 for relative cutoffs")
    options = lock.get("options", {})
    if settings.get("exclude-newer") != "14 days" or options.get("exclude-newer-span") != "P14D":
        raise ValueError("Expected a relative 14 day exclude-newer in both project and lock")
    cutoff = _timestamp(options.get("exclude-newer"), "exclude-newer")
    # Some newer uv releases emit a compatibility placeholder for relative spans.
    if cutoff.year == 1 or cutoff + COOLDOWN > now:
        raise ValueError(f"Missing or too recent resolved exclude-newer. {LOCK_HELP}")

    overrides = settings.get("exclude-newer-package", {})
    if not isinstance(overrides, dict) or overrides != options.get("exclude-newer-package", {}):
        raise ValueError("Project and lock disagree on exclude-newer-package")
    limits = {}
    for name, timestamp in overrides.items():
        limit = _timestamp(timestamp, f"exclude-newer-package.{name}")
        if not cutoff < limit <= cutoff + COOLDOWN:
            raise ValueError(f"Expired or future exclude-newer-package for {name}")
        limits[name] = limit

    checked = 0
    used = set()
    for package in lock.get("package", []):
        if "registry" not in package["source"]:
            continue
        name = package["name"]
        artifacts = list(package.get("wheels", []))
        if "sdist" in package:
            artifacts.append(package["sdist"])
        if not artifacts:
            raise ValueError(f"Missing distribution upload-time evidence for {name}")
        for artifact in artifacts:
            uploaded = _timestamp(artifact.get("upload-time"), f"{name} upload-time")
            if uploaded > limits.get(name, cutoff):
                raise ValueError(f"Distribution for {name} exceeds its upload cutoff")
            if uploaded > cutoff:
                used.add(name)
            checked += 1
    if used != limits.keys():
        raise ValueError("Remove unused exclude-newer-package entries")
    if not checked:
        raise ValueError("The lock contains no registry distributions")
    return checked


def check(root: Path) -> int:
    """Read the repository files directly so this check needs no third-party packages."""
    if (root / "uv.toml").exists():
        raise ValueError("uv.toml would take precedence over the project policy")
    with (root / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)
    with (root / "uv.lock").open("rb") as stream:
        lock = tomllib.load(stream)
    return validate(project.get("tool", {}).get("uv", {}), lock, datetime.now(UTC))


if __name__ == "__main__":
    try:
        total = check(Path(__file__).resolve().parents[1])
    except ValueError as error:
        raise SystemExit(str(error)) from error
    print(f"Verified upload times for {total} locked distributions.")
