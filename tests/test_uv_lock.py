"""The checked-in graph and the updater follow the same release age policy."""

from __future__ import annotations

import copy
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from scripts.check_uv_lock import check, validate

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 2, 1, tzinfo=UTC)


@pytest.fixture
def graph():
    settings = {"required-version": ">=0.9.17", "exclude-newer": "14 days"}
    package = {
        "name": "example",
        "source": {"registry": "https://pypi.org/simple"},
        "sdist": {"upload-time": "2026-01-16T13:07:01Z"},
        "wheels": [{"upload-time": "2026-01-17T22:00:01Z"}],
    }
    return settings, {
        "options": {"exclude-newer": "2026-01-18T00:00:00Z", "exclude-newer-span": "P14D"},
        "package": [package, {"name": "local", "source": {"editable": "."}}],
    }


def test_repository_resolution_and_updater():
    assert check(ROOT) > 0
    config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text())
    updates = {(item["package-ecosystem"], item["directory"]): item for item in config["updates"]}
    assert ("pip", "/") not in updates
    for ecosystem in ("uv", "github-actions"):
        assert updates[(ecosystem, "/")]["cooldown"]["default-days"] == 14
    assert set(updates[("uv", "/")]["exclude-paths"]) == {
        path.name for path in ROOT.glob("requirements*.txt")
    }


def test_local_uv_config_cannot_shadow_the_project(tmp_path):
    (tmp_path / "uv.toml").write_text("")
    with pytest.raises(ValueError, match="precedence"):
        check(tmp_path)


def test_no_locked_files_is_not_a_policy_pass(graph):
    settings, lock = graph
    lock["package"] = []
    with pytest.raises(ValueError, match="no registry distributions"):
        validate(settings, lock, NOW)
    lock["package"] = [{"source": {"registry": "https://pypi.org/simple"}, "name": "absent"}]
    with pytest.raises(ValueError, match="absent"):
        validate(settings, lock, NOW)


def test_all_distribution_times_are_checked(graph):
    settings, lock = graph
    assert validate(settings, lock, NOW) == 2
    lock["package"][0]["wheels"].append({"upload-time": "2026-01-18T00:00:00.001Z"})
    with pytest.raises(ValueError, match="example"):
        validate(settings, lock, NOW)


@pytest.mark.parametrize("field", ["exclude-newer", "required-version"])
def test_project_cannot_silently_drop_the_policy(graph, field):
    settings, lock = graph
    settings.pop(field)
    with pytest.raises(ValueError, match=field):
        validate(settings, lock, NOW)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("exclude-newer-span", None),
        ("exclude-newer-span", "P1D"),
        ("exclude-newer", None),
        ("exclude-newer", "0001-01-01T00:00:00Z"),
        ("exclude-newer", "2026-01-19T00:00:00Z"),
        ("exclude-newer", "2026-01-18"),
    ],
)
def test_missing_or_unresolved_cutoff(graph, field, value):
    settings, lock = graph
    lock["options"][field] = value
    with pytest.raises(ValueError, match="exclude-newer"):
        validate(settings, lock, NOW)


@pytest.mark.parametrize("field", ["sdist", "wheels"])
def test_missing_upload_evidence(graph, field):
    settings, lock = graph
    files = lock["package"][0]
    files[field] = {} if field == "sdist" else [{}]
    with pytest.raises(ValueError, match="upload-time"):
        validate(settings, lock, NOW)


def test_exception_matches_the_reviewed_package_and_cutoff_only(graph):
    settings, lock = graph
    package = lock["package"][0]
    package["sdist"]["upload-time"] = "2026-01-30T15:00:00Z"
    settings["exclude-newer-package"] = {"example": "2026-01-30T15:00:01Z"}
    with pytest.raises(ValueError, match="exclude-newer-package"):
        validate(settings, lock, NOW)
    lock["options"]["exclude-newer-package"] = settings["exclude-newer-package"].copy()
    assert validate(settings, lock, NOW) == 2
    lock["package"].append({**copy.deepcopy(package), "name": "other"})
    with pytest.raises(ValueError, match="other"):
        validate(settings, lock, NOW)
    lock["package"].pop()
    package["sdist"]["upload-time"] = "2026-01-30T15:00:02Z"
    with pytest.raises(ValueError, match="example"):
        validate(settings, lock, NOW)


@pytest.mark.parametrize("date", ["2026-02-02T00:00:00Z", "2026-01-17T00:00:00Z", "1 day"])
def test_exception_cannot_move_with_time_or_extend_past_resolution(graph, date):
    settings, lock = graph
    settings["exclude-newer-package"] = lock["options"]["exclude-newer-package"] = {"example": date}
    with pytest.raises(ValueError, match="exclude-newer-package"):
        validate(settings, lock, NOW)


def test_unused_override_needs_removing(graph):
    settings, lock = graph
    settings["exclude-newer-package"] = lock["options"]["exclude-newer-package"] = {
        "example": "2026-01-25T00:00:00Z"
    }
    with pytest.raises(ValueError, match="unused"):
        validate(settings, lock, NOW)
