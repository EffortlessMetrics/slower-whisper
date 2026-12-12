"""Keep the pip snapshots, the project lock and the local check in agreement."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import sync_requirements as exports


@pytest.fixture
def project(tmp_path, monkeypatch):
    if not shutil.which("uv"):
        pytest.skip("Needs the project resolver")
    monkeypatch.setenv("UV_OFFLINE", "1")
    for name in ("pyproject.toml", "uv.lock", *exports.PROFILES):
        shutil.copyfile(exports.ROOT / name, tmp_path / name)
    return tmp_path


def snapshot(root):
    return {path.name: path.read_bytes() for path in root.iterdir() if path.is_file()}


def test_actual_exports_detect_mismatched_and_missing_snapshots(project):
    original = snapshot(project)
    exports.sync(project, check_only=True)
    assert snapshot(project) == original

    for name in exports.PROFILES:
        path = project / name
        path.write_bytes(original[name] + b"unrelated==1\n")
        with pytest.raises(ValueError, match=name):
            exports.sync(project, check_only=True)
        assert path.read_bytes().endswith(b"unrelated==1\n")
        path.write_bytes(original[name])

    (project / "requirements.txt").unlink()
    with pytest.raises(ValueError, match="Stale requirements.txt"):
        exports.sync(project, check_only=True)
    exports.sync(project)
    exports.sync(project, check_only=True)
    for name in exports.PROFILES:
        assert (project / name).read_bytes().splitlines()[2:] == original[name].splitlines()[2:]
    assert (project / "uv.lock").read_bytes() == original["uv.lock"]
    timestamps = {name: (project / name).stat().st_mtime_ns for name in original}
    exports.sync(project)
    assert {name: (project / name).stat().st_mtime_ns for name in original} == timestamps


def test_invalid_destination_preserves_previous_exports(project):
    (project / "requirements-base.txt").write_text("keep me\n")
    target = project / "requirements-dev.txt"
    target.unlink()
    target.mkdir()
    original = snapshot(project)
    with pytest.raises(OSError):
        exports.sync(project)
    assert snapshot(project) == original


def test_failed_last_export_does_not_publish_partial_files(project, monkeypatch):
    (project / "requirements-base.txt").write_text("earlier pin\n")
    original = snapshot(project)
    execute = exports._uv

    def fail_last(root, *args):
        if args[-2:] == ("-o", "requirements-dev.txt"):
            raise subprocess.CalledProcessError(1, "uv")
        return execute(root, *args)

    monkeypatch.setattr(exports, "_uv", fail_last)
    with pytest.raises(subprocess.CalledProcessError):
        exports.sync(project)
    assert snapshot(project) == original
    assert not list(project.glob(".requirements-*"))


@pytest.mark.parametrize("pinned", [True, False])
def test_refresh_uses_pinned_resolver_and_only_changes_provisional_lock(
    project, monkeypatch, pinned
):
    import re

    lock = project / "uv.lock"
    original = lock.read_text()
    provisional = re.sub(
        r'^exclude-newer = ".*?"',
        'exclude-newer = "0001-01-01T00:00:00Z"',
        original,
        count=1,
        flags=re.MULTILINE,
    )
    assert provisional != original
    lock.write_text(provisional)
    with pytest.raises(ValueError, match="--refresh-lock"):
        exports.sync(project, check_only=True)

    execute = exports._uv
    calls = []

    def simulate_resolver(root, *args):
        if args == ("--version",):
            return b"uv 0.9.17" if pinned else b"uv 0.12.23"
        if args[-2:] == ("lock", "--refresh"):
            assert root != project
            calls.append(args)
            (root / "uv.lock").write_text(original)
            return b""
        return execute(root, *args)

    monkeypatch.setattr(exports, "_uv", simulate_resolver)
    exports.sync(project, refresh=True)
    expected = () if pinned else ("run", "--no-project", "--with", "uv==0.9.17", "--", "uv")
    assert calls == [(*expected, "lock", "--refresh")]
    assert lock.read_text() == original
    exports.sync(project, check_only=True)


@pytest.mark.parametrize("profile", [exports.ALL, *exports.PROFILES.values()])
def test_refresh_never_substitutes_another_graph(project, monkeypatch, profile):
    original = snapshot(project)
    execute = exports._uv

    def change_graph(root: Path, *args: str):
        if args[-2:] == ("lock", "--refresh"):
            return b""
        if root != project and args == ("export", "--frozen", "--no-header", *profile):
            return b"unexpected==1\n"
        return execute(root, *args)

    monkeypatch.setattr(exports, "_uv", change_graph)
    with pytest.raises(ValueError, match="install graph"):
        exports.sync(project, refresh=True)
    assert snapshot(project) == original


def test_never_resolve_during_check_or_with_a_shadow_config(tmp_path):
    with pytest.raises(ValueError, match="read-only"):
        exports.sync(tmp_path, check_only=True, refresh=True)
    (tmp_path / "uv.toml").write_text("")
    with pytest.raises(ValueError, match="precedence"):
        exports.sync(tmp_path, refresh=True)
