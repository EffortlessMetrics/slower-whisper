from __future__ import annotations

import os
import subprocess
import sys

from transcription.cache import CachePaths, configure_global_cache_env


def test_cachepaths_from_env_and_ensure_dirs(tmp_path):
    env = {
        "SLOWER_WHISPER_CACHE_ROOT": str(tmp_path / "root"),
        "HF_HOME": str(tmp_path / "custom_hf"),
        "TORCH_HOME": str(tmp_path / "custom_torch"),
    }

    paths = CachePaths.from_env(env)

    assert paths.root == tmp_path / "root"
    assert paths.hf_home == tmp_path / "custom_hf"
    assert paths.torch_home == tmp_path / "custom_torch"
    assert paths.whisper_root == paths.root / "whisper"
    assert paths.emotion_root == paths.root / "emotion"
    assert paths.diarization_root == paths.root / "diarization"
    assert paths.samples_root == paths.root / "samples"
    assert paths.benchmarks_root == paths.root / "benchmarks"

    created = paths.ensure_dirs()
    for path in [
        created.root,
        created.hf_home,
        created.torch_home,
        created.whisper_root,
        created.emotion_root,
        created.diarization_root,
        created.samples_root,
        created.benchmarks_root,
    ]:
        assert path.exists()
        assert path.is_dir()


def test_configure_global_cache_env_idempotent(tmp_path):
    """Configure env once, then ensure reconfiguration does not override user values."""

    env: dict[str, str] = {"SLOWER_WHISPER_CACHE_ROOT": str(tmp_path / "cache")}
    paths = configure_global_cache_env(env)

    assert env["HF_HOME"] == str(paths.hf_home)
    assert env["TORCH_HOME"] == str(paths.torch_home)
    assert env["HF_HUB_CACHE"] == str(paths.hf_home / "hub")

    # Subsequent calls should not clobber user overrides
    env["HF_HOME"] = "custom_hf_path"
    configure_global_cache_env(env)
    assert env["HF_HOME"] == "custom_hf_path"

    assert paths.whisper_root.is_dir()


def test_cache_defaults_are_local_to_the_supplied_mapping(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "caller"))
    for name in ("one", "two"):
        env = {"SLOWER_WHISPER_CACHE_ROOT": str(tmp_path / name)}
        paths = configure_global_cache_env(env, create_dirs=False)
        assert env["HF_HOME"] == str(tmp_path / name / "hf")
        assert not paths.root.exists()
    assert CachePaths.from_env({}).root != tmp_path / "caller"


def test_import_and_version_do_not_require_a_writable_cache(tmp_path):
    # A regular file as the parent also prevents directory creation when run as root.
    blocked = tmp_path / "no-write"
    blocked.touch()
    env = {**os.environ, "SLOWER_WHISPER_CACHE_ROOT": str(blocked / "cache")}
    command = "import transcription, slower_whisper; print(transcription.__version__)"
    imported = subprocess.run(
        [sys.executable, "-c", command],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    version = subprocess.run(
        [sys.executable, "-m", "transcription.cli", "--version"],
        env=env,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert imported.stdout.strip() and version.stdout.strip().endswith(imported.stdout.strip())
    assert blocked.is_file()
