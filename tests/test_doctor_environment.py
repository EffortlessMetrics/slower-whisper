"""Keep installed diagnostics useful with partial or offline model caches."""

import sys
import tomllib
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest

from transcription import telemetry
from transcription.telemetry import CheckStatus

WHISPER = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
EMOTION = ("config.json", "model.safetensors", "preprocessor_config.json")


def test_doctor_bounds_follow_the_packaged_requirements():
    metadata = Path(__file__).resolve().parents[1] / "pyproject.toml"
    project = tomllib.loads(metadata.read_text())["project"]
    assert project["requires-python"] == ">=3.12,<3.15"
    assert "numpy>=2,<2.6" in project["optional-dependencies"]["enrich-basic"]


@pytest.mark.parametrize(
    "major,minor,supported",
    [(3, 11, False), (3, 12, True), (3, 14, True), (3, 15, False), (4, 0, False)],
)
def test_python_support(monkeypatch, major, minor, supported):
    version = SimpleNamespace(major=major, minor=minor, micro=0)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "version_info", version)
        check = telemetry._check_python_version()
    assert check.status == (CheckStatus.PASS if supported else CheckStatus.FAIL)
    assert check.details["version"] == f"{major}.{minor}.0"
    if not supported:
        assert ">=3.12,<3.15" in check.message


@pytest.mark.parametrize(
    "version,supported",
    [("1.26.4", False), ("2.0.0", True), ("2.5.5", True), ("2.6.0", False), ("3.0.0", False)],
)
def test_numpy_range_is_specific_to_enrichment(monkeypatch, version, supported):
    monkeypatch.setattr(numpy, "__version__", version)
    check = telemetry._check_numpy_version()
    assert check.status == (CheckStatus.PASS if supported else CheckStatus.WARN)
    assert check.details["version"] == version
    if not supported:
        assert "enrichment" in check.message and ">=2,<2.6" in check.message


def test_missing_numpy(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    assert telemetry._check_numpy_version().status == CheckStatus.FAIL


def test_required_checks_cover_the_base_install(monkeypatch):
    monkeypatch.setattr(telemetry, "import_module", lambda name: object())
    monkeypatch.setattr(metadata, "version", lambda package: "installed")
    check = telemetry._check_required_deps()
    assert check.status == CheckStatus.PASS
    assert set(check.details["versions"]) == {
        "faster-whisper",
        "typing-extensions",
        "jsonschema",
        "numpy",
        "ctranslate2",
    }


def test_missing_validation_dependency_is_reported(monkeypatch):
    def load(name):
        if name == "jsonschema":
            raise ImportError

    monkeypatch.setattr(telemetry, "import_module", load)
    monkeypatch.setattr(metadata, "version", lambda package: "installed")
    check = telemetry._check_required_deps()
    assert check.status == CheckStatus.FAIL
    assert check.details["missing"] == ["jsonschema"]


@pytest.mark.parametrize("installed", [True, False])
def test_diarization_checks_the_distribution_without_importing_it(monkeypatch, installed):
    def probe(name):
        assert not name.startswith("pyannote")
        raise ImportError

    def version(name):
        assert name == "pyannote-audio"
        if not installed:
            raise metadata.PackageNotFoundError(name)
        return "4.0.3"

    monkeypatch.setattr(telemetry, "import_module", probe)
    monkeypatch.setattr(metadata, "version", version)
    check = telemetry._check_optional_deps()
    if installed:
        assert check.status == CheckStatus.PASS
        assert check.details["available"]["pyannote-audio"]["version"] == "4.0.3"
    else:
        assert check.status == CheckStatus.WARN
        assert "pyannote-audio (diarization)" in check.details["missing"]


@pytest.fixture
def root(tmp_path, monkeypatch):
    cache = tmp_path / "models"
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    return cache


def snapshot(directory, name, *files, revision="first"):
    path = directory / f"models--vendor--{name}" / "snapshots" / revision
    path.mkdir(parents=True)
    for file in files:
        (path / file).write_bytes(b"fixture")
    return path


def test_doctor_does_not_create_an_absent_cache(root):
    check = telemetry._check_model_cache()
    assert check.status == CheckStatus.WARN
    assert not root.exists()


def test_doctor_does_not_count_locks_fragments_or_split_revisions(root):
    whisper = root / "whisper"
    (whisper / ".locks").mkdir(parents=True)
    (whisper / "info").touch()
    snapshot(whisper, "partial", "config.json", "model.bin.incomplete")
    snapshot(whisper, "split", "config.json", "model.bin")
    snapshot(whisper, "split", *WHISPER[2:], revision="second")
    empty = snapshot(whisper, "empty", *WHISPER)
    (empty / "model.bin").write_bytes(b"")
    linked = snapshot(whisper, "dangling", *WHISPER[1:])
    (linked / "config.json").symlink_to(linked / "unavailable")
    snapshot(root / "emotion", "missing-weights", "config.json", "preprocessor_config.json")
    snapshot(root.parent / "hub", "unrelated", "config.json")
    check = telemetry._check_model_cache()
    assert check.status == CheckStatus.WARN
    assert check.details.get("whisper_models", []) == []
    assert check.details.get("hf_models_count", 0) == 0


def test_doctor_counts_each_repository_once_and_preserves_symlinks(root):
    whisper = root / "whisper"
    first = snapshot(whisper, "first", *WHISPER)
    snapshot(whisper, "first", *WHISPER, revision="second")
    second = snapshot(whisper, "last", *WHISPER[:3])
    (second / "vocabulary.json").symlink_to(first / "vocabulary.txt")
    snapshot(root / "emotion", "tone", *EMOTION)
    check = telemetry._check_model_cache()
    assert check.status == CheckStatus.PASS
    assert check.details["whisper_models"] == ["models--vendor--first", "models--vendor--last"]
    assert check.details["emotion_models"] == ["models--vendor--tone"]
    assert "3" in check.message.split()


def test_separate_hub_cache_does_not_imply_whisper_is_installed(root):
    snapshot(root.parent / "hub", "other", "model.safetensors")
    snapshot(root.parent / "hub", "another", "pytorch_model.bin")
    snapshot(root / "diarization", "embed", "pytorch_model.bin")
    check = telemetry._check_model_cache()
    assert check.details["hf_models_count"] == 2
    assert check.details["diarization_models_count"] == 1
    assert check.status == CheckStatus.WARN
    assert "Whisper" in check.message
