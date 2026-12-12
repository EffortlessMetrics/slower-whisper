"""Exercise the same file readers from both public APIs and the CLI."""

from __future__ import annotations

import builtins
import json
import sys

import pytest

from transcription import EnrichmentConfig, TranscriptionConfig
from transcription.cli import main
from transcription.exceptions import ConfigurationError


@pytest.mark.parametrize("suffix", [".yaml", ".YML"])
def test_yaml_merges_before_explicit_overrides(tmp_path, monkeypatch, suffix):
    pytest.importorskip("yaml")
    path = tmp_path / f"profile{suffix}"
    path.write_text(
        'model: tiny\ndevice: cpu\nword_timestamps: true\nlanguage: "no"\n', encoding="utf-8"
    )
    monkeypatch.setenv("CUSTOM_DEVICE", "cuda")
    monkeypatch.setenv("CUSTOM_COMPUTE_TYPE", "float32")
    monkeypatch.setenv("CUSTOM_LANGUAGE", "fr")
    config = TranscriptionConfig.from_sources(
        env_prefix="CUSTOM_", config_file=path, word_timestamps=False
    )
    assert config.model == "tiny"
    assert config.device == "cpu"
    assert config.compute_type == "float32"
    assert config.language == "no"
    assert not config.word_timestamps

    path.write_text("enable_emotion: false\nmax_workers: 4\nuse_cache: false\n", encoding="utf-8")
    monkeypatch.setenv("CUSTOM_USE_CACHE", "1")
    enrich = EnrichmentConfig.from_sources(
        env_prefix="CUSTOM_",
        config_file=path,
        max_workers=2,
    )
    assert not enrich.enable_emotion and not enrich.use_cache
    assert enrich.max_workers == 2


@pytest.mark.parametrize("config", [TranscriptionConfig, EnrichmentConfig])
@pytest.mark.parametrize("contents", ["", "- first\n- second", "7: value", "false", "null"])
def test_yaml_requires_one_mapping_with_text_keys(tmp_path, config, contents):
    pytest.importorskip("yaml")
    path = tmp_path / "settings.yml"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match="string-keyed mapping"):
        config.from_file(path)


def test_yaml_boolean_is_not_a_language_code(tmp_path):
    pytest.importorskip("yaml")
    path = tmp_path / "settings.yaml"
    path.write_text("language: no\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Quote language codes"):
        TranscriptionConfig.from_file(path)


@pytest.mark.parametrize("action", ["transcribe", "enrich"])
def test_cli_reports_a_yaml_parse_error_before_starting_work(tmp_path, action, capsys):
    pytest.importorskip("yaml")
    path = tmp_path / "bad.yaml"
    path.write_text("device: [cpu\n", encoding="utf-8")
    project = tmp_path / "empty"
    assert main([action, "--config", str(path), "--root", str(project)]) == 1
    output = capsys.readouterr()
    assert "Invalid YAML" in output.err and str(path) in output.err and "line" in output.err
    assert not output.out and not project.exists()


@pytest.mark.parametrize("config", [TranscriptionConfig, EnrichmentConfig])
def test_json_needs_no_yaml_installation(tmp_path, monkeypatch, config):
    monkeypatch.setitem(sys.modules, "yaml", None)
    path = tmp_path / "extensionless"
    path.write_text('{"device": "cpu"}', encoding="utf-8")
    assert config.from_file(path).device == "cpu"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError, match="Invalid JSON"):
        config.from_file(path)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        config.from_file(path)

    yaml_path = tmp_path / "settings.yaml"
    yaml_path.write_text("device: cpu\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires PyYAML"):
        config.from_file(yaml_path)


def test_a_broken_yaml_dependency_is_not_reported_as_missing(tmp_path, monkeypatch):
    original = builtins.__import__

    def broken(name, *args, **kwargs):
        if name == "yaml":
            raise ModuleNotFoundError("nested import failed", name="other")
        return original(name, *args, **kwargs)

    path = tmp_path / "settings.yaml"
    path.write_text("device: cpu\n", encoding="utf-8")
    monkeypatch.setattr(builtins, "__import__", broken)
    with pytest.raises(ModuleNotFoundError, match="nested import failed"):
        EnrichmentConfig.from_file(path)


@pytest.mark.parametrize("value", [False, "0.75", -0.5, float("inf"), float("nan")])
def test_pause_threshold_rejects_invalid_or_nonfinite_values(tmp_path, value):
    with pytest.raises(ConfigurationError, match="pause_threshold"):
        EnrichmentConfig(pause_threshold=value)
    path = tmp_path / "turns.json"
    path.write_text(json.dumps({"pause_threshold": value}), encoding="utf-8")
    with pytest.raises(ValueError, match="pause_threshold"):
        EnrichmentConfig.from_file(path)


def test_yaml_and_environment_reject_nonfinite_pauses(tmp_path, monkeypatch):
    monkeypatch.setenv("CUSTOM_PAUSE_THRESHOLD", "nan")
    with pytest.raises(ValueError, match="CUSTOM_PAUSE_THRESHOLD"):
        EnrichmentConfig.from_env("CUSTOM_")
    pytest.importorskip("yaml")
    path = tmp_path / "turns.yaml"
    path.write_text("pause_threshold: .inf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="pause_threshold must be finite"):
        EnrichmentConfig.from_file(path)
