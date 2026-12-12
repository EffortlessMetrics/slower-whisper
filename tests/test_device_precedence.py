"""Verify the precision requested by the CLI, the startup banner and the pipeline agree."""

from __future__ import annotations

import json

import pytest

from transcription import TranscriptionConfig, cli, device, pipeline


@pytest.mark.parametrize(
    ("env", "file", "flags", "gpu", "requested", "actual", "precision"),
    [
        ({}, {}, [], True, "auto", "cuda", "float16"),
        ({}, {}, [], False, "auto", "cpu", "int8"),
        ({"device": "cpu"}, {}, [], True, "cpu", "cpu", "int8"),
        ({"device": "cpu"}, {"device": "cuda"}, [], True, "cuda", "cuda", "float16"),
        ({"device": "cpu"}, {}, ["--device", "auto"], True, "auto", "cuda", "float16"),
        ({}, {"device": "cuda"}, ["--device", "cpu"], True, "cpu", "cpu", "int8"),
        ({"compute_type": "float32"}, {"device": "cpu"}, [], True, "cpu", "cpu", "float32"),
        (
            {"compute_type": "int8"},
            {"compute_type": "FLOAT32"},
            [],
            True,
            "auto",
            "cuda",
            "float32",
        ),
        ({"compute_type": "int8"}, {"compute_type": "auto"}, [], True, "auto", "cuda", "float16"),
        ({"compute_type": "int8"}, {}, ["--compute-type", "auto"], True, "auto", "cuda", "float16"),
        ({}, {"compute_type": "float32"}, [], False, "auto", "cpu", "float32"),
        ({}, {"compute_type": "float16"}, [], False, "auto", "cpu", "int8"),
        ({"device": "cuda", "compute_type": "int8_float16"}, {}, [], False, "cuda", "cpu", "int8"),
        ({}, {}, ["--device", "auto", "--compute-type", "auto"], False, "auto", "cpu", "int8"),
        (
            {},
            {"compute_type": "int8"},
            ["--compute-type", "float32"],
            False,
            "auto",
            "cpu",
            "float32",
        ),
    ],
)
def test_cli_uses_merged_settings(
    tmp_path, monkeypatch, capsys, env, file, flags, gpu, requested, actual, precision
):
    for key in ("device", "compute_type"):
        monkeypatch.delenv("SLOWER_WHISPER_" + key.upper(), raising=False)
    for key, value in env.items():
        monkeypatch.setenv("SLOWER_WHISPER_" + key.upper(), value)
    monkeypatch.setattr(device, "_detect_ctranslate2_cuda", lambda: (gpu, int(gpu), None))
    calls = []
    resolutions = []

    def resolve(choice, **kwargs):
        resolutions.append(choice)
        return device.resolve_device(choice, **kwargs)

    def record(cfg, diarization_config):
        calls.append((cfg.asr, diarization_config))
        return pipeline.PipelineBatchResult(0, 0, 0, 0, 0, 0.0, 0.0)

    monkeypatch.setattr(cli, "resolve_device", resolve)
    monkeypatch.setattr(pipeline, "run_pipeline", record)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"word_timestamps": True, **file}), encoding="utf-8")
    assert cli.main(["transcribe", "--config", str(settings), *flags]) == 0
    output = capsys.readouterr()
    assert resolutions == [requested]
    assert "[Device]" not in output.out
    assert "[Device]" in output.err and actual.upper() in output.err
    assert f"compute_type={precision}" in output.err
    assert len(calls) == 1
    for config in calls[0]:
        assert (config.device, config.compute_type) == (actual, precision)
        assert config.word_timestamps


@pytest.mark.parametrize("reset", ["AUTO", "auto", None])
def test_file_can_reset_environment_precision_before_device_override(tmp_path, monkeypatch, reset):
    monkeypatch.setenv("CUSTOM_DEVICE", "cuda")
    monkeypatch.setenv("CUSTOM_COMPUTE_TYPE", "float32")
    settings = tmp_path / "config.json"
    settings.write_text(json.dumps({"compute_type": reset}), encoding="utf-8")
    cfg = TranscriptionConfig.from_sources(
        env_prefix="CUSTOM_",
        config_file=settings,
        device="cpu",
    )
    assert cfg.compute_type == "int8"
    assert cfg == TranscriptionConfig(device="cpu")


def test_dependent_chunk_defaults_are_applied_only_after_merging(tmp_path, monkeypatch):
    monkeypatch.setenv("CUSTOM_CHUNK_TARGET_DURATION_S", "80")
    settings = tmp_path / "config.json"
    settings.write_text('{"chunk_target_duration_s": 15}', encoding="utf-8")
    cfg = TranscriptionConfig.from_sources(env_prefix="CUSTOM_", config_file=settings)
    assert cfg.chunk_target_duration_s == 15
    assert cfg.chunk_max_duration_s == TranscriptionConfig().chunk_max_duration_s


def test_file_rejects_text_instead_of_a_boolean_switch(tmp_path):
    settings = tmp_path / "config.json"
    settings.write_text('{"enable_chunking": "false"}', encoding="utf-8")
    with pytest.raises(ValueError, match="enable_chunking"):
        TranscriptionConfig.from_sources(config_file=settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("chunk_target_duration_s", True),
        ("chunk_max_duration_s", "long"),
        ("chunk_pause_split_threshold_s", None),
        ("chunk_target_tokens", False),
        ("chunk_target_tokens", 1.5),
    ],
)
def test_mistyped_chunk_settings_identify_the_bad_field(tmp_path, name, value):
    settings = tmp_path / "config.json"
    settings.write_text(json.dumps({name: value}), encoding="utf-8")
    with pytest.raises(ValueError, match=name):
        TranscriptionConfig.from_file(settings)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_cli_rejects_nonfinite_chunk_duration_before_writing(tmp_path, capsys, value):
    root = tmp_path / "output"
    args = ["transcribe", "--root", str(root), f"--chunk-target-duration-s={value}"]
    assert cli.main(args) == 1
    assert "chunk_target_duration_s must be finite" in capsys.readouterr().err
    assert not root.exists()
