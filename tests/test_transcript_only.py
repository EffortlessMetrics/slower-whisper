"""Transcripts can outlive recordings. Exercise the public entry points in that state."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest

from transcription import EnrichmentConfig, api, cli, writers
from transcription.cli_commands import preview
from transcription.device import ResolvedDevice
from transcription.exceptions import EnrichmentError
from transcription.models import Segment, Transcript
from transcription.pipeline import PipelineBatchResult

TEXT_FLAGS = [
    "--no-enable-prosody",
    "--no-enable-emotion",
    "--no-enable-categorical-emotion",
    "--enable-semantics",
    "--no-enable-speaker-analytics",
]


def save(root, name="call", *, audio=False):
    folder = root / "whisper_json"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    segment = Segment(0, 0, 1, "What is the price?")
    if audio:
        segment.audio_state = {"prosody": {"pitch": {"level": "low"}}}
    writers.write_json(Transcript(f"{name}.wav", "en", [segment]), path)
    return path


def unexpected(*args, **kwargs):
    pytest.fail("This operation requires only the transcript")


@pytest.mark.parametrize("audio", [False, True])
def test_cli_updates_metadata_then_skips_without_a_recording(tmp_path, monkeypatch, capsys, audio):
    path = save(tmp_path, audio=audio)
    before = path.read_bytes()
    state = writers.load_transcript_from_json(path).segments[0].audio_state
    monkeypatch.setattr(preview, "_duration", unexpected)
    monkeypatch.setattr(cli, "resolve_device", unexpected)
    monkeypatch.setattr("transcription.audio_enrichment.enrich_transcript_audio", unexpected)
    flags = ["--enable-semantics", "--no-enable-speaker-analytics"] if audio else TEXT_FLAGS
    command = ["enrich", "--root", str(tmp_path), "--device", "auto", *flags]

    assert cli.main([*command, "--dry-run"]) == 0
    report = capsys.readouterr().out
    assert "[metadata] whisper_json/call.json" in report
    assert "transcript only" in report and "unknown" not in report
    assert path.read_bytes() == before

    assert cli.main(command) == 0
    updated = writers.load_transcript_from_json(path)
    assert updated.annotations["semantic"]["keywords"] == ["price"]
    assert updated.segments[0].audio_state == state
    assert not (tmp_path / "input_audio").exists()
    previous = path.read_bytes(), path.stat().st_mtime_ns
    capsys.readouterr()

    assert cli.main([*command, "--dry-run"]) == 0
    assert "[skip] whisper_json/call.json" in capsys.readouterr().out
    assert cli.main(command) == 0
    assert "Skipped:" in capsys.readouterr().out
    assert (path.read_bytes(), path.stat().st_mtime_ns) == previous


def test_python_metadata_actions_do_not_need_a_waveform(tmp_path, monkeypatch):
    path = save(tmp_path)
    config = EnrichmentConfig(
        enable_prosody=False,
        enable_emotion=False,
        enable_turn_metadata=False,
        enable_speaker_stats=False,
        enable_semantic_annotator=True,
    )
    transcript = writers.load_transcript_from_json(path)
    monkeypatch.setattr("transcription.audio_enrichment.enrich_transcript_audio", unexpected)
    direct = api.enrich_transcript(transcript, tmp_path / "gone.wav", config)
    (batch,) = api.enrich_directory(tmp_path, config)
    assert batch.annotations == direct.annotations
    assert batch.annotations["semantic"]["risk_tags"] == ["pricing"]
    assert batch.segments[0].audio_state is None
    assert not (tmp_path / "input_audio").exists()
    assert api.enrich_directory(tmp_path, config)[0].annotations == batch.annotations

    config.skip_existing = False
    assert api.enrich_directory(tmp_path, config)[0].annotations == batch.annotations
    config.enable_prosody = True
    with pytest.raises(EnrichmentError, match="Audio file not found"):
        api.enrich_transcript(transcript, tmp_path / "gone.wav", config)
    with pytest.raises(EnrichmentError, match="Audio directory does not exist"):
        api.enrich_directory(tmp_path, config)


@pytest.mark.parametrize(
    "flag", ["--enable-prosody", "--enable-emotion", "--enable-categorical-emotion"]
)
def test_audio_pass_still_requires_a_regular_file(tmp_path, capsys, flag):
    path = save(tmp_path)
    before = path.read_bytes()
    (tmp_path / "input_audio" / "call.wav").mkdir(parents=True)
    command = ["enrich", "--root", str(tmp_path), *TEXT_FLAGS, flag]
    assert cli.main([*command, "--dry-run"]) == 1
    assert "Missing audio call.wav" in capsys.readouterr().out
    assert cli.main(command) == 1
    assert "Audio file not found" in capsys.readouterr().out
    assert path.read_bytes() == before


def test_partial_failure_suggests_a_valid_export_with_the_exact_path(tmp_path, capsys):
    project = tmp_path / "Sam's calls"
    failed = save(project, "a")
    original = failed.read_bytes()
    ready = save(project, "b demo", audio=True)
    command = ["enrich", "--root", str(project), "--enable-semantics"]
    assert cli.main(command) == 1
    lines = capsys.readouterr().out.splitlines()
    line = next(row for row in lines if "Export transcripts:" in row)
    suggestion = shlex.split(line.split("Export transcripts:", 1)[1])
    assert suggestion == ["slower-whisper", "export", str(ready), "--format", "csv"]
    assert cli.main(suggestion[1:]) == 0
    assert "What is the price?" in ready.with_suffix(".csv").read_text(encoding="utf-8")
    assert failed.read_bytes() == original


def test_transcription_hint_preserves_the_selected_project(tmp_path, monkeypatch, capsys):
    project = tmp_path / "Sam's calls"
    monkeypatch.setattr(
        "transcription.pipeline.run_pipeline",
        lambda *args, **kwargs: PipelineBatchResult(1, 1, 0, 0, 0, 0.0, 0.0),
    )
    assert cli.main(["transcribe", "--root", str(project), "--device", "cpu"]) == 0
    line = next(row for row in capsys.readouterr().out.splitlines() if "Run stage 2" in row)
    command = shlex.split(line.split("enrichment:", 1)[1])
    assert command == ["slower-whisper", "enrich", "--root", str(project)]
    assert Path(cli.build_parser().parse_args(command[1:]).root) == project


@pytest.mark.parametrize(
    ("device", "emotion", "probes"),
    [("auto", True, 1), ("auto", False, 0), ("cpu", True, 0)],
)
def test_enrichment_probes_only_once_for_an_automatic_emotion_batch(
    tmp_path, monkeypatch, capsys, device, emotion, probes
):
    calls = []
    measured = []

    def resolve(choice, backend):
        calls.append((choice, backend))
        return ResolvedDevice("cpu", "int8", "auto", fallback_reason="no test GPU")

    def enrich(transcript, wav, config):
        assert not config.enable_emotion or config.device == "cpu"
        measured.append(wav.name)
        return transcript

    monkeypatch.setattr(cli, "resolve_device", resolve)
    monkeypatch.setattr(api, "enrich_transcript", enrich)
    (tmp_path / "input_audio").mkdir()
    for name in ("first", "second"):
        save(tmp_path, name)
        (tmp_path / f"input_audio/{name}.wav").touch()

    flags = ["enrich", "--root", str(tmp_path), "--device", device, "--enable-prosody"]
    flags.append("--enable-emotion" if emotion else "--no-enable-emotion")
    assert cli.main(flags) == 0
    assert measured == ["first.wav", "second.wav"]
    assert calls == [("auto", "torch")] * probes
    assert capsys.readouterr().err.count("no test GPU") == probes


def test_partial_directory_reports_missing_audio_and_unreadable_json(tmp_path, caplog):
    ready = save(tmp_path, "ready", audio=True)
    missing = save(tmp_path, "missing")
    before = missing.read_bytes()
    broken = missing.with_name("broken.json")
    broken.write_bytes(b"{")
    config = EnrichmentConfig(
        enable_emotion=False, enable_turn_metadata=False, enable_speaker_stats=False
    )
    [result] = api.enrich_directory(tmp_path, config)
    assert result.file_name == "ready.wav"
    assert ready.is_file()
    assert "missing.json: Audio directory does not exist" in caplog.text
    assert "broken.json: Failed to load transcript" in caplog.text
    assert missing.read_bytes() == before and broken.read_bytes() == b"{"
