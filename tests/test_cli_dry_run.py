"""Use actual command parsing, media headers and transcript files in read-only previews."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from transcription import api, audio_io, cli, writers
from transcription.cli_commands import preview
from transcription.config import Paths
from transcription.models import Segment, Transcript


def _wav(path: Path, seconds: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        file.writeframes(b"\0\0" * int(seconds * 16_000))
    return path


def _json(paths: Paths, name: str, *, enriched=False, diarized=False) -> Path:
    paths.json_dir.mkdir(parents=True, exist_ok=True)
    segment = Segment(0, 0, 1, "Do we have a plan?")
    if enriched:
        segment.audio_state = {"prosody": {"pitch": {"level": "neutral"}}}
    transcript = Transcript(name + ".wav", "en", [segment])
    if diarized:
        transcript.meta = {"diarization": {"status": "success"}}
    destination = paths.json_dir / f"{name}.json"
    writers.write_json(transcript, destination)
    return destination


def _snapshot(root: Path):
    return {
        p.relative_to(root): (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
        for p in root.rglob("*")
    }


def _run(command, paths, capsys, *flags, code=0):
    before = _snapshot(paths.root)
    assert cli.main([command, "--root", str(paths.root), "--dry-run", *flags]) == code
    assert _snapshot(paths.root) == before
    return capsys.readouterr().out


@pytest.fixture
def paths(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail(
            "A read-only preview must not resolve devices, convert files, write results or infer"
        )

    monkeypatch.setattr(audio_io, "ensure_dirs", forbidden)
    monkeypatch.setattr(audio_io, "normalize_all", forbidden)
    monkeypatch.setattr(audio_io, "normalize_single", forbidden)
    monkeypatch.setattr(cli, "resolve_device", forbidden)
    monkeypatch.setattr(api, "enrich_transcript", forbidden)
    return Paths(tmp_path)


@pytest.mark.parametrize("command", ["transcribe", "enrich"])
def test_empty_root_stays_absent(command, tmp_path, capsys):
    root = tmp_path / "does-not-exist"
    result = _run(command, Paths(root), capsys)
    assert "Planned: 0" in result and "0.00 s" in result
    assert not root.exists()


@pytest.mark.parametrize("command", ["transcribe", "enrich"])
def test_preview_does_not_import_model_backends_or_create_a_cache(command, tmp_path):
    env = dict(os.environ, SLOWER_WHISPER_CACHE_ROOT=str(tmp_path / "missing-cache"))
    code = """
import sys
from transcription.cli import main
assert main([sys.argv[1],"--root",sys.argv[2],"--dry-run"]) == 0
assert not {"faster_whisper","torch","ctranslate2","transformers"}.intersection(sys.modules)
"""
    # Isolate this import check from the models imported by other pytest modules.
    result = subprocess.run(
        [sys.executable, "-c", code, command, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert list(tmp_path.iterdir()) == []


def test_discovery_uses_existing_and_future_wavs_once_in_order(paths, capsys):
    _wav(paths.raw_dir / "new input.wav", 1.5)
    prior = _wav(paths.raw_dir / "stale.wav", 3)
    current = _wav(paths.raw_dir / "current.wav", 2)
    _wav(paths.norm_dir / "stale.wav", 0.25)
    _wav(paths.norm_dir / "current.wav", 1)
    _wav(paths.norm_dir / "already normalized.wav", 0.5)
    os.utime(prior, (2_000_000_000, 2_000_000_000))
    os.utime(current, (1, 1))
    _json(paths, "current")
    out = _run("transcribe", paths, capsys)
    assert "[transcribe] input_audio/already normalized.wav" in out
    assert "[normalize + transcribe] raw_audio/new input.wav" in out
    assert "[skip] raw_audio/current.wav" in out
    assert (
        out.index("already normalized.wav") < out.index("current.wav") < out.index("new input.wav")
    )
    assert out.count("stale.wav") == 1
    assert "Planned: 3  Skipped: 1  Failed: 0" in out
    assert "Total estimated audio duration: 5.00 s" in out
    assert not paths.transcripts_dir.exists()
    again = _run("transcribe", paths, capsys, "--no-skip-existing")
    assert "Total estimated audio duration: 6.00 s" in again


def test_preview_respects_config_precedence_and_existing_upgrades(paths, capsys, monkeypatch):
    for name in ("done", "upgrade"):
        _wav(paths.norm_dir / f"{name}.wav", 2.25)
        _json(paths, name, diarized=name == "done")
    monkeypatch.setenv("SLOWER_WHISPER_SKIP_EXISTING_JSON", "false")
    cfg = paths.root / "config.json"
    cfg.write_text(json.dumps({"skip_existing_json": True, "enable_diarization": True}))
    out = _run("transcribe", paths, capsys, "--config", str(cfg))
    assert "[diarize] input_audio/upgrade.wav" in out
    assert "[skip] input_audio/done.wav" in out
    assert "2.25 s" in out
    out = _run("transcribe", paths, capsys, "--config", str(cfg), "--enable-chunking")
    assert "[diarize + chunk]" in out and "[chunk]" in out
    override = _run("transcribe", paths, capsys, "--config", str(cfg), "--no-skip-existing-json")
    assert override.count("[transcribe]") == 2


def test_preview_catches_failures_and_continues(paths, capsys):
    _wav(paths.norm_dir / "bad.wav", 1)
    _json(paths, "bad").write_text("{")
    _wav(paths.norm_dir / "ok.wav", 1.5)
    _json(paths, "ok")
    _json(paths, "missing")
    result = _run("transcribe", paths, capsys, code=1)
    assert "Cannot reuse bad.json" in result and "Failed: 1" in result
    assert "Planned: 2" in _run("transcribe", paths, capsys, "--no-skip-existing-json")
    result = _run("enrich", paths, capsys, code=1)
    assert "Cannot load transcript" in result and "Missing audio missing.wav" in result
    assert "Planned: 1  Skipped: 0  Failed: 2" in result
    assert "Total estimated audio duration: 1.50 s" in result


def test_duplicate_stems_rejected_before_writing(paths, capsys):
    _wav(paths.raw_dir / "Meeting.wav", 1)
    (paths.raw_dir / "meeting.mp3").touch()
    assert cli.main(["transcribe", "--root", str(paths.root), "--dry-run"]) == 1
    assert "same normalized WAV" in capsys.readouterr().err
    assert not paths.norm_dir.exists()


def test_missing_probe_does_not_encode_unknown_as_silence(paths, capsys, monkeypatch):
    _wav(paths.raw_dir / "ok.wav", 2)
    (paths.raw_dir / "opaque.mp3").write_bytes(b"not a WAV")
    monkeypatch.setattr(preview.subprocess, "run", Mock(side_effect=FileNotFoundError))
    result = _run("transcribe", paths, capsys)
    assert "opaque.mp3" in result and "duration unknown" in result
    assert "Total estimated audio duration: 2.00 s (+ 1 unknown)" in result


def test_compressed_media_duration_from_ffprobe(paths, capsys):
    source = _wav(paths.root / "source.wav", 1.25)
    paths.raw_dir.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source), str(paths.raw_dir / "one.flac")], check=True
    )
    result = _run("transcribe", paths, capsys)
    assert "one.flac" in result and "Total estimated audio duration: 1.25 s" in result
    assert not paths.json_dir.exists() and not paths.norm_dir.exists()


@pytest.mark.parametrize("preview_only", [False, True])
def test_bad_file_selection_never_processes_the_directory(paths, capsys, preview_only):
    good = _json(paths, "meeting")
    outside = paths.root / good.name
    outside.write_bytes(good.read_bytes())
    linked = good.with_name("linked.json")
    linked.symlink_to(outside)
    before = _snapshot(paths.root)
    for choice in ("missing.json", "meeting.txt", str(outside), str(linked), "../meeting.json"):
        command = ["enrich", "--root", str(paths.root), "--file", choice]
        if preview_only:
            command.append("--dry-run")
        assert cli.main(command) == 1
        assert "--file" in capsys.readouterr().err
        assert _snapshot(paths.root) == before


def test_enrich_distinguishes_new_audio_skips_and_metadata_updates(paths, capsys):
    for name in ("new", "old"):
        _wav(paths.norm_dir / f"{name}.wav", 1.5)
        _json(paths, name, enriched=name == "old")
    out = _run("enrich", paths, capsys, "--no-enable-speaker-analytics")
    assert "[enrich] whisper_json/new.json" in out
    assert "[skip] whisper_json/old.json" in out
    assert "Total estimated audio duration: 1.50 s" in out
    out = _run("enrich", paths, capsys, "--enable-semantics")
    assert "[metadata] whisper_json/old.json" in out
    assert "Total estimated audio duration: 3.00 s" in out
    out = _run("enrich", paths, capsys, "--no-skip-existing")
    assert out.count("[enrich]") == 2


def test_requested_metadata_is_applied_without_repeating_extraction(tmp_path, monkeypatch, capsys):
    paths = Paths(tmp_path)
    _wav(paths.norm_dir / "meeting.wav", 1)
    target = _json(paths, "meeting", enriched=True)
    before = writers.load_transcript_from_json(target).segments[0].audio_state
    flags = ["--no-enable-speaker-analytics", "--enable-semantics"]

    def unexpected(*args, **kwargs):
        pytest.fail("Metadata-only run should not extract any audio features")

    monkeypatch.setattr("transcription.audio_enrichment.enrich_transcript_audio", unexpected)
    assert "[metadata]" in _run("enrich", paths, capsys, *flags)
    assert cli.main(["enrich", "--root", str(tmp_path), *flags]) == 0
    updated = writers.load_transcript_from_json(target)
    assert updated.segments[0].audio_state == before
    assert updated.annotations["semantic"]
    assert "[skip]" in _run("enrich", paths, capsys, *flags)


def test_preview_reports_invalid_conversion_target_and_a_file_as_root(paths, capsys):
    source = _wav(paths.raw_dir / "invalid|name.wav", 1)
    result = _run("transcribe", paths, capsys, code=1)
    assert "Invalid characters" in result and "Planned: 0" in result
    assert cli.main(["enrich", "--dry-run", "--root", str(source)]) == 1
    assert "not a directory" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ({"streams": [{"duration": "NaN"}], "format": {"duration": "1.25"}}, 1.25),
        ({"streams": [{"duration": "-1"}], "format": {"duration": "inf"}}, None),
        ({"streams": [], "format": {"duration": "12"}}, None),
        ({"streams": [{"duration": "0"}]}, 0.0),
        ({"streams": [{"duration": "N/A"}]}, None),
    ],
)
def test_only_known_audio_durations_contribute(tmp_path, monkeypatch, response, expected):
    path = tmp_path / "recording.opus"
    path.touch()
    result = subprocess.CompletedProcess([], 0, json.dumps(response).encode())
    monkeypatch.setattr(preview.subprocess, "run", Mock(return_value=result))
    assert preview._duration(path) == expected


def test_metadata_error_cannot_replace_valid_audio_features(tmp_path, monkeypatch):
    paths = Paths(tmp_path)
    _wav(paths.norm_dir / "one.wav", 1)
    target = _json(paths, "one", enriched=True)
    original = target.read_bytes()
    monkeypatch.setattr(
        api, "_run_speaker_analytics", Mock(side_effect=RuntimeError("metadata failed"))
    )
    assert cli.main(["enrich", "--root", str(tmp_path)]) == 1
    assert target.read_bytes() == original
