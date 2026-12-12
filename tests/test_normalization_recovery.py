"""Regression tests for interrupted conversions and stale project inputs."""

from __future__ import annotations

import os
import subprocess
import wave
from pathlib import Path
from unittest.mock import Mock

import pytest

from transcription import api, audio_io, cli, pipeline, writers
from transcription.config import AppConfig, AsrConfig, Paths, TranscriptionConfig
from transcription.exceptions import TranscriptionError
from transcription.models import Transcript


def tone(path: Path, sample: int = 1) -> bytes:
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        audio.writeframes(sample.to_bytes(2, "little") * 1600)
    return path.read_bytes()


@pytest.fixture
def project(tmp_path):
    paths = Paths(tmp_path / "project")
    audio_io.ensure_dirs(paths)
    return paths


@pytest.mark.parametrize("interruption", ["process", "failure", "empty", "replace", "interrupt"])
def test_conversion_leaves_last_complete_file_until_replace(tmp_path, monkeypatch, interruption):
    src, dst = tmp_path / "new.mp3", tmp_path / "last.wav"
    original = tone(dst)
    src.touch()
    monkeypatch.setattr(audio_io, "check_ffmpeg_installation", lambda: None)

    def convert(cmd, **kwargs):
        path = Path(cmd[-1])
        assert path.parent == dst.parent and path != dst
        assert list(tmp_path.glob("*.wav")) == [dst]
        if interruption != "empty":
            path.write_bytes(b"partial")
        if interruption == "interrupt":
            raise KeyboardInterrupt
        if interruption == "process":
            raise FileNotFoundError
        return subprocess.CompletedProcess(cmd, int(interruption == "failure"), "", "failed")

    monkeypatch.setattr(audio_io.subprocess, "run", convert)
    if interruption == "replace":
        monkeypatch.setattr(audio_io.os, "replace", Mock(side_effect=OSError("disk full")))
    error = {
        "failure": audio_io.FFmpegError,
        "empty": audio_io.FFmpegError,
        "replace": OSError,
        "process": audio_io.FFmpegNotFoundError,
        "interrupt": KeyboardInterrupt,
    }[interruption]
    with pytest.raises(error):
        audio_io.normalize_single(src, dst)
    assert dst.read_bytes() == original
    assert set(tmp_path.iterdir()) == {src, dst}


def test_only_raw_inputs_require_a_converter(project, monkeypatch):
    probe = Mock(side_effect=audio_io.FFmpegNotFoundError("no converter"))
    monkeypatch.setattr(audio_io, "check_ffmpeg_installation", probe)
    engine = Mock()
    engine.transcribe_file.side_effect = lambda path: Transcript(path.name, "en", [])
    factory = Mock(return_value=engine)
    monkeypatch.setattr(pipeline, "TranscriptionEngine", factory)
    cfg = AppConfig(paths=project, asr=AsrConfig(device="cpu"), skip_existing_json=True)

    assert pipeline.run_pipeline(cfg).total_files == 0
    factory.assert_not_called()
    tone(project.norm_dir / "ready.wav")
    assert pipeline.run_pipeline(cfg).processed == 1
    assert pipeline.run_pipeline(cfg).skipped == 1
    factory.assert_called_once_with(cfg.asr)
    engine.close.assert_called_once_with()
    probe.assert_not_called()

    tone(project.raw_dir / "new.wav")
    with pytest.raises(audio_io.FFmpegNotFoundError):
        pipeline.run_pipeline(cfg)
    probe.assert_called_once_with()
    factory.assert_called_once_with(cfg.asr)


def test_direct_normalization_rejects_duplicate_destinations_before_work(project, monkeypatch):
    probe = Mock()
    monkeypatch.setattr(audio_io, "check_ffmpeg_installation", probe)
    previous = project.norm_dir / "talk.wav"
    original = tone(previous, sample=12)
    for name in ("talk.wav", "Talk.mp3", "unrelated.wav"):
        tone(project.raw_dir / name)
    with pytest.raises(TranscriptionError, match="same normalized WAV") as caught:
        audio_io.normalize_all(project)
    assert "talk.wav" in str(caught.value) and "Talk.mp3" in str(caught.value)
    assert list(project.norm_dir.iterdir()) == [previous]
    assert previous.read_bytes() == original
    probe.assert_not_called()


def broken_refresh(project):
    old = project.norm_dir / "meeting.wav"
    tone(old)
    os.utime(old, (1000, 1000))
    (project.raw_dir / "meeting.mp3").write_bytes(b"invalid")
    transcript = project.json_dir / "meeting.json"
    writers.write_json(Transcript("meeting.mp3", "en", []), transcript)
    return {p: p.read_bytes() for p in (old, transcript)}


def test_bad_refresh_reports_failure_without_loading_stale_audio_or_skipping(
    project, monkeypatch, capsys
):
    before = broken_refresh(project)
    engine = Mock(side_effect=AssertionError("No input requires ASR"))
    monkeypatch.setattr(pipeline, "TranscriptionEngine", engine)
    code = cli.main(["transcribe", "--root", str(project.root), "--device", "cpu"])
    output = capsys.readouterr().out
    assert code == 1
    assert "meeting.mp3" in output and "Normalization failed" in output
    assert "Failed:           1" in output
    assert {p: p.read_bytes() for p in before} == before
    assert sorted(project.norm_dir.iterdir()) == [project.norm_dir / "meeting.wav"]
    with pytest.raises(TranscriptionError, match="No transcripts"):
        api.transcribe_directory(project.root, TranscriptionConfig(device="cpu"))
    engine.assert_not_called()


def test_partial_batch_only_returns_current_successes_in_filename_order(project, monkeypatch):
    before = broken_refresh(project)
    tone(project.raw_dir / "new.wav")
    tone(project.norm_dir / "before.wav")
    writers.write_json(Transcript("orphan.wav", "en", []), project.json_dir / "orphan.json")
    engine = Mock()
    engine.transcribe_file.side_effect = lambda path: Transcript(path.name, "en", [])
    factory = Mock(return_value=engine)
    monkeypatch.setattr(pipeline, "TranscriptionEngine", factory)
    cfg = AppConfig(paths=project, asr=AsrConfig(device="cpu"), skip_existing_json=True)
    result = pipeline.run_pipeline(cfg)
    assert (result.total_files, result.processed, result.failed, result.skipped) == (3, 2, 1, 0)
    assert [(item.file_name, item.status) for item in result.file_results] == [
        ("before.wav", "success"),
        ("meeting.mp3", "error"),
        ("new.wav", "success"),
    ]
    engine.close.assert_called_once_with()
    second = api.transcribe_directory(project.root, TranscriptionConfig(device="cpu"))
    assert [t.file_name for t in second] == ["before.wav", "new.wav"]
    assert {p: p.read_bytes() for p in before} == before
    assert engine.transcribe_file.call_count == 2
    factory.assert_called_once_with(cfg.asr)
    engine.close.assert_called_once_with()


def test_single_file_uses_current_content_without_processing_siblings(project, tmp_path):
    source = tmp_path / "same.wav"
    tone(project.raw_dir / "same.wav", sample=2)
    tone(project.norm_dir / "same.wav", sample=2)
    tone(project.raw_dir / "unrelated.wav")
    expected = tone(source, sample=20)
    os.utime(source, (1000, 1000))
    seen = []

    def infer(path):
        with wave.open(str(path), "rb") as audio:
            seen.append(audio.readframes(1))
        return Transcript(path.name, "en", [])

    engine = Mock()
    engine.cfg = AsrConfig(device="cpu")
    engine.transcribe_file.side_effect = infer
    config = TranscriptionConfig(device="cpu")
    result = api.transcribe_file(source, project.root, config, _engine=engine)
    assert seen == [b"\x14\x00"]
    assert result.file_name == "same.wav"
    assert (project.raw_dir / "same.wav").read_bytes() == expected
    assert not (project.norm_dir / "unrelated.wav").exists()

    before = {p: p.read_bytes() for p in project.root.rglob("*") if p.is_file()}
    source.write_bytes(b"bad")
    with pytest.raises(TranscriptionError, match="normalization failed"):
        api.transcribe_file(source, project.root, config, _engine=engine)
    assert {p: p.read_bytes() for p in project.root.rglob("*") if p.is_file()} == before
    assert not list(project.root.glob(".normalize-*"))
    engine.transcribe_file.assert_called_once()


@pytest.mark.parametrize("failure", ["inference", "output"])
def test_single_file_replacement_waits_for_inference_and_serialization(
    project, tmp_path, monkeypatch, failure
):
    tone(project.raw_dir / "same.wav", sample=10)
    tone(project.norm_dir / "same.wav", sample=10)
    writers.write_json(Transcript("same.wav", "en", []), project.json_dir / "same.json")
    (project.transcripts_dir / "same.txt").write_text("previous")
    before = {p: p.read_bytes() for p in project.root.rglob("*") if p.is_file()}
    source = tmp_path / "same.wav"
    tone(source, sample=22)
    engine = Mock()
    engine.cfg = AsrConfig(device="cpu")
    engine.transcribe_file.return_value = Transcript(source.name, "en", [])
    if failure == "inference":
        engine.transcribe_file.side_effect = RuntimeError("inference")
    else:
        monkeypatch.setattr(writers, "write_json", Mock(side_effect=RuntimeError("output")))
    with pytest.raises(RuntimeError, match=failure):
        api.transcribe_file(source, project.root, TranscriptionConfig(device="cpu"), _engine=engine)
    assert {p: p.read_bytes() for p in project.root.rglob("*") if p.is_file()} == before
    engine.close.assert_not_called()


@pytest.mark.parametrize("fail", [True, False])
def test_separately_mounted_project_directories(tmp_path, monkeypatch, fail):
    import errno

    from transcription._file_io import publish_staged

    stage = tmp_path / "stage"
    stage.mkdir()
    source, target = stage / "new", tmp_path / "target"
    source.write_bytes(b"new")
    target.write_bytes(b"old")
    original = os.replace

    def separate_mounts(src, dst):
        if src.parent != dst.parent:
            raise OSError(errno.EXDEV, "cross-device link")
        assert dst.read_bytes() == b"old"
        if fail:
            raise OSError(errno.ENOSPC, "disk full")
        original(src, dst)

    monkeypatch.setattr(os, "replace", separate_mounts)
    if fail:
        with pytest.raises(OSError, match="disk full"):
            publish_staged(source, target)
        assert target.read_bytes() == b"old"
    else:
        publish_staged(source, target)
        assert target.read_bytes() == b"new"
    assert set(tmp_path.iterdir()) == {stage, target}


def test_large_projects_use_a_bounded_queue_and_refill_as_work_finishes():
    from threading import Event

    from transcription._concurrency import completed_results

    issued = []
    release = Event()

    def items():
        for i in range(1_000):
            issued.append(i)
            yield i

    def task(i):
        if i == 0:
            assert release.wait(timeout=10)
        return i

    results = completed_results(task, items(), workers=2)
    try:
        assert next(results) == 1
        assert issued == [0, 1]
        assert next(results) == 2
        assert issued == [0, 1, 2]
    finally:
        release.set()
    assert sorted([1, 2, *results]) == list(range(1_000))


def test_worker_error_stops_consumption_and_single_worker_stays_local():
    from threading import current_thread

    from transcription._concurrency import completed_results

    def fail(i):
        raise RuntimeError("failed")

    with pytest.raises(ValueError, match="positive"):
        next(completed_results(fail, [1], workers=0))
    assert list(completed_results(lambda _: current_thread(), [1], workers=1)) == [current_thread()]
    items = iter(range(10))
    with pytest.raises(RuntimeError, match="failed"):
        next(completed_results(fail, items, workers=2))
    assert next(items) == 2


def test_unexpected_worker_failure_is_reported_without_aborting_other_files(project, monkeypatch):
    for name in ("a", "b", "c"):
        tone(project.raw_dir / f"{name}.wav")
    convert = audio_io._normalize_one_file

    def fail_one(src, *args):
        if src.stem == "b":
            raise RuntimeError("bad worker")
        return convert(src, *args)

    monkeypatch.setattr(audio_io, "_normalize_one_file", fail_one)
    failures = audio_io.normalize_all(project)
    assert failures == {project.norm_dir / "b.wav": "bad worker"}
    assert sorted(p.name for p in project.norm_dir.iterdir()) == ["a.wav", "c.wav"]
