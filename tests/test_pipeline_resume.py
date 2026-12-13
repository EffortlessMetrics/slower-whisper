"""Resume accounting for unreadable output left by interrupted batch jobs."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from transcription import audio_io, cli, pipeline, writers
from transcription.config import AppConfig, AsrConfig, Paths, TranscriptionConfig
from transcription.models import Transcript


@pytest.fixture
def resume_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[AppConfig, MagicMock]:
    paths = Paths(root=tmp_path)
    audio_io.ensure_dirs(paths)
    engine = MagicMock()
    engine.transcribe_file.side_effect = lambda path: Transcript(
        file_name=path.name, language="en", segments=[]
    )
    monkeypatch.setattr(pipeline, "TranscriptionEngine", lambda cfg: engine)
    return AppConfig(paths=paths, asr=AsrConfig(device="cpu"), skip_existing_json=True), engine


def add_normalized_audio(paths: Paths, stem: str) -> None:
    with wave.open(str(paths.norm_dir / f"{stem}.wav"), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(b"\x00\x00" * 160)


@pytest.mark.parametrize(
    "contents",
    [b"", b'{"segments": [', b"\xff", b"null", b'{"segments": [{}]}'],
    ids=["empty", "truncated", "invalid-utf8", "null-root", "missing-segment-fields"],
)
@pytest.mark.parametrize("with_config", [False, True], ids=["pipeline", "cli-config"])
def test_unreadable_existing_json_is_failed_and_preserved(
    resume_project: tuple[AppConfig, MagicMock], contents: bytes, with_config: bool
) -> None:
    cfg, engine = resume_project
    add_normalized_audio(cfg.paths, "interrupted")
    json_path = cfg.paths.json_dir / "interrupted.json"
    json_path.write_bytes(contents)

    result = pipeline.run_pipeline(cfg, TranscriptionConfig() if with_config else None)

    assert (result.total_files, result.failed, result.skipped, result.processed) == (1, 1, 0, 0)
    assert [(item.file_name, item.status) for item in result.file_results] == [
        ("interrupted.wav", "error")
    ]
    assert "Load failed:" in (result.file_results[0].error_message or "")
    assert json_path.read_bytes() == contents
    assert list(cfg.paths.transcripts_dir.iterdir()) == []
    engine.transcribe_file.assert_not_called()
    engine.close.assert_not_called()  # A resume-only run never acquires the ASR model.


def test_resume_continues_after_unreadable_json_and_keeps_legacy_skip(
    resume_project: tuple[AppConfig, MagicMock],
) -> None:
    cfg, engine = resume_project
    for stem in ("a_interrupted", "b_legacy", "c_new"):
        add_normalized_audio(cfg.paths, stem)
    broken_path = cfg.paths.json_dir / "a_interrupted.json"
    broken_path.write_bytes(b'{"segments": [')
    legacy_path = cfg.paths.json_dir / "b_legacy.json"
    legacy = json.dumps({"file_name": "b_legacy.wav", "language": "en", "segments": []})
    legacy_path.write_text(legacy, encoding="utf-8")

    result = pipeline.run_pipeline(cfg)

    assert (result.total_files, result.failed, result.skipped, result.processed) == (3, 1, 1, 1)
    assert [item.status for item in result.file_results] == ["error", "skipped", "success"]
    assert len(result.file_results) == result.total_files
    assert broken_path.read_bytes() == b'{"segments": ['
    assert legacy_path.read_text(encoding="utf-8") == legacy
    engine.transcribe_file.assert_called_once_with(cfg.paths.norm_dir / "c_new.wav")
    assert (
        writers.load_transcript_from_json(cfg.paths.json_dir / "c_new.json").file_name
        == "c_new.wav"
    )
    engine.close.assert_called_once_with()


def test_resume_after_keyboard_interrupt_during_json_write(
    resume_project: tuple[AppConfig, MagicMock], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, engine = resume_project
    add_normalized_audio(cfg.paths, "interrupted")
    json_path = cfg.paths.json_dir / "interrupted.json"

    def interrupt_write(_data, stream, **kwargs):
        stream.write('{"segments": [')
        raise KeyboardInterrupt

    with monkeypatch.context() as during_write:
        during_write.setattr(json, "dump", interrupt_write)
        with pytest.raises(KeyboardInterrupt):
            pipeline.run_pipeline(cfg)

    assert not json_path.exists()
    assert list(cfg.paths.json_dir.iterdir()) == []
    engine.close.assert_called_once_with()
    result = pipeline.run_pipeline(cfg)
    assert (result.failed, result.skipped, result.processed) == (0, 0, 1)
    assert json.loads(json_path.read_text())["segments"] == []
    assert engine.transcribe_file.call_count == 2
    assert engine.close.call_count == 2


@pytest.mark.parametrize("writer", ["write_json", "write_srt", "write_txt"])
def test_existing_transcript_survives_failed_replacement(tmp_path, monkeypatch, writer):
    path = tmp_path / "existing"
    path.write_text("last complete result")

    def fail_replace(source, destination):
        assert Path(source).parent == tmp_path
        assert Path(source).stat().st_size > 0
        raise OSError("write error")

    monkeypatch.setattr("transcription._file_io.os.replace", fail_replace)
    from transcription.models import Segment

    transcript = Transcript("input.wav", "en", [Segment(0, 0, 1, "content")])
    with pytest.raises(OSError, match="write error"):
        getattr(writers, writer)(transcript, path)
    assert path.read_text() == "last complete result"
    assert list(tmp_path.iterdir()) == [path]


def test_failed_subtitle_write_does_not_commit_json_or_abort_batch(resume_project, monkeypatch):
    cfg, engine = resume_project
    for name in ("a", "b"):
        add_normalized_audio(cfg.paths, name)
    original = writers.write_srt

    def write_srt(transcript, path):
        if path.stem == "a":
            raise OSError("no space")
        original(transcript, path)

    with monkeypatch.context() as patch:
        patch.setattr(writers, "write_srt", write_srt)
        first = pipeline.run_pipeline(cfg)
    assert [r.status for r in first.file_results] == ["error", "success"]
    assert not (cfg.paths.json_dir / "a.json").exists()
    second = pipeline.run_pipeline(cfg)
    assert [r.status for r in second.file_results] == ["success", "skipped"]
    assert engine.transcribe_file.call_count == 3


def test_resume_reuses_one_snapshot_and_builds_chunks_after_diarization(
    resume_project, monkeypatch
):
    cfg, engine = resume_project
    add_normalized_audio(cfg.paths, "a")
    path = cfg.paths.json_dir / "a.json"
    writers.write_json(Transcript("a.wav", "en", []), path)
    load = MagicMock(wraps=writers.load_transcript_from_json)
    monkeypatch.setattr(writers, "load_transcript_from_json", load)
    events = []

    def diarize(transcript, **kwargs):
        events.append("diarize")
        return transcript

    def chunk(transcript, config):
        events.append("chunk")
        return transcript

    monkeypatch.setattr("transcription.diarization_orchestrator._maybe_run_diarization", diarize)
    monkeypatch.setattr("transcription.transcription_helpers._maybe_build_chunks", chunk)
    result = pipeline.run_pipeline(
        cfg, TranscriptionConfig(enable_diarization=True, enable_chunking=True)
    )
    assert result.diarized_only == 1
    assert events == ["diarize", "chunk"]
    load.assert_called_once_with(path)
    engine.transcribe_file.assert_not_called()


@pytest.mark.parametrize("available,chunk", [(False, False), (True, False), (True, True)])
def test_resume_replaces_a_simulation_only_after_real_labels_are_ready(
    resume_project, monkeypatch, capsys, available, chunk
):
    from transcription.diarization import SpeakerTurn
    from transcription.models import Segment

    cfg, engine = resume_project
    add_normalized_audio(cfg.paths, "demo")
    path = cfg.paths.json_dir / "demo.json"
    writers.write_json(Transcript("demo.wav", "en", [Segment(7, 0, 0.01, "Hello")]), path)
    request = TranscriptionConfig(enable_diarization=True, diarization_device="cpu")
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "stub")
    assert pipeline.run_pipeline(cfg, request).diarized_only == 1
    prior = writers.load_transcript_from_json(path)
    prior.chunks = [{"speaker_ids": ["spk_0"], "segment_ids": [7]}]
    prior.speaker_stats = [{"id": "spk_0"}]
    prior.annotations = {"speaker_identity": {"spk_0": {"registry_id": "old"}}, "note": "keep"}
    writers.write_json(prior, path)
    original = path.read_bytes()
    assert pipeline.run_pipeline(cfg, request).skipped == 1

    def model(self, wav):
        if not available:
            raise RuntimeError("model unavailable")
        return [SpeakerTurn(0, 0.01, "actual")]

    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto")
    monkeypatch.setattr("transcription.diarization.Diarizer.run", model)
    capsys.readouterr()
    args = ["transcribe", "--root", str(cfg.paths.root), "--device", "cpu", "--enable-diarization"]
    assert cli.main([*args, "--dry-run"]) == 0
    assert "[diarize] input_audio/demo.wav" in capsys.readouterr().out
    assert path.read_bytes() == original
    request.enable_chunking = chunk
    result = pipeline.run_pipeline(cfg, request)
    assert result.skipped == 0
    if not available:
        assert result.failed == 1
        assert path.read_bytes() == original
    else:
        assert result.diarized_only == 1
        current = writers.load_transcript_from_json(path)
        assert current.meta["diarization"]["backend"] == "pyannote.audio"
        assert current.turns[0]["segment_ids"] == [7]
        assert current.speaker_stats is None
        if chunk:
            assert current.chunks[0].segment_ids == [7]
            assert current.chunks[0].text == "Hello"
        else:
            assert current.chunks is None
        assert current.annotations == {"note": "keep"}
        request.enable_chunking = False
        assert pipeline.run_pipeline(cfg, request).skipped == 1
    engine.transcribe_file.assert_not_called()


def test_resumed_chunks_keep_unassigned_speech_inside_a_turn(resume_project, monkeypatch):
    from transcription.diarization import SpeakerTurn
    from transcription.models import Segment

    cfg, engine = resume_project
    add_normalized_audio(cfg.paths, "demo")
    path = cfg.paths.json_dir / "demo.json"
    original = Transcript(
        "demo.wav",
        "en",
        [
            Segment(7, 0, 0.003, "one"),
            Segment(2, 0.003, 0.006, "two"),
            Segment(8, 0.006, 0.01, "three"),
        ],
    )
    writers.write_json(original, path)
    request = TranscriptionConfig(
        enable_diarization=True, diarization_device="cpu", enable_chunking=True
    )
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "stub")
    assert pipeline.run_pipeline(cfg, request).diarized_only == 1
    monkeypatch.setenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto")
    monkeypatch.setattr(
        "transcription.diarization.Diarizer.run",
        lambda *_: [SpeakerTurn(0, 0.003, "A"), SpeakerTurn(0.006, 0.01, "A")],
    )
    request.chunk_pause_split_threshold_s = 0
    assert pipeline.run_pipeline(cfg, request).diarized_only == 1
    saved = writers.load_transcript_from_json(path)
    assert [t["segment_ids"] for t in saved.turns] == [[7, 8]]
    assert saved.segments[1].speaker is None
    assert [(c.segment_ids, c.text) for c in saved.chunks] == [([7, 2, 8], "one two three")]
    engine.transcribe_file.assert_not_called()


def test_cli_resume_returns_failure_for_interrupted_json(
    resume_project: tuple[AppConfig, MagicMock],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg, engine = resume_project
    monkeypatch.setenv("NO_COLOR", "1")
    add_normalized_audio(cfg.paths, "interrupted")
    (cfg.paths.json_dir / "interrupted.json").write_bytes(b'{"segments": [')

    exit_code = cli.main(["transcribe", "--root", str(cfg.paths.root), "--device", "cpu"])

    assert exit_code == 1
    output = capsys.readouterr().out
    assert "Failed:           1" in output
    assert "Skipped:          0" in output
    assert "interrupted.wav: Load failed:" in output
    engine.transcribe_file.assert_not_called()
