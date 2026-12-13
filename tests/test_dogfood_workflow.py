"""Check the installed reporting command without gated weights or provider calls."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from transcription import dogfood, dogfood_utils, writers
from transcription.cli_commands import summarize_with_diarization as summary
from transcription.models import Segment, Transcript


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("SLOWER_WHISPER_SAMPLES", str(tmp_path / "samples"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(dogfood_utils, "_get_cache_size", lambda path: 0)


def write(path, *, status="ok", segments=None):
    if segments is None:
        segments = [Segment(0, 0, 2, "Discuss the agenda", speaker={"id": "spk_0"})]
    data = Transcript(path.with_suffix(".wav").name, "en", segments)
    data.meta = {"diarization": {"status": status}, "audio_duration_sec": 5}
    path.parent.mkdir(parents=True, exist_ok=True)
    writers.write_json(data, path)


@pytest.fixture
def engine(monkeypatch):
    calls = []

    def recognize(source, root, config):
        assert source.is_file()
        calls.append((source, config))
        stem = dogfood.sanitize_filename(source.stem, source.suffix)[0]
        status = "ok" if config.enable_diarization else "disabled"
        write(root / "whisper_json" / f"{stem}.json", status=status)

    monkeypatch.setattr(dogfood, "transcribe_file", recognize)
    return calls


def test_external_file_uses_only_the_selected_recording(tmp_path, engine, capsys):
    source = tmp_path / "one meeting.wav"
    source.write_bytes(b"external")
    root = tmp_path / "project"
    other = root / "raw_audio" / "unrelated.wav"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"unused")
    report = root / "results" / "run.json"
    args = ["--file", str(source), "--root", str(root), "--device", "cpu"]
    assert dogfood.main([*args, "--model", "base", "--save-results", str(report)]) == 0
    assert len(engine) == 1
    selected, config = engine[0]
    assert selected == source and config.model == "base"
    assert config.enable_diarization and config.min_speakers is config.max_speakers is None
    assert "[Device]" in capsys.readouterr().err
    result = json.loads(report.read_bytes())
    assert result["diarization_stats"]["file_name"] == "one_meeting.wav"
    assert other.read_bytes() == b"unused"
    assert not (root / "whisper_json" / "unrelated.json").exists()


def test_cached_sample_and_json_only_reuse_need_no_second_copy(tmp_path, engine):
    sample = tmp_path / "samples/mini_diarization/dataset/test/test.wav"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"recording")
    args = ["--root", str(tmp_path), "--sample", "mini-diarization", "--device", "cpu"]
    assert dogfood.main(args) == 0
    copied = tmp_path / "raw_audio/mini_diarization_test.wav"
    assert copied.read_bytes() == sample.read_bytes()
    assert engine[0][0] == copied
    assert engine[0][1].min_speakers == engine[0][1].max_speakers == 2
    sample.unlink()
    assert dogfood.main(args) == 0
    copied.unlink()
    assert dogfood.main([*args, "--skip-transcribe"]) == 0
    assert len(engine) == 2
    assert not copied.exists()


def test_synthetic_runs_without_gated_model_and_never_contacts_a_provider_by_default(
    tmp_path, monkeypatch, engine
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mocked")
    monkeypatch.setattr(dogfood, "_summarize", lambda path: pytest.fail("unexpected provider"))
    args = ["--sample", "synthetic", "--root", str(tmp_path), "--device", "cpu"]
    assert dogfood.main(args) == 0
    assert not engine[0][1].enable_diarization
    assert engine[0][0].read_bytes().startswith(b"RIFF")
    engine[0][0].unlink()
    assert dogfood.main([*args, "--skip-transcribe"]) == 0
    assert len(engine) == 1 and not engine[0][0].exists()


def test_missing_inputs_and_requested_but_skipped_diarization_return_failure(
    tmp_path, capsys, monkeypatch
):
    args = ["--file", str(tmp_path / "missing.wav"), "--root", str(tmp_path)]
    assert dogfood.main(args) == 1
    assert dogfood.main([*args, "--skip-transcribe"]) == 1
    assert dogfood.main(["--sample", "mini-diarization", "--root", str(tmp_path)]) == 1
    source = tmp_path / "missing.wav"
    source.touch()
    report = tmp_path / "report.json"
    target = tmp_path / "whisper_json/missing.json"
    skipped = Mock(side_effect=lambda *a, **kw: write(target, status="skipped"))
    monkeypatch.setattr(dogfood, "transcribe_file", skipped)
    assert dogfood.main([*args, "--device", "cpu", "--save-results", str(report)]) == 1
    assert "did not complete" in capsys.readouterr().err
    assert json.loads(report.read_bytes())["diarization_stats"]["diarization_status"] == "skipped"


def test_report_cannot_replace_source_or_transcript(tmp_path, engine):
    source = tmp_path / "actual.wav"
    target = tmp_path / "whisper_json/actual.json"
    write(target)
    source.write_bytes(b"audio")
    before = target.read_bytes()
    args = ["--file", str(source), "--root", str(tmp_path), "--save-results"]
    for conflict in (source, target, tmp_path / "transcripts/actual.srt"):
        assert dogfood.main([*args, str(conflict)]) == 1
    assert not engine and target.read_bytes() == before and source.read_bytes() == b"audio"


def test_different_recording_with_same_project_name_is_preserved(tmp_path, engine, capsys):
    source = tmp_path / "one meeting.wav"
    project = tmp_path / "project"
    raw = project / "raw_audio/one_meeting.wav"
    raw.parent.mkdir(parents=True)
    source.write_bytes(b"selected")
    raw.write_bytes(b"previous")
    args = ["--root", str(project), "--file", str(source), "--device", "cpu"]
    assert dogfood.main(args) == 1
    assert "Different recording" in capsys.readouterr().err
    assert not engine and raw.read_bytes() == b"previous"
    raw.write_bytes(b"shorter")
    assert dogfood.main(args) == 1
    assert not engine and raw.read_bytes() == b"shorter"
    raw.write_bytes(source.read_bytes())
    assert dogfood.main(args) == 0
    assert len(engine) == 1


def test_replay_prefers_the_file_api_result_and_falls_back_to_older_batches(tmp_path):
    legacy = tmp_path / "whisper_json/one meeting.json"
    target = tmp_path / "whisper_json/one_meeting.json"
    report = tmp_path / "stats.json"
    write(legacy, status="skipped")
    write(target)
    args = [
        "--skip-transcribe",
        "--root",
        str(tmp_path),
        "--file",
        "one meeting.wav",
        "--save-results",
        str(report),
    ]
    assert dogfood.main(args) == 0
    assert json.loads(report.read_bytes())["diarization_stats"]["diarization_status"] == "ok"
    target.unlink()
    assert dogfood.main(args) == 0
    assert json.loads(report.read_bytes())["diarization_stats"]["diarization_status"] == "skipped"


def test_review_identifies_simulated_speaker_labels(tmp_path, capsys):
    source = tmp_path / "whisper_json" / "fixture.json"
    write(source)
    doc = writers.load_transcript_from_json(source)
    doc.meta["diarization"]["backend"] = "stub"
    writers.write_json(doc, source)
    output = tmp_path / "result.json"
    assert (
        dogfood.main(
            [
                "--skip-transcribe",
                "--root",
                str(tmp_path),
                "--file",
                "fixture.wav",
                "--save-results",
                str(output),
            ]
        )
        == 0
    )
    assert "simulated" in capsys.readouterr().out.lower()
    assert json.loads(output.read_bytes())["diarization_stats"]["diarization_backend"] == "stub"


def test_failed_report_preserves_original(tmp_path):
    target = tmp_path / "prior.json"
    target.write_bytes(b"prior report")
    with pytest.raises(TypeError):
        dogfood_utils.save_dogfood_results(target, "custom", {"bad": object()})
    assert target.read_bytes() == b"prior report"
    assert list(tmp_path.iterdir()) == [target]


def test_duration_and_label_runs_account_for_overlap_and_gaps(tmp_path):
    target = tmp_path / "overlap.json"
    segments = [
        Segment(0, 0, 10, "hello", speaker={"id": "A"}),
        Segment(1, 1, 2, "again", speaker={"id": "A"}),
        Segment(2, 2, 3, "unassigned"),
        Segment(3, 3, 4, "back", speaker={"id": "A"}),
        Segment(4, 4, 5, "bye", speaker={"id": "B"}),
    ]
    write(target, segments=segments)
    stats = dogfood_utils.compute_diarization_stats(target)
    assert stats["duration"] == 10
    assert stats["turn_stats"] == {
        "num_turns": 3,
        "turn_sequence": ["A", "A", "B"],
        "repeated_speakers": 1,
        "adjacent_labeled_pairs": 2,
    }
    assert stats["labeling_coverage"]["coverage_percentage"] == 80
    write(target, segments=[])
    stats = dogfood_utils.compute_diarization_stats(target)
    assert stats["duration"] == 5
    assert not stats["quality_checks"]["good_turn_alternation"]


def test_online_analysis_requires_explicit_choice_and_handles_failure(tmp_path, monkeypatch):
    target = tmp_path / "whisper_json/call.json"
    write(target)
    args = ["--root", str(tmp_path), "--file", "call.wav", "--skip-transcribe", "--with-llm"]
    assert dogfood.main(args) == 1
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mocked")
    for issue in (
        subprocess.CalledProcessError(1, "summary", stderr="unavailable"),
        subprocess.TimeoutExpired("summary", 180),
    ):
        monkeypatch.setattr(dogfood, "_summarize", Mock(side_effect=issue))
        assert dogfood.main(args) == 1
    with pytest.raises(SystemExit):
        dogfood.main([*args, "--skip-llm"])


def test_packaged_provider_uses_rendered_text_and_never_invents_roles(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    target = tmp_path / "private_filename.json"
    write(target)
    assert summary.main([str(target)]) == 1
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mocked")
    monkeypatch.setattr(summary, "import_module", Mock(side_effect=ImportError()))
    assert summary.main([str(target)]) == 1
    sdk = MagicMock()
    monkeypatch.setattr(summary, "import_module", lambda name: sdk)
    session = sdk.Anthropic.return_value
    send = session.__enter__.return_value.messages.create
    send.return_value.stop_reason = "end_turn"
    send.return_value.content = [
        SimpleNamespace(type="text", text="First"),
        SimpleNamespace(type="other"),
        SimpleNamespace(type="text", text="Second"),
    ]
    assert summary.analyze_conversation(str(target)) == "First\nSecond"
    assert send.call_args.kwargs["model"] == "claude-sonnet-4-6"
    session.__exit__.assert_called_once_with(None, None, None)
    content = send.call_args.kwargs["messages"][0]["content"]
    assert "Discuss the agenda" in content
    assert all(label not in content for label in ("private_filename", "Agent", "Customer"))
    monkeypatch.setenv("ANTHROPIC_MODEL", "review-model")
    assert summary.main(["--no-audio-cues", str(target)]) == 0
    assert send.call_args.kwargs["model"] == "review-model"
    for reason in (None, "max_tokens", "refusal"):
        send.return_value.stop_reason = reason
        assert summary.main([str(target)]) == 1
    send.return_value.stop_reason = "end_turn"
    send.return_value.content = [SimpleNamespace(type="text")]
    assert summary.main([str(target)]) == 1
    send.side_effect = RuntimeError("unavailable")
    assert summary.main([str(target)]) == 1
    assert session.__exit__.call_args.args[0] is RuntimeError
    write(target, segments=[])
    send.reset_mock()
    assert summary.main([str(target)]) == 1
    send.assert_not_called()


def test_empty_rendering_stops_before_provider_setup(tmp_path, monkeypatch):
    target = tmp_path / "local.json"
    write(target)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "mocked")
    monkeypatch.setattr(summary, "render_conversation_for_llm", lambda *args, **kwargs: " ")
    provider = Mock()
    monkeypatch.setattr(summary, "import_module", provider)
    with pytest.raises(ValueError, match="did not render"):
        summary.analyze_conversation(str(target))
    provider.assert_not_called()
