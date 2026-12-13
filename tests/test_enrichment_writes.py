"""A failed measurement pass must not replace a user's transcript."""

from __future__ import annotations

import pytest

from transcription import EnrichmentConfig, api, cli, writers
from transcription._batch_plan import check_audio_result, enrichment_action
from transcription.exceptions import EnrichmentError
from transcription.models import Segment, Transcript
from transcription.samples import generate_synthetic_tones


def setup_recording(root, name="meeting", *, valid=False, state=None):
    wav = root / "input_audio" / f"{name}.wav"
    target = root / "whisper_json" / f"{name}.json"
    target.parent.mkdir(exist_ok=True)
    wav.parent.mkdir(exist_ok=True)
    if valid:
        generate_synthetic_tones(wav, 2)
    else:
        wav.write_bytes(b"incomplete recording")

    transcript = Transcript(wav.name, "en", [Segment(0, 0, 1, "Edited text.", audio_state=state)])
    writers.write_json(transcript, target)
    return wav, target


def settings(**overrides):
    return EnrichmentConfig(
        enable_prosody=True,
        enable_emotion=False,
        enable_turn_metadata=False,
        enable_speaker_stats=False,
        **overrides,
    )


def arguments(root):
    return ["enrich", "--root", str(root), "--no-enable-emotion", "--no-enable-speaker-analytics"]


def test_file_enrichment_matches_preview_and_leaves_neighbors_untouched(tmp_path, capsys):
    pytest.importorskip("soundfile")
    _, target = setup_recording(tmp_path, "one meeting", valid=True)
    _, neighbor = setup_recording(tmp_path, "other", valid=True)
    broken = target.with_name("broken.json")
    broken.write_text("incomplete")
    untouched = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in (neighbor, broken)}
    original = target.read_bytes()
    args = [*arguments(tmp_path), "--file", "whisper_json/one meeting.json"]
    assert cli.main([*args, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "[enrich] whisper_json/one meeting.json" in out and "Planned: 1" in out
    assert "other.json" not in out and "broken.json" not in out
    assert target.read_bytes() == original
    assert cli.main(args) == 0
    enriched = writers.load_transcript_from_json(target)
    assert enriched.segments[0].audio_state["extraction_status"]["prosody"] == "success"
    assert cli.main([*arguments(tmp_path), "--file", str(target)]) == 0
    assert "Skipped:" in capsys.readouterr().out
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in untouched} == untouched


def test_file_enrichment_can_update_metadata_without_audio(tmp_path):
    wav, target = setup_recording(tmp_path)
    wav.unlink()
    args = [
        *arguments(tmp_path),
        "--file",
        target.name,
        "--no-enable-prosody",
        "--enable-semantics",
    ]
    assert cli.main(args) == 0
    assert "semantic" in writers.load_transcript_from_json(target).annotations


def test_file_audio_failure_keeps_the_original_json(tmp_path):
    _, target = setup_recording(tmp_path)
    original = target.read_bytes()
    assert cli.main([*arguments(tmp_path), "--file", target.name]) == 1
    assert target.read_bytes() == original


def test_corrupt_recording_keeps_prior_output_and_a_replacement_can_succeed(tmp_path, capsys):
    pytest.importorskip("soundfile")
    previous = {"prosody": {"pitch": {"mean_hz": 183}}, "extraction_status": {"prosody": "success"}}
    wav, target = setup_recording(tmp_path, state=previous)
    original = target.read_bytes(), target.stat().st_mtime_ns
    command = [*arguments(tmp_path), "--no-skip-existing"]
    assert cli.main(command) == 1
    report = capsys.readouterr().out
    assert "No audio measurements succeeded" in report
    assert "Next steps:" not in report
    assert (target.read_bytes(), target.stat().st_mtime_ns) == original

    with pytest.raises(EnrichmentError, match="No audio measurements succeeded"):
        api.enrich_directory(tmp_path, settings(skip_existing=False))
    assert (target.read_bytes(), target.stat().st_mtime_ns) == original

    # A caller working in memory can still inspect the individual failures.
    source = writers.load_transcript_from_json(target)
    direct = api.enrich_transcript(source, wav, settings(skip_existing=False))
    assert direct.segments[0].audio_state["extraction_status"]["errors"]
    assert target.read_bytes() == original[0]

    generate_synthetic_tones(wav, 2, overwrite=True)
    assert cli.main(command) == 0
    updated = writers.load_transcript_from_json(target)
    assert updated.segments[0].text == "Edited text."
    assert updated.segments[0].audio_state["extraction_status"]["prosody"] == "success"
    assert updated.meta["audio_enrichment"]["success_count"] == 1


@pytest.mark.parametrize("entry", ["cli", "api"])
def test_failed_recording_does_not_prevent_a_later_file_from_succeeding(tmp_path, entry):
    pytest.importorskip("soundfile")
    _, broken = setup_recording(tmp_path, "a")
    _, ready = setup_recording(tmp_path, "b", valid=True)
    original = broken.read_bytes()
    if entry == "cli":
        assert cli.main(arguments(tmp_path)) == 1
    else:
        (result,) = api.enrich_directory(tmp_path, settings())
        assert result.file_name == "b.wav"
    assert broken.read_bytes() == original
    result = writers.load_transcript_from_json(ready)
    assert result.segments[0].audio_state["extraction_status"]["prosody"] == "success"


def test_resume_retries_a_previously_written_failure_then_skips_success(tmp_path, capsys):
    pytest.importorskip("soundfile")
    failed = {"extraction_status": {"prosody": "skipped", "errors": ["read failed"]}}
    _, target = setup_recording(tmp_path, valid=True, state=failed)
    command = arguments(tmp_path)
    preview = [*command, "--dry-run"]
    assert cli.main(preview) == 0
    assert "[enrich]" in capsys.readouterr().out
    assert cli.main(command) == 0
    assert writers.load_transcript_from_json(target).meta["audio_enrichment"]["success_count"] == 1
    assert cli.main(preview) == 0
    assert "[skip]" in capsys.readouterr().out


def test_total_failure_is_distinct_from_partial_success_and_legacy_data():
    first = Segment(0, 0, 1, "A", audio_state={"extraction_status": {"prosody": "failed"}})
    second = Segment(1, 1, 2, "B", audio_state={"extraction_status": {"errors": ["failed"]}})
    transcript = Transcript("test.wav", "en", [first, second])
    with pytest.raises(EnrichmentError, match="All requested audio features failed"):
        check_audio_result(transcript)
    assert enrichment_action(transcript, settings()) == "enrich"

    for state in (
        {"extraction_status": {"prosody": "success", "emotion_dimensional": "failed"}},
        {"extraction_status": {"emotion_dimensional": "success", "errors": ["partial"]}},
        {"extraction_status": {"emotion_categorical": "success"}},
        {"extraction_status": {"prosody": "skipped"}},
        {"prosody": {"pitch": {"mean_hz": 190}}},
    ):
        second.audio_state = state
        check_audio_result(transcript)
        assert enrichment_action(transcript, settings()) == "skip"
