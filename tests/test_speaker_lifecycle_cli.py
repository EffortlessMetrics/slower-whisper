"""Privacy, enrollment screening and v2 transcript compatibility with no model downloads."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from transcription import EmbeddingSpace, Segment, SpeakerEmbedder, SpeakerRegistry, Transcript
from transcription._speaker_samples import SampleError, check_enrollment, clean_indices
from transcription.cli import build_parser
from transcription.models import Word
from transcription.speaker_identity import (
    SpeakerVector,
    apply_identity_mapping,
    clear_identity_mapping,
    handle_speakers_command,
    map_diarization_to_identity,
)
from transcription.validation import validate_transcript_json
from transcription.writers import transcript_from_dict

SPACE = EmbeddingSpace("test", "model", "weights", 3, "input-1")
VECTOR = SpeakerVector(np.array([1.0, 0, 0]), SPACE)


def run(path: Path, *args: str) -> int:
    parsed = build_parser().parse_args(["speakers", *args, "--registry", str(path)])
    return handle_speakers_command(parsed)


def document() -> dict:
    return {
        "schema_version": 2,
        "file": "synthetic.wav",
        "language": "en",
        "custom": True,
        "segments": [
            {
                "id": 91,
                "start": 0,
                "end": 4,
                "text": "First",
                "speaker": {"id": "spk_0", "confidence": 0.8},
                "words": [{"word": "First", "start": 0, "end": 1, "speaker": "spk_0"}],
                "extension": {"value": 42},
            },
            {
                "id": 100,
                "start": 4,
                "end": 6,
                "text": "Second",
                "speaker": {"id": "spk_1", "confidence": 0.91},
            },
        ],
        "speakers": [{"id": "spk_0", "total_speech_time": 4, "num_segments": 1, "note": "retain"}],
        "annotations": {"existing": {"status": "keep"}},
        "turns": [
            {"id": "turn_0", "start": 0, "end": 4, "speaker_id": "spk_0", "segment_ids": [91]}
        ],
    }


def test_speaker_cli_lifecycle_without_transcript_rewrite_on_miss(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "speech.wav"
    audio.touch()
    path = tmp_path / "voices.db"
    source = tmp_path / "test.json"
    source.write_text(json.dumps(document()))
    output = tmp_path / "mapped.json"
    opts = ("--backend", "resemblyzer", "--device", "cpu")
    monkeypatch.setattr(SpeakerEmbedder, "extract_enrollment", Mock(return_value=VECTOR))

    def query(self, path, start_time=None, end_time=None):
        return VECTOR if start_time == 0 else SpeakerVector(np.array([0, 1, 0]), SPACE)

    monkeypatch.setattr(SpeakerEmbedder, "extract_embedding", query)

    assert (
        run(path, "apply", str(source), "--audio", str(audio), "--output", str(output), *opts) == 0
    )
    assert not output.exists()
    assert run(path, "register", "Reader", "--from-clip", str(audio), *opts) == 0
    assert "unencrypted" in capsys.readouterr().err
    assert run(path, "list", "--format", "json") == 0
    (profile,) = json.loads(capsys.readouterr().out)
    key = profile["id"]
    assert "embedding" not in profile
    assert run(path, "match", str(audio), "--start", "0", "--threshold", "1", *opts) == 0
    assert "MATCH" in capsys.readouterr().out
    assert (
        run(path, "apply", str(source), "--audio", str(audio), "--output", str(output), *opts) == 0
    )
    result = json.loads(output.read_text())
    original = document()
    assert json.loads(source.read_text()) == original
    evidence = result["annotations"]["speaker_identity"]["spk_0"].pop("evidence")
    assert evidence == {
        "threshold": 0.7,
        "similarity": 1.0,
        "segment_id": 91,
        "space": json.loads(SPACE.key()),
    }
    assert result["annotations"] == {
        "existing": {"status": "keep"},
        "speaker_identity": {"spk_0": {"registry_id": key, "name": "Reader"}},
    }
    assert result["speakers"] == [
        {**original["speakers"][0], "registry_id": key, "registry_name": "Reader"}
    ]
    assert result["segments"] == original["segments"] and result["turns"] == original["turns"]
    assert result["custom"]
    valid, errors = validate_transcript_json(output)
    assert valid, errors
    restored = clear_identity_mapping(transcript_from_dict(result))
    assert restored.annotations == original["annotations"]
    assert restored.speakers == original["speakers"]
    assert run(path, "apply", str(source), "--audio", str(audio), "--output", str(path), *opts) == 1
    capsys.readouterr()
    assert run(path, "stats", "--format", "json") == 0
    assert json.loads(capsys.readouterr().out)["speaker_count"] == 1
    assert run(path, "export", key) == 0
    assert json.loads(capsys.readouterr().out)["profile"] == profile
    assert run(path, "delete", key, "--force") == 0
    assert run(path, "finish-purge") == 0
    capsys.readouterr()
    assert run(path, "export", key) == 0
    deleted = json.loads(capsys.readouterr().out)
    assert deleted["profile"] is None
    assert [row["operation"] for row in deleted["history"]] == ["register", "delete"]


def test_errors_do_not_echo_embeddings_or_replace_transcripts(
    tmp_path, monkeypatch, capsys, caplog
):
    audio = tmp_path / "input.wav"
    audio.touch()
    source = tmp_path / "transcript.json"
    payload = json.dumps(document())
    source.write_text(payload)
    path = tmp_path / "private.db"
    opts = ("--backend", "speechbrain", "--device", "cpu")
    fail = Mock(side_effect=RuntimeError("template is [0.1234567]"))
    monkeypatch.setattr(SpeakerEmbedder, "extract_embedding", fail)
    monkeypatch.setattr(SpeakerEmbedder, "extract_enrollment", fail)
    assert run(path, "register", "Test", "--from-clip", str(audio), *opts) == 1
    assert run(path, "match", str(audio), *opts) == 1
    assert run(path, "apply", str(source), "--audio", str(audio), *opts) == 1
    assert source.read_text() == payload
    with SpeakerRegistry(path) as registry:
        assert not registry.list_speakers()
    output = capsys.readouterr()
    assert "No transcript written" in output.err
    assert "0.1234567" not in caplog.text + output.out + output.err


@pytest.mark.parametrize("failure", [EOFError, KeyboardInterrupt])
def test_interrupted_delete_leaves_data(tmp_path, monkeypatch, failure):
    path = tmp_path / "private.db"
    with SpeakerRegistry(path) as registry:
        key = registry.register_speaker("Reader", VECTOR)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", Mock(side_effect=failure))
    assert run(path, "delete", key) == 130
    with SpeakerRegistry(path) as registry:
        assert registry.get_speaker(key) is not None


def test_missing_migration_file_is_never_created(tmp_path):
    path = tmp_path / "missing.db"
    assert run(path, "migrate", "--purge-history-vectors") == 1
    assert run(path, "finish-purge") == 1
    assert not path.exists()


@pytest.mark.parametrize(
    "name, metadata",
    [
        (" ", "{}"),
        ("Reader", ""),
        ("Reader", "null"),
        ("Reader", "[]"),
        ("Reader", "not-json-private"),
        ("Reader", '{"role": {"private": 2}}'),
        ("Reader", '{"VeCtor": "private"}'),
        ("Reader", '{"private": NaN}'),
        ("Reader", '{"private": 1e400}'),
    ],
)
def test_invalid_profile_never_starts_enrollment(tmp_path, monkeypatch, capsys, name, metadata):
    audio = tmp_path / "clip.wav"
    audio.touch()
    path = tmp_path / "voices.db"
    enroll = Mock(return_value=VECTOR)
    monkeypatch.setattr(SpeakerEmbedder, "extract_enrollment", enroll)
    assert (
        run(
            path,
            "register",
            name,
            "--from-clip",
            str(audio),
            "--metadata",
            metadata,
            "--backend",
            "resemblyzer",
            "--device",
            "cpu",
        )
        == 1
    )
    enroll.assert_not_called()
    assert not path.exists()
    output = capsys.readouterr()
    assert not output.out and "private" not in output.err
    assert ("name" if not name.strip() else "metadata") in output.err


def test_new_profile_uses_only_descriptive_fields(tmp_path, monkeypatch, capsys):
    audio = tmp_path / "clip.wav"
    audio.touch()
    path = tmp_path / "voices.db"
    monkeypatch.setattr(SpeakerEmbedder, "extract_enrollment", Mock(return_value=VECTOR))
    metadata = {"label": "Équipe", "verified": False, "index": 42, "value": 0.5, "note": None}
    assert (
        run(
            path,
            "register",
            "Reader",
            "--from-clip",
            str(audio),
            "--metadata",
            json.dumps(metadata),
            "--backend",
            "resemblyzer",
            "--device",
            "cpu",
        )
        == 0
    )
    capsys.readouterr()
    assert run(path, "list", "--format", "json") == 0
    (profile,) = json.loads(capsys.readouterr().out)
    assert profile["metadata"] == metadata
    assert run(path, "export", profile["id"]) == 0
    assert json.loads(capsys.readouterr().out)["profile"] == profile


def test_enrollment_signal_and_multiple_label_screens(monkeypatch):
    rate = 16000
    valid = np.full(4 * rate, 0.05, dtype=np.float32)
    transcript = transcript_from_dict(document())
    check_enrollment(valid, rate, 0, transcript)
    with pytest.raises(SampleError, match="overlap"):
        check_enrollment(valid, rate, 2, transcript)
    transcript.segments[0].words = [Word("mixed", 0, 1, 0.8, "spk_1")]
    with pytest.raises(SampleError, match="overlap"):
        check_enrollment(valid, rate, 0, transcript)
    assert clean_indices(transcript) == {1}
    embedder = SpeakerEmbedder("resemblyzer", "cpu")
    encode = Mock()
    monkeypatch.setattr(embedder, "_encode", encode)
    for bad in (
        valid[: 3 * rate - 1],
        np.ones_like(valid),
        np.zeros_like(valid),
        np.full_like(valid, np.nan),
        np.concatenate((valid[:rate], np.zeros(rate * 3))),
    ):
        monkeypatch.setattr(embedder, "_load_audio_segment", Mock(return_value=(bad, rate)))
        with pytest.raises(SampleError):
            embedder.extract_enrollment("clip.wav")
    encode.assert_not_called()
    monkeypatch.setattr(embedder, "_load_audio_segment", Mock(return_value=(valid, rate)))
    embedder.extract_enrollment("clip.wav")
    encode.assert_called_once()


@pytest.mark.parametrize("invalid", [91, -1, True, 100.0, "100"])
def test_ambiguous_passages_stop_before_extracting_voice(invalid):
    clip = transcript_from_dict(document())
    clip.segments[1].id = invalid
    embedder = Mock()
    embedder.extract_embedding.return_value = VECTOR
    with SpeakerRegistry(":memory:") as registry:
        registry.register_speaker("Reader", VECTOR)
        with pytest.raises(ValueError, match="Invalid segment at index 1"):
            map_diarization_to_identity(clip, registry, embedder, "synthetic.wav")
    embedder.extract_embedding.assert_not_called()
    assert clip.annotations == document()["annotations"]


@pytest.mark.parametrize("in_place", [True, False])
def test_apply_rejects_duplicate_ids_without_changing_files(
    tmp_path, monkeypatch, capsys, in_place
):
    data = document()
    data["segments"][1]["id"] = data["segments"][0]["id"]
    source = tmp_path / "original.json"
    output = tmp_path / "review.json"
    audio = tmp_path / "synthetic.wav"
    audio.touch()
    source.write_text(json.dumps(data))
    output.write_text("previous review")
    original = source.read_bytes()
    path = tmp_path / "voice.db"
    with SpeakerRegistry(path) as registry:
        registry.register_speaker("Reader", VECTOR)
    extract = Mock(return_value=VECTOR)
    monkeypatch.setattr(SpeakerEmbedder, "extract_embedding", extract)
    opts = [] if in_place else ["--output", str(output)]
    assert (
        run(
            path,
            "apply",
            str(source),
            "--audio",
            str(audio),
            "--backend",
            "resemblyzer",
            "--device",
            "cpu",
            *opts,
        )
        == 1
    )
    extract.assert_not_called()
    result = capsys.readouterr()
    assert "duplicate segment ID" in result.err
    assert "Reader" not in result.err and not result.out
    assert source.read_bytes() == original
    assert output.read_text() == "previous review"


@pytest.mark.parametrize("wrong_id", [100, 999, 91.0])
def test_apply_rejects_a_citation_outside_its_speaker_before_editing(wrong_id):
    clip = transcript_from_dict(document())
    embedder = Mock()
    embedder.extract_embedding.return_value = VECTOR
    with SpeakerRegistry(":memory:") as registry:
        registry.register_speaker("Reader", VECTOR)
        mapping = map_diarization_to_identity(clip, registry, embedder, "synthetic.wav")
    mapping.evidence["spk_0"] = replace(mapping.evidence["spk_0"], segment_id=wrong_id)
    with pytest.raises(ValueError, match="evidence"):
        apply_identity_mapping(clip, mapping)
    assert clip.annotations == document()["annotations"]
    assert clip.speakers == document()["speakers"]


def test_mapping_avoids_overlaps_and_rejects_stale_indices():
    clip = Transcript(
        "meeting.wav",
        "en",
        [
            Segment(80, 4, 5, "two", speaker={"id": "spk_1"}),
            Segment(20, 1, 10, "one", speaker={"id": "spk_0"}),
            Segment(7, 6, 8, "three", speaker={"id": "spk_2"}),
            Segment(64, 10, 14, "one", speaker={"id": "spk_0"}),
        ],
    )
    assert clean_indices(clip) == {3}
    embedder = Mock()
    embedder.extract_embedding.return_value = VECTOR
    with SpeakerRegistry(":memory:") as registry:
        key = registry.register_speaker("Reader", VECTOR)
        mapped = map_diarization_to_identity(clip, registry, embedder, "meeting.wav")
        assert mapped.speaker_id_map == {"spk_0": key}
        embedder.extract_embedding.assert_called_once_with(
            Path("meeting.wav"), start_time=10, end_time=14
        )
        assert len(registry.list_speakers()) == 1
        apply_identity_mapping(clip, mapped)
        assert clip.annotations["speaker_identity"]["spk_0"]["evidence"]["segment_id"] == 64
        clear_identity_mapping(clip)
        clip.segments.reverse()
        with pytest.raises(ValueError, match="correspond"):
            apply_identity_mapping(clip, mapped)
        assert not clip.annotations


def test_enrollment_requires_labels_on_active_audio_even_across_gaps():
    rate = 8000
    audio = np.zeros(4 * rate, dtype=np.float32)
    audio[rate:] = 0.05
    segment = Segment(0, 10, 11, "silence", speaker={"id": "spk_0"})
    transcript = Transcript("meeting.wav", "en", [segment])
    with pytest.raises(SampleError, match="cover"):
        check_enrollment(audio, rate, 10, transcript)
    segment.start, segment.end = 11, 12
    transcript.segments.append(Segment(1, 12.5, 14, "second", speaker={"id": "spk_0"}))
    with pytest.raises(SampleError, match="cover"):
        check_enrollment(audio, rate, 10, transcript)
    audio[2 * rate : 5 * rate // 2] = 0
    check_enrollment(audio, rate, 10, transcript)
    with pytest.raises(SampleError, match="cover"):
        check_enrollment(np.append(audio, np.full(30, 0.05)), rate, 10, transcript)
    transcript.segments[-1].start = 11.8
    with pytest.raises(SampleError, match="overlap"):
        check_enrollment(audio, rate, 10, transcript)


@pytest.mark.parametrize("segments", [True, False])
def test_cross_recording_and_retained_label_after_retiming_are_rejected(segments):
    clip = transcript_from_dict(document())
    other = transcript_from_dict(document())
    other.file_name = "other.wav"
    embedder = Mock()
    embedder.extract_embedding.return_value = VECTOR
    with SpeakerRegistry(":memory:") as registry:
        registry.register_speaker("Reader", VECTOR)
        mapping = map_diarization_to_identity(clip, registry, embedder, "synthetic.wav")
        clip.segments[0].end -= 0.4
        for target in (other, clip):
            with pytest.raises(ValueError, match="correspond"):
                apply_identity_mapping(target, mapping, update_segments=segments)
            assert "speaker_identity" not in target.annotations
            assert all("registry_id" not in row for row in target.speakers)


def test_match_cli_does_not_label_a_tie_even_with_top_one(tmp_path, monkeypatch, capsys):
    source = tmp_path / "voice.wav"
    source.touch()
    path = tmp_path / "registry.db"
    opts = ("--backend", "resemblyzer", "--device", "cpu")
    monkeypatch.setattr(SpeakerEmbedder, "extract_enrollment", Mock(return_value=VECTOR))
    monkeypatch.setattr(SpeakerEmbedder, "extract_embedding", Mock(return_value=VECTOR))
    for alias in ("Reader 1", "Reader 2"):
        assert run(path, "register", alias, "--from-clip", str(source), *opts) == 0
    capsys.readouterr()
    assert run(path, "match", str(source), "--top-k", "1", *opts) == 0
    out = capsys.readouterr().out
    assert "AMBIGUOUS" in out and "MATCH" not in out


def test_speaker_command_tables_and_missing_records(tmp_path, capsys):
    from transcription.cli import main

    path = tmp_path / "private.db"

    def invoke(action, *args):
        return main(["speakers", action, "--registry", str(path), *args])

    assert invoke("list") == 0
    assert capsys.readouterr().out == "No speakers registered.\n"
    for action, message in (("export", "No retained records"), ("delete", "Speaker not found")):
        assert invoke(action, "absent") == 1
        output = capsys.readouterr()
        assert not output.out and message in output.err
    with SpeakerRegistry(path) as registry:
        key = registry.register_speaker("Reader", VECTOR, metadata={"note": "private"})
    assert invoke("list") == 0
    table = capsys.readouterr().out
    assert key in table and "Reader" in table and "Samples" in table
    assert "private" not in table and "embedding" not in table
    assert invoke("stats") == 0
    stats = " ".join(capsys.readouterr().out.split())
    assert "Total speakers: 1" in stats and "Total samples: 1" in stats
    assert "Oldest registration:" in stats and "Latest update:" in stats
    assert key not in stats and "Reader" not in stats


def test_delete_does_not_report_success_if_another_caller_removed_the_profile(
    tmp_path, monkeypatch, capsys
):
    path = tmp_path / "private.db"
    with SpeakerRegistry(path) as registry:
        key = registry.register_speaker("Reader", VECTOR)

    def concurrent_delete(_):
        with SpeakerRegistry(path) as other:
            assert other.delete_speaker(key)
        return "yes"

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", concurrent_delete)
    assert run(path, "delete", key) == 1
    output = capsys.readouterr()
    assert "Deleted" not in output.out and "no longer registered" in output.err


@pytest.mark.parametrize(
    ("failure", "code", "message"),
    [
        (ImportError, 1, "Install soundfile"),
        (KeyboardInterrupt, 130, "Cancelled"),
    ],
)
def test_speaker_audio_failures_preserve_exit_status_and_hide_details(
    tmp_path, monkeypatch, capsys, failure, code, message
):
    source = tmp_path / "clip.wav"
    source.touch()
    monkeypatch.setattr(SpeakerEmbedder, "extract_embedding", Mock(side_effect=failure("private")))
    assert (
        run(
            tmp_path / "voices.db",
            "match",
            str(source),
            "--backend",
            "resemblyzer",
            "--device",
            "cpu",
        )
        == code
    )
    output = capsys.readouterr()
    assert not output.out and message in output.err and "private" not in output.err


def test_speaker_match_validates_inputs_and_can_abstain(tmp_path, monkeypatch, capsys):
    path = tmp_path / "voices.db"
    source = tmp_path / "clip.wav"
    args = ("match", str(source), "--backend", "resemblyzer", "--device", "cpu")
    extract = Mock(return_value=VECTOR)
    monkeypatch.setattr(SpeakerEmbedder, "extract_embedding", extract)
    assert run(path, *args) == 1
    assert "Check the supplied" in capsys.readouterr().err
    source.touch()
    assert run(path, *args, "--top-k", "0") == 1
    assert "positive --top-k" in capsys.readouterr().err
    extract.assert_not_called()
    assert run(path, *args) == 0
    assert "No enrolled speakers" in capsys.readouterr().out
    extract.assert_called_once()


def test_legacy_speaker_handler_rejects_unrecognized_actions(tmp_path, capsys):
    args = build_parser().parse_args(
        ["speakers", "list", "--registry", str(tmp_path / "voices.db")]
    )
    args.speakers_action = "unknown"
    assert handle_speakers_command(args) == 1
    assert "Unknown speakers action" in capsys.readouterr().err
