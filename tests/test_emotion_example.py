"""Exercise the documented emotion example on a saved transcript and local WAV."""

from __future__ import annotations

import json
import wave

import numpy as np
import pytest

from examples import emotion_integration as example
from transcription import (
    EnrichmentError,
    Segment,
    Transcript,
    emotion,
    load_transcript,
    save_transcript,
)
from transcription.exceptions import ConfigurationError


@pytest.fixture
def recording(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(emotion, "_recognizer_instance", None)
    monkeypatch.setattr(emotion, "_recognizer_profile", None)
    samples = (np.arange(32000) % 1000).astype("<i2")
    audio = tmp_path / "call.wav"
    with wave.open(str(audio), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        wav.writeframes(samples.tobytes())
    transcript = Transcript(
        audio.name,
        "en",
        [Segment(8, 0, 1, "First"), Segment(10, 1, 2, "Second")],
        annotations={"review": "private"},
    )
    source = tmp_path / "call.json"
    save_transcript(transcript, source)
    return source, audio, tmp_path / "call_enriched.json"


@pytest.mark.skipif(not emotion.EMOTION_AVAILABLE, reason="requires the emotion extra")
def test_enrich_then_analyze_a_private_copy(recording, monkeypatch, capsys):
    from test_emotion_checkpoints import write_checkpoint

    source, audio, target = recording
    for kind in ("dimensional", "categorical"):
        path = source.parent / kind
        write_checkpoint(path, dimensional=kind == "dimensional")
        monkeypatch.setenv(f"SLOWER_WHISPER_ENRICH_{kind.upper()}_MODEL_NAME", str(path))
    original = source.read_bytes()
    example.enrich_transcript_with_emotions(source, audio)
    assert source.read_bytes() == original
    saved = load_transcript(target, strict=True)
    assert [s.id for s in saved.segments] == [8, 10]
    assert saved.annotations == {"review": "private"}
    for segment in saved.segments:
        state = segment.audio_state
        assert state["extraction_status"]["emotion_dimensional"] == "success"
        assert state["extraction_status"]["emotion_categorical"] == "success"
        assert state["emotion"]["categorical"]["primary"] == "calm"
    example.analyze_transcript_emotions(target)
    output = capsys.readouterr().out
    assert "calm" in output and "0.390" in output
    assert "First" not in output and "private" not in output


def test_missing_models_keep_existing_files(recording, monkeypatch):
    source, audio, target = recording
    original = source.read_bytes()
    target.write_bytes(b"previous")
    monkeypatch.setattr(emotion, "EMOTION_AVAILABLE", False)
    with pytest.raises(EnrichmentError, match="emotion"):
        example.enrich_transcript_with_emotions(source, audio, target)
    assert source.read_bytes() == original
    assert target.read_bytes() == b"previous"


def test_reject_aliases_of_source_and_wav_before_inference(recording, monkeypatch):
    source, audio, target = recording
    monkeypatch.setattr(emotion, "EMOTION_AVAILABLE", False)
    target.hardlink_to(source)
    for alias in (source, target, audio):
        with pytest.raises(ConfigurationError):
            example.enrich_transcript_with_emotions(source, audio, alias)


def test_analyze_no_measurements_and_legacy_file(recording, capsys):
    source, _, target = recording
    with pytest.raises(ValueError, match="measurements"):
        example.analyze_transcript_emotions(source)
    doc = json.loads(source.read_bytes())
    doc["segments"][0]["emotion"] = {
        "dimensional": {"valence": {"score": 0.7}, "arousal": {"score": 0.2}},
        "categorical": {"primary": "calm"},
    }
    doc["meta"]["enriched_with"] = ["emotion_dimensional", "emotion_categorical"]
    target.write_text(json.dumps(doc))
    example.analyze_transcript_emotions(target)
    output = capsys.readouterr().out
    assert "calm" in output and "0.700" in output
    assert "legacy" in output.lower()


def test_one_second_window_reads_one_second_of_samples(recording):
    _, audio, _ = recording
    values, rate = example.load_audio_segment(audio, 1.0, 2.0)
    assert values.shape == (rate,) == (16000,)
    assert values.dtype == np.float32
    with pytest.raises(ValueError):
        example.load_audio_segment(audio, 1.0, 0.5)


@pytest.mark.parametrize(
    "payload",
    [[], {"segments": [False]}, {"segments": [{"audio_state": {"emotion": [0]}}]}],
)
def test_analyze_malformed_file_rejects_invalid_structure(recording, payload, capsys):
    _, _, target = recording
    target.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Expected"):
        example.analyze_transcript_emotions(target)
    assert not capsys.readouterr().out


def test_summary_excludes_failed_and_invalid_measurements(recording, capsys):
    source, _, target = recording
    doc = json.loads(source.read_bytes())
    first, second = doc["segments"]
    first["audio_state"] = {
        "emotion": {"valence": {"score": 0}, "categorical": {"primary": "calm"}},
        "extraction_status": {"emotion_categorical": "failed", "emotion_dimensional": "success"},
    }
    second["audio_state"] = {
        "emotion": {"valence": {"score": 0.8}, "categorical": {"primary": "happy"}},
        "extraction_status": {"emotion_categorical": "success", "emotion_dimensional": "skipped"},
    }
    target.write_text(json.dumps(doc))
    example.analyze_transcript_emotions(target)
    output = capsys.readouterr().out
    assert "calm" not in output
    assert "happy: 1/1" in output
    assert "Mean valence: 0.000" in output
    first["audio_state"]["emotion"]["valence"]["score"] = True
    target.write_text(json.dumps(doc))
    example.analyze_transcript_emotions(target)
    assert "valence" not in capsys.readouterr().out


@pytest.mark.parametrize("command", ["analyze", "enrich"])
def test_command_fails_without_a_usable_result(command, recording, monkeypatch, capsys):
    import sys

    source, audio, target = recording
    monkeypatch.setattr(emotion, "EMOTION_AVAILABLE", False)
    args = ["emotion_integration.py", command, str(source)]
    if command == "enrich":
        args += [str(audio), "--output", str(target)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as error:
        example.main()
    assert error.value.code == 2
    assert "measurements" in capsys.readouterr().err
    assert not target.exists()
