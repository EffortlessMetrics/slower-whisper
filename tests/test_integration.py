"""
Integration tests for the transcription pipeline.

End-to-end tests covering:
- Transcription → enrichment → JSON output
- Round-trip consistency (write → load → write)
- Full pipeline with all optional features
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from transcription import EnrichmentConfig, enrich_transcript, load_transcript, save_transcript
from transcription.emotion import EMOTION_AVAILABLE
from transcription.models import SCHEMA_VERSION, Segment, Transcript
from transcription.writers import load_transcript_from_json, write_json

pytestmark = pytest.mark.integration

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def test_audio_file(tmp_path: Path) -> Path:
    """
    Create a test WAV file with synthetic speech-like audio.

    Creates a 3-second audio file with varying frequency to simulate speech.
    """
    import soundfile as sf

    sr = 16000
    duration = 3.0
    t = np.linspace(0, duration, int(sr * duration))

    # Create speech-like audio with varying pitch
    # Segment 1 (0-1s): 200 Hz
    # Segment 2 (1-2s): 250 Hz
    # Segment 3 (2-3s): 180 Hz
    audio = np.zeros(len(t), dtype=np.float32)

    for i, time in enumerate(t):
        if time < 1.0:
            freq = 200
        elif time < 2.0:
            freq = 250
        else:
            freq = 180
        audio[i] = 0.3 * np.sin(2 * np.pi * freq * time)

    # Add some noise for realism
    audio += 0.01 * np.random.default_rng(0).standard_normal(len(audio), dtype=np.float32)

    audio_path = tmp_path / "test_speech.wav"
    sf.write(audio_path, audio, sr)

    return audio_path


@pytest.fixture
def test_transcript() -> Transcript:
    """Create a test transcript with multiple segments."""
    segments = [
        Segment(id=0, start=0.0, end=1.0, text="Hello world"),
        Segment(id=1, start=1.0, end=2.0, text="This is a test"),
        Segment(id=2, start=2.0, end=3.0, text="Audio transcription"),
    ]

    return Transcript(
        file_name="test_speech.wav",
        language="en",
        segments=segments,
        meta={"model_name": "faster-whisper-base", "device": "cpu", "pipeline_version": "0.1.0"},
    )


# ============================================================================
# End-to-End Tests
# ============================================================================


@pytest.mark.requires_models
def test_e2e_transcribe_enrich_verify(test_audio_file, test_transcript, tmp_path):
    """Inspect the public enrichment output on disk, including feature status."""
    result = enrich_transcript(
        test_transcript,
        test_audio_file,
        EnrichmentConfig(device="cpu", enable_prosody=True, enable_emotion=EMOTION_AVAILABLE),
    )
    json_path = tmp_path / "enriched_transcript.json"
    save_transcript(result, json_path)

    assert json_path.exists()

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    # Verify top-level fields
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["file"] == "test_speech.wav"
    assert data["language"] == "en"
    assert "meta" in data
    assert "segments" in data

    # Verify segments
    assert len(data["segments"]) == 3

    for seg_data in data["segments"]:
        # Required fields
        assert "id" in seg_data
        assert "start" in seg_data
        assert "end" in seg_data
        assert "text" in seg_data

        # Optional fields
        assert "speaker" in seg_data
        assert "tone" in seg_data
        assert "audio_state" in seg_data

        state = seg_data["audio_state"]
        assert state["extraction_status"]["prosody"] == "success"
        assert {"pitch", "energy", "rate", "pauses"} <= state["prosody"].keys()
        if EMOTION_AVAILABLE:
            assert state["extraction_status"]["emotion_dimensional"] == "success"
            assert {"arousal", "dominance", "valence"} <= state["emotion"].keys()
        else:
            assert state["extraction_status"]["emotion_dimensional"] == "skipped"
            assert state["emotion"] is None
        assert state["extraction_status"]["emotion_categorical"] == "skipped"


def test_roundtrip_consistency(test_transcript, tmp_path):
    """
    Test round-trip: write → load → write → verify consistency.

    Ensures that:
    1. Writing a transcript to JSON
    2. Loading it back
    3. Writing it again

    Results in identical JSON output.
    """
    # Create transcript with audio_state
    audio_state = {
        "prosody": {
            "pitch": {"level": "high", "mean_hz": 245.3, "contour": "rising"},
            "energy": {"level": "normal", "db_rms": -12.5},
            "rate": {"level": "fast", "syllables_per_sec": 6.2},
        },
        "emotion": {
            "categorical": {"primary": "neutral", "confidence": 0.85},
            "dimensional": {
                "valence": {"level": "neutral", "score": 0.52},
                "arousal": {"level": "medium", "score": 0.48},
            },
        },
    }

    segments = [
        Segment(id=0, start=0.0, end=1.5, text="First segment", audio_state=audio_state),
        Segment(id=1, start=1.5, end=3.0, text="Second segment", speaker="Speaker A"),
    ]

    transcript = Transcript(
        file_name="test.wav", language="en", segments=segments, meta={"test": "data"}
    )

    # First write
    json_path_1 = tmp_path / "transcript_1.json"
    write_json(transcript, json_path_1)

    # Load
    loaded_transcript = load_transcript_from_json(json_path_1)

    # Second write
    json_path_2 = tmp_path / "transcript_2.json"
    write_json(loaded_transcript, json_path_2)

    # Compare JSON files
    with open(json_path_1, encoding="utf-8") as f:
        data1 = json.load(f)

    with open(json_path_2, encoding="utf-8") as f:
        data2 = json.load(f)

    # Should be identical
    assert data1 == data2

    # Verify loaded transcript matches original
    assert loaded_transcript.file_name == transcript.file_name
    assert loaded_transcript.language == transcript.language
    assert len(loaded_transcript.segments) == len(transcript.segments)

    # Verify audio_state survived the round-trip
    assert loaded_transcript.segments[0].audio_state is not None
    assert loaded_transcript.segments[0].audio_state["prosody"]["pitch"]["level"] == "high"
    assert (
        loaded_transcript.segments[0].audio_state["emotion"]["categorical"]["primary"] == "neutral"
    )


@pytest.mark.requires_models
def test_full_pipeline_with_all_features(test_audio_file, tmp_path):
    """Round-trip both real classifiers through the schema-v2 API."""
    if not EMOTION_AVAILABLE:
        pytest.skip("The emotion extra is unavailable")

    transcript = Transcript(
        file_name=test_audio_file.name,
        language="en",
        segments=[
            Segment(id=0, start=0.0, end=1.0, text="Hello world"),
            Segment(id=1, start=1.0, end=2.0, text="Testing features"),
        ],
        meta={"model": "test"},
    )
    config = EnrichmentConfig(
        device="cpu", enable_prosody=True, enable_emotion=True, enable_categorical_emotion=True
    )
    result = enrich_transcript(transcript, test_audio_file, config)
    json_path = tmp_path / "full_pipeline.json"
    save_transcript(result, json_path)
    loaded = load_transcript(json_path, strict=True)
    assert len(loaded.segments) == 2
    assert loaded.meta["audio_enrichment"]["success_count"] == 2
    for segment in loaded.segments:
        state = segment.audio_state
        assert state is not None
        status = state["extraction_status"]
        assert status["errors"] == []
        assert status["prosody"] == status["emotion_dimensional"] == "success"
        assert status["emotion_categorical"] == "success"
        assert {"pitch", "energy", "rate", "pauses"} <= state["prosody"].keys()
        for key in ("arousal", "dominance", "valence"):
            score = state["emotion"][key]["score"]
            assert isinstance(score, float) and 0.0 <= score <= 1.0
        category = state["emotion"]["categorical"]
        assert category["primary"]
        assert category["confidence"] == category["all_scores"][category["primary"]]
        assert 0.0 <= category["confidence"] <= 1.0


def test_empty_transcript(tmp_path):
    """Test handling of empty transcript."""
    transcript = Transcript(file_name="empty.wav", language="en", segments=[])

    json_path = tmp_path / "empty_transcript.json"
    write_json(transcript, json_path)

    loaded = load_transcript_from_json(json_path)

    assert loaded.file_name == "empty.wav"
    assert loaded.language == "en"
    assert len(loaded.segments) == 0


def test_large_transcript(tmp_path):
    """Test handling of transcript with many segments."""
    # Create transcript with 100 segments
    segments = [
        Segment(
            id=i,
            start=float(i),
            end=float(i + 1),
            text=f"Segment {i}",
            audio_state={"test": f"data_{i}"},
        )
        for i in range(100)
    ]

    transcript = Transcript(file_name="large.wav", language="en", segments=segments)

    json_path = tmp_path / "large_transcript.json"
    write_json(transcript, json_path)

    loaded = load_transcript_from_json(json_path)

    assert len(loaded.segments) == 100

    # Verify first and last segments
    assert loaded.segments[0].id == 0
    assert loaded.segments[0].text == "Segment 0"
    assert loaded.segments[99].id == 99
    assert loaded.segments[99].text == "Segment 99"

    # Verify audio_state survived
    for i, seg in enumerate(loaded.segments):
        assert seg.audio_state is not None
        assert seg.audio_state["test"] == f"data_{i}"


def test_unicode_text(tmp_path):
    """Test handling of unicode text in transcripts."""
    segments = [
        Segment(id=0, start=0.0, end=1.0, text="Hello 世界"),
        Segment(id=1, start=1.0, end=2.0, text="Привет мир"),
        Segment(id=2, start=2.0, end=3.0, text="مرحبا بالعالم"),
        Segment(id=3, start=3.0, end=4.0, text="🎉 Emoji test 🚀"),
    ]

    transcript = Transcript(file_name="unicode.wav", language="multi", segments=segments)

    json_path = tmp_path / "unicode_transcript.json"
    write_json(transcript, json_path)

    loaded = load_transcript_from_json(json_path)

    assert loaded.segments[0].text == "Hello 世界"
    assert loaded.segments[1].text == "Привет мир"
    assert loaded.segments[2].text == "مرحبا بالعالم"
    assert loaded.segments[3].text == "🎉 Emoji test 🚀"


def test_special_characters_in_metadata(tmp_path):
    """Test handling of special characters in metadata."""
    transcript = Transcript(
        file_name="test.wav",
        language="en",
        segments=[Segment(id=0, start=0.0, end=1.0, text="test")],
        meta={
            "path": "/home/user/audio files/test.wav",
            "command": 'python transcribe.py --model "base" --device cuda',
            "notes": "Testing: special & chars < > \" '",
        },
    )

    json_path = tmp_path / "special_meta.json"
    write_json(transcript, json_path)

    loaded = load_transcript_from_json(json_path)

    assert loaded.meta["path"] == "/home/user/audio files/test.wav"
    assert loaded.meta["command"] == 'python transcribe.py --model "base" --device cuda'
    assert loaded.meta["notes"] == "Testing: special & chars < > \" '"


def test_deeply_nested_audio_state(tmp_path):
    """Test handling of deeply nested audio_state structures."""
    audio_state = {
        "prosody": {
            "pitch": {
                "level": "high",
                "mean_hz": 245.3,
                "std_hz": 32.1,
                "min_hz": 180.0,
                "max_hz": 310.2,
                "variation": "moderate",
                "contour": "rising",
            },
            "energy": {"level": "loud", "db_rms": -8.2, "variation": "low"},
            "rate": {"level": "fast", "syllables_per_sec": 6.3, "words_per_sec": 3.1},
            "pauses": {"count": 2, "longest_ms": 320, "density": "sparse"},
        },
        "emotion": {
            "dimensional": {
                "valence": {"level": "positive", "score": 0.72},
                "arousal": {"level": "high", "score": 0.68},
                "dominance": {"level": "neutral", "score": 0.51},
            },
            "categorical": {
                "primary": "excited",
                "confidence": 0.81,
                "secondary": "happy",
                "secondary_confidence": 0.12,
                "all_scores": {"excited": 0.81, "happy": 0.12, "neutral": 0.05, "sad": 0.02},
            },
        },
    }

    segment = Segment(id=0, start=0.0, end=2.0, text="deeply nested test", audio_state=audio_state)

    transcript = Transcript(file_name="nested.wav", language="en", segments=[segment])

    json_path = tmp_path / "nested_audio_state.json"
    write_json(transcript, json_path)

    loaded = load_transcript_from_json(json_path)

    # Verify deep nesting is preserved
    seg = loaded.segments[0]
    assert seg.audio_state["prosody"]["pitch"]["mean_hz"] == 245.3
    assert seg.audio_state["prosody"]["pauses"]["longest_ms"] == 320
    assert seg.audio_state["emotion"]["dimensional"]["valence"]["score"] == 0.72
    assert seg.audio_state["emotion"]["categorical"]["all_scores"]["excited"] == 0.81
