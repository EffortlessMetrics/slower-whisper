"""
Tests for audio enrichment functionality.

This module tests the enrichment of transcripts with audio features including:
- Prosody (pitch, energy, rate, pauses)
- Emotion (categorical and dimensional)
- Error handling and edge cases
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from transcription import EnrichmentConfig, enrich_transcript
from transcription.audio_enrichment import enrich_segment_audio, enrich_transcript_audio
from transcription.audio_utils import AudioSegmentExtractor
from transcription.emotion import (
    EMOTION_AVAILABLE,
    extract_emotion_categorical,
    extract_emotion_dimensional,
)
from transcription.models import AUDIO_STATE_VERSION, Segment, Transcript
from transcription.prosody import extract_prosody

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def synthetic_audio() -> tuple[np.ndarray, int]:
    """Create synthetic audio for testing (1 second, 16kHz, sine wave)."""
    sr = 16000
    duration = 1.0
    frequency = 440.0  # A4 note
    t = np.linspace(0, duration, int(sr * duration))
    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
    return audio.astype(np.float32), sr


@pytest.fixture
def synthetic_audio_file(tmp_path: Path, synthetic_audio: tuple[np.ndarray, int]) -> Path:
    """Create a temporary WAV file with synthetic audio."""
    import soundfile as sf

    audio, sr = synthetic_audio
    wav_path = tmp_path / "synthetic_test.wav"
    sf.write(wav_path, audio, sr)
    return wav_path


@pytest.fixture
def sample_transcript() -> Transcript:
    """Create a sample transcript for testing."""
    segments = [
        Segment(id=0, start=0.0, end=1.0, text="Hello world"),
        Segment(id=1, start=1.0, end=2.0, text="This is a test"),
        Segment(id=2, start=2.0, end=3.0, text="Audio enrichment"),
    ]
    return Transcript(file_name="test.wav", language="en", segments=segments)


# ============================================================================
# Prosody Tests
# ============================================================================


def test_extract_prosody_basic(synthetic_audio):
    """Test basic prosody extraction from synthetic audio."""
    audio, sr = synthetic_audio
    text = "Hello world"

    result = extract_prosody(audio, sr, text)

    # Check structure
    assert "pitch" in result
    assert "energy" in result
    assert "rate" in result
    assert "pauses" in result

    # Check pitch features
    assert "level" in result["pitch"]
    assert "mean_hz" in result["pitch"]
    assert "contour" in result["pitch"]

    # Check energy features
    assert "level" in result["energy"]
    assert "db_rms" in result["energy"]

    # Check rate features
    assert "level" in result["rate"]
    assert "syllables_per_sec" in result["rate"]


def test_extract_prosody_with_baseline(synthetic_audio):
    """Test prosody extraction with speaker baseline normalization."""
    audio, sr = synthetic_audio
    text = "Hello world"

    # Define a baseline
    baseline = {
        "pitch_median": 180.0,
        "pitch_std": 30.0,
        "energy_median": -15.0,
        "rate_median": 5.0,
    }

    result = extract_prosody(audio, sr, text, speaker_baseline=baseline)

    # Should still return valid structure
    assert "pitch" in result
    assert "energy" in result
    assert result["pitch"]["level"] in [
        "very_low",
        "low",
        "neutral",
        "high",
        "very_high",
        "unknown",
    ]


def test_extract_prosody_empty_audio():
    """Test prosody extraction with empty or very short audio."""
    audio = np.array([], dtype=np.float32)
    sr = 16000
    text = "test"

    result = extract_prosody(audio, sr, text)

    # Should not crash, should return structure with unknown/None values
    assert "pitch" in result
    assert "energy" in result


# ============================================================================
# Emotion Tests
# ============================================================================


@pytest.mark.heavy
@pytest.mark.requires_models
@pytest.mark.skipif(not EMOTION_AVAILABLE, reason="transformers not installed")
def test_extract_emotion_dimensional(synthetic_audio):
    """Test dimensional emotion extraction (valence, arousal, dominance)."""
    audio, sr = synthetic_audio

    result = extract_emotion_dimensional(audio, sr)

    for name in ("valence", "arousal", "dominance"):
        score = result[name]["score"]
        assert isinstance(score, float) and 0.0 <= score <= 1.0
        assert result[name]["level"]


@pytest.mark.heavy
@pytest.mark.requires_models
@pytest.mark.skipif(not EMOTION_AVAILABLE, reason="transformers not installed")
def test_extract_emotion_categorical(synthetic_audio):
    """Test categorical emotion extraction."""
    audio, sr = synthetic_audio

    result = extract_emotion_categorical(audio, sr)

    # Check structure
    assert "categorical" in result
    cat = result["categorical"]

    assert "primary" in cat
    assert "confidence" in cat
    assert "secondary" in cat
    assert "secondary_confidence" in cat
    assert "all_scores" in cat

    # Check confidence values
    assert 0.0 <= cat["confidence"] <= 1.0
    assert 0.0 <= cat["secondary_confidence"] <= 1.0

    # Check all_scores is a dict
    assert isinstance(cat["all_scores"], dict)


@pytest.mark.heavy
@pytest.mark.requires_models
@pytest.mark.skipif(not EMOTION_AVAILABLE, reason="transformers not installed")
def test_emotion_short_audio():
    """Test emotion extraction with very short audio (edge case)."""
    # 0.3 seconds of audio (below recommended minimum)
    sr = 16000
    duration = 0.3
    audio = np.random.default_rng(0).normal(0, 0.1, int(sr * duration)).astype(np.float32)

    # Should not crash, might have warning about short segment
    result = extract_emotion_categorical(audio, sr)

    assert "categorical" in result
    assert result["categorical"]["primary"] is not None


# ============================================================================
# Audio Segment Extraction Tests
# ============================================================================


def test_audio_segment_extractor_basic(synthetic_audio_file):
    """Test basic audio segment extraction."""
    extractor = AudioSegmentExtractor(synthetic_audio_file)

    # Extract first 0.5 seconds
    audio, sr = extractor.extract_segment(0.0, 0.5)

    assert len(audio) > 0
    assert sr == 16000
    assert len(audio) == int(0.5 * sr)


def test_audio_segment_extractor_full_duration(synthetic_audio_file):
    """Test extracting entire audio file."""
    extractor = AudioSegmentExtractor(synthetic_audio_file)

    duration = extractor.get_duration()
    audio, sr = extractor.extract_segment(0.0, duration)

    # Should extract the full audio
    assert len(audio) == extractor.total_frames or len(audio) == extractor.total_frames - 1


def test_audio_segment_extractor_clamping(synthetic_audio_file):
    """Test that out-of-bounds timestamps are clamped correctly."""
    extractor = AudioSegmentExtractor(synthetic_audio_file)

    # Request segment beyond file duration (with clamping enabled)
    audio, sr = extractor.extract_segment(-1.0, 100.0, clamp=True)

    # Should clamp to [0, duration]
    assert len(audio) > 0


def test_audio_segment_extractor_no_clamp_error(synthetic_audio_file):
    """Test that out-of-bounds raises error when clamp=False."""
    extractor = AudioSegmentExtractor(synthetic_audio_file)

    with pytest.raises(ValueError):
        extractor.extract_segment(-1.0, 0.5, clamp=False)

    with pytest.raises(ValueError):
        extractor.extract_segment(0.0, 100.0, clamp=False)


def test_audio_segment_extractor_missing_file():
    """Test that missing file raises appropriate error."""
    with pytest.raises(FileNotFoundError):
        AudioSegmentExtractor("/nonexistent/file.wav")


# ============================================================================
# Integration Tests for Enrichment
# ============================================================================


@pytest.fixture
def three_seconds(synthetic_audio_file, synthetic_audio):
    import soundfile as sf

    audio, sr = synthetic_audio
    sf.write(synthetic_audio_file, np.tile(audio, 3), sr)
    return synthetic_audio_file


@pytest.mark.heavy
@pytest.mark.requires_models
@pytest.mark.skipif(not EMOTION_AVAILABLE, reason="requires the emotion extra")
def test_enrich_segment_with_audio_state(synthetic_audio_file):
    segment = Segment(id=0, start=0.0, end=1.0, text="Hello world")
    state = enrich_segment_audio(synthetic_audio_file, segment, enable_categorical_emotion=True)
    assert state["extraction_status"] == {
        "prosody": "success",
        "emotion_dimensional": "success",
        "emotion_categorical": "success",
        "errors": [],
    }
    assert state["prosody"]["rate"]["syllables_per_sec"] > 0
    assert state["emotion"]["categorical"]["primary"]
    assert {"valence", "arousal", "dominance"} <= state["emotion"].keys()


@pytest.mark.heavy
@pytest.mark.requires_models
@pytest.mark.skipif(not EMOTION_AVAILABLE, reason="requires the emotion extra")
def test_enrich_transcript_full(three_seconds, sample_transcript):
    result = enrich_transcript_audio(
        sample_transcript, three_seconds, enable_categorical_emotion=True, max_workers=2
    )
    meta = result.meta["audio_enrichment"]
    assert meta["success_count"] == 3
    assert meta["effective_workers"] == 2
    assert [s.id for s in result.segments] == [0, 1, 2]
    for segment in result.segments:
        state = segment.audio_state
        assert state["extraction_status"]["errors"] == []
        assert state["prosody"]["energy"]["db_rms"] is not None
        assert 0 <= state["emotion"]["valence"]["score"] <= 1
        assert state["emotion"]["categorical"]["primary"]


# ============================================================================
# Error Handling Tests
# ============================================================================


def test_segment_extraction_with_invalid_times(synthetic_audio_file):
    """Test that invalid time ranges are handled properly."""
    extractor = AudioSegmentExtractor(synthetic_audio_file)

    # Start > end
    with pytest.raises(ValueError):
        extractor.extract_segment(2.0, 1.0, clamp=False)


def test_segment_extraction_zero_duration(synthetic_audio_file):
    """Test extraction of zero-duration segment."""
    extractor = AudioSegmentExtractor(synthetic_audio_file)

    # Same start and end time - should extract at least 1 frame
    audio, sr = extractor.extract_segment(0.5, 0.5, clamp=True)

    # Should have at least 1 frame
    assert len(audio) >= 1


# ============================================================================
# Partial Enrichment Tests
# ============================================================================


def test_partial_enrichment_prosody_only(synthetic_audio_file):
    segment = Segment(id=0, start=0.0, end=1.0, text="Test")
    state = enrich_segment_audio(synthetic_audio_file, segment, enable_emotion=False)
    assert state["extraction_status"]["prosody"] == "success"
    assert state["extraction_status"]["emotion_dimensional"] == "skipped"
    assert state["extraction_status"]["emotion_categorical"] == "skipped"
    assert state["prosody"]["energy"]["db_rms"] is not None
    assert state["emotion"] is None


@pytest.mark.heavy
@pytest.mark.requires_models
@pytest.mark.skipif(not EMOTION_AVAILABLE, reason="requires the emotion extra")
def test_partial_enrichment_emotion_only(synthetic_audio_file):
    segment = Segment(id=0, start=0.0, end=1.0, text="Test")
    state = enrich_segment_audio(
        synthetic_audio_file,
        segment,
        enable_prosody=False,
        enable_emotion=False,
        enable_categorical_emotion=True,
    )
    assert state["extraction_status"]["prosody"] == "skipped"
    assert state["extraction_status"]["emotion_dimensional"] == "skipped"
    assert state["extraction_status"]["emotion_categorical"] == "success"
    assert set(state["emotion"]) == {"categorical"}
    assert state["emotion"]["categorical"]["primary"]
    assert state["prosody"] is None


def test_audio_state_schema_version(three_seconds, sample_transcript):
    enriched = enrich_transcript_audio(
        sample_transcript, three_seconds, enable_emotion=False, compute_baseline=False
    )
    assert enriched.meta["audio_enrichment"]["speaker_baseline_computed"] is False
    assert len(enriched.segments) == 3
    for segment in enriched.segments:
        assert segment.audio_state["_schema_version"] == AUDIO_STATE_VERSION


@pytest.mark.parametrize("skip", [True, False])
def test_skip_existing_audio_state(skip, synthetic_audio_file):
    existing = {"prosody": {"pitch": {"level": "existing"}}}
    segment = Segment(id=0, start=0.0, end=1.0, text="Test", audio_state=existing)
    transcript = Transcript(synthetic_audio_file.name, "en", [segment])
    config = EnrichmentConfig(
        skip_existing=skip,
        enable_emotion=False,
        enable_speaker_stats=False,
        enable_turn_metadata=False,
    )
    # A skipped segment must not depend on a recording still being available.
    path = synthetic_audio_file.with_name("missing.wav") if skip else synthetic_audio_file
    result = enrich_transcript(transcript, path, config)
    (saved,) = result.segments
    if skip:
        assert saved.audio_state == {"prosody": {"pitch": {"level": "existing"}}}
    else:
        assert saved.audio_state["extraction_status"]["prosody"] == "success"
        assert saved.audio_state["prosody"]["pitch"]["level"] != "existing"
        assert saved.audio_state["_schema_version"] == AUDIO_STATE_VERSION
