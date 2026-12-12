"""Real CPU parity between normalized WAV and incremental PCM inputs."""

import wave
from dataclasses import asdict
from pathlib import Path

import pytest

from transcription.asr_engine import TranscriptionEngine
from transcription.config import AsrConfig


@pytest.mark.smoke
@pytest.mark.timeout(120)
def test_cpu_pcm_matches_the_file_engine_with_word_timestamps():
    fixture = (
        Path(__file__).resolve().parents[1] / "benchmarks/data/asr/audio/status_update_clean.wav"
    )
    with wave.open(str(fixture), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
        samples = audio.readframes(audio.getnframes())
    engine = TranscriptionEngine(
        AsrConfig(
            model_name="tiny",
            device="cpu",
            compute_type="int8",
            language="en",
            word_timestamps=True,
        )
    )
    file_result = engine.transcribe_file(fixture)
    pcm_result = engine.transcribe_pcm(samples, sample_rate=16000)
    assert file_result.full_text
    assert any(segment.words for segment in file_result.segments)
    assert asdict(pcm_result) == {**asdict(file_result), "file_name": "active-prefix.wav"}
