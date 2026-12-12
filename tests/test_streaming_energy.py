"""PCM framing and speech decisions for the public route and the older adapter."""

from __future__ import annotations

import math
import random
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from transcription.streaming_asr import StreamingASRAdapter, StreamingASRConfig
from transcription.streaming_revision_controller import PCMChunkEnergyClassifier


@pytest.mark.parametrize("size", [0, 1, 7, 319, 320, 321, 1000, 16_000])
def test_classifier_matches_integer_reference_at_threshold(size: int) -> None:
    rng = random.Random(size)
    for raw in (rng.randbytes(size * 2), b"\x00\x80" * size, b"\xff\x7f" * size, bytes(size * 2)):
        ss = sum(sample * sample for (sample,) in struct.iter_unpack("<h", raw))
        rms = math.sqrt(ss / size) / 32768 if size else 0
        for threshold in (0.0, 0.01, math.nextafter(rms, 0.0), rms, math.nextafter(rms, 1.0)):
            detector = PCMChunkEnergyClassifier(threshold=threshold)
            assert detector.is_speech(raw, sample_rate=16_000) is (rms > threshold)


@pytest.mark.parametrize("frame_ms", [1, 20, 30, 41])
@pytest.mark.parametrize("frame_count", [0, 1, 26, 117])
def test_legacy_full_frames_match_scalar_reference(frame_ms: int, frame_count: int) -> None:
    """Include a partial tail and a threshold between two consecutive float32 values."""
    width = 16 * frame_ms
    rng = np.random.default_rng(17)
    audio = rng.uniform(-1, 1, size=(frame_count + 1) * width - 1).astype(np.float32)
    adapter = StreamingASRAdapter(RecordingModel())
    reference = [
        float(np.sqrt(np.mean(frame**2)))
        for frame in audio[: frame_count * width].reshape(frame_count, width)
    ]
    edge = reference[-1] if reference else 0.5
    for threshold in (0.0, 0.57, math.nextafter(edge, 0.0), edge, 1.0):
        adapter.config.vad_energy_threshold = threshold
        actual = adapter._detect_speech_frames(audio, frame_ms)
        assert actual == [energy > threshold for energy in reference]
        assert all(type(item) is bool for item in actual)


class RecordingModel:
    def __init__(self) -> None:
        self.windows: list[int] = []

    def transcribe(self, audio: np.ndarray, **kwargs: object):
        self.windows.append(audio.size)
        if not audio.any():
            return [], None
        return [SimpleNamespace(start=0.0, end=audio.size / 16000, text="speech")], None


def speech(samples: int) -> bytes:
    return b"\x00\x40" * samples


@pytest.mark.asyncio
async def test_force_split_limits_each_inference_and_counts_silent_windows() -> None:
    """One oversized message crosses several boundaries, including an empty decode."""
    model = RecordingModel()
    adapter = StreamingASRAdapter(model, StreamingASRConfig(max_chunk_duration_sec=0.5))
    first = await adapter.ingest_audio(speech(8000) + bytes(16000) + speech(8000 + 320))
    assert model.windows == [8000, 8000, 8000]
    assert [(c["start"], c["end"]) for c in first] == [(0.0, 0.5), (1.0, 1.5)]
    assert adapter.pending_duration_sec == 0.02
    assert adapter.buffer_duration_sec == 1.52
    last = await adapter.flush()
    assert [(c["start"], c["end"]) for c in last] == [(1.5, 1.52)]
    assert model.windows == [8000, 8000, 8000, 320]
    assert adapter.pending_duration_sec == 0
    assert await adapter.flush() == []


@pytest.mark.asyncio
async def test_next_origin_includes_trimmed_silence_and_empty_flush() -> None:
    model = RecordingModel()
    adapter = StreamingASRAdapter(model, StreamingASRConfig(vad_silence_duration_sec=0.3))
    first = await adapter.ingest_audio(speech(11_200) + bytes(9600))
    assert first[0]["end"] == 0.7
    assert adapter.pending_duration_sec == 0
    assert await adapter.ingest_audio(bytes(16000)) == []
    assert await adapter.flush() == []
    assert await adapter.ingest_audio(speech(8000)) == []
    assert (await adapter.flush())[0]["start"] == 1.5
    assert adapter.buffer_duration_sec == 2.0


@pytest.mark.asyncio
async def test_partial_decode_does_not_advance_origin_or_retain_history() -> None:
    model = RecordingModel()
    adapter = StreamingASRAdapter(
        model, StreamingASRConfig(min_chunk_duration_sec=0.5, max_chunk_duration_sec=1.0)
    )
    for index in range(64):
        partial = await adapter.ingest_audio(speech(8000))
        final = await adapter.ingest_audio(speech(8000))
        assert partial[0]["start"] == final[0]["start"] == index
        assert adapter.pending_duration_sec == 0
    assert adapter.buffer_duration_sec == 64
    assert not any(
        isinstance(value, (np.ndarray, bytes, bytearray)) and len(value)
        for value in vars(adapter).values()
    )
    adapter.reset()
    assert adapter.buffer_duration_sec == 0
    assert (await adapter.ingest_audio(speech(8000)))[0]["start"] == 0


@pytest.mark.asyncio
async def test_speech_in_last_short_frame_is_not_trimmed() -> None:
    model = RecordingModel()
    adapter = StreamingASRAdapter(model)
    # The 800 ms silence window ends in a short 20 ms frame.
    chunks = await adapter.ingest_audio(speech(3200) + bytes(24960) + speech(320))
    assert chunks[0]["end"] == 1.0
    assert adapter.pending_duration_sec == 1.0


@pytest.mark.parametrize("seconds", [0, -1, math.inf, math.nan, 0.00001])
def test_invalid_window_rejected_before_processing(seconds: float) -> None:
    with pytest.raises(ValueError, match="max_chunk_duration_sec"):
        StreamingASRAdapter(RecordingModel(), StreamingASRConfig(max_chunk_duration_sec=seconds))


@pytest.mark.asyncio
async def test_odd_payload_does_not_change_pending_samples() -> None:
    adapter = StreamingASRAdapter(RecordingModel())
    await adapter.ingest_audio(speech(320))
    with pytest.raises(ValueError, match="complete"):
        await adapter.ingest_audio(b"\x00")
    assert adapter.pending_duration_sec == adapter.buffer_duration_sec == 0.02


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_chunk_duration_sec", -0.5),
        ("min_chunk_duration_sec", math.nan),
        ("vad_silence_duration_sec", -2),
        ("vad_silence_duration_sec", math.inf),
        ("vad_energy_threshold", math.nan),
        ("vad_energy_threshold", 1.02),
    ],
)
def test_invalid_vad_setting_rejected_before_processing(field: str, value: float) -> None:
    config = StreamingASRConfig()
    setattr(config, field, value)
    with pytest.raises(ValueError, match=field):
        StreamingASRAdapter(RecordingModel(), config)


@pytest.mark.asyncio
async def test_short_file_only_fallback_preserves_input_samples() -> None:
    import wave
    from pathlib import Path

    seen = []
    pcm = struct.pack("<5h", -32768, -1, 0, 1, 32767) * 320

    class FileModel:
        def transcribe(self, audio: object, **kwargs: object):
            if not isinstance(audio, str):
                raise TypeError("expected a file path")
            with wave.open(audio, "rb") as reader:
                seen.append((Path(audio), reader.readframes(reader.getnframes())))
            return [], None

    adapter = StreamingASRAdapter(FileModel())
    assert await adapter.ingest_audio(pcm) == []
    assert await adapter.flush() == []
    ((path, result),) = seen
    assert result == pcm
    assert not path.exists()
