"""Direct Python session contracts, separate from the hosted WebSocket route."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest

from transcription.streaming_asr import StreamingASRConfig
from transcription.streaming_ws import (
    ServerMessageType,
    SessionState,
    WebSocketSessionConfig,
    WebSocketStreamingSession,
)


def pcm(samples: int, value: int = -8000) -> bytes:
    return value.to_bytes(2, "little", signed=True) * samples


class PrefixModel:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio: np.ndarray, **kwargs):
        self.calls.append((len(audio), kwargs))
        text = {8000: "one", 16000: "one two", 4000: "three"}.get(len(audio), "other")
        return [SimpleNamespace(start=0, end=len(audio) / 16000, text=text)], None


@pytest.mark.asyncio
async def test_no_model_never_promotes_audio_to_transcript():
    session = WebSocketStreamingSession()
    await session.start()
    messages = []
    for sequence in range(24):
        messages.extend(await session.process_audio_chunk(pcm(16000), sequence))
    messages.extend(await session.end())
    assert [item.type for item in messages] == [ServerMessageType.SESSION_ENDED]
    assert session.stats.segments_partial == session.stats.segments_finalized == 0
    assert session.stats.chunks_received == 24
    assert session.stats.bytes_received == 24 * 32000


@pytest.mark.asyncio
async def test_only_the_explicit_diarization_hook_needs_a_recording_copy():
    for options in (
        {},
        {"asr_model": PrefixModel()},
        {"config": WebSocketSessionConfig(enable_diarization=True)},
    ):
        session = WebSocketStreamingSession(**options)
        await session.start()
        for sequence in range(3):
            await session.process_audio_chunk(pcm(8000), sequence)
            assert not session._audio_buffer
        await session.end()


@pytest.mark.asyncio
@pytest.mark.parametrize("fragment", ["whole", "random", "odd", "frames"])
async def test_revision_projection_does_not_append_hypotheses_or_repeat_final_work(fragment):
    raw = pcm(16_000) + pcm(1600, 0) + pcm(4_000)
    model = PrefixModel()
    config = StreamingASRConfig(
        min_chunk_duration_sec=0.5,
        max_chunk_duration_sec=1.5,
        vad_silence_duration_sec=0.1,
        beam_size=2,
        language="es",
    )
    session = WebSocketStreamingSession(asr_model=model, asr_config=config)
    rng = random.Random(123)
    events = [await session.start()]
    cursor = 0
    sequence = 0
    while cursor < len(raw):
        length = {"whole": len(raw), "frames": 640, "odd": 201, "random": rng.randint(1, 1750)}[
            fragment
        ]
        events.extend(await session.process_audio_chunk(raw[cursor : cursor + length], sequence))
        cursor += length
        sequence += 1
    events.extend(await session.end())
    assert [e.event_id for e in events] == list(range(1, len(events) + 1))
    assert [n for n, _ in model.calls] == [8000, 16000, 4000]
    assert all(kwargs == {"beam_size": 2, "language": "es"} for _, kwargs in model.calls)
    first, next_, final, last = events[1:-1]
    assert first.segment_id == next_.segment_id == final.segment_id != last.segment_id
    assert [e.payload["revision"] for e in events[1:-1]] == [1, 2, 3, 1]
    assert [e.payload["segment"]["text"] for e in events[1:-1]] == [
        "one",
        "one two",
        "one two",
        "three",
    ]
    assert [
        (e.payload["start_sample"], e.payload["end_sample"], e.payload["final_reason"])
        for e in (final, last)
    ] == [(0, 16000, "vad_boundary"), (17600, 21600, "end_of_stream")]
    assert session.stats.segments_partial == session.stats.segments_finalized == 2
    assert session.stats.bytes_received == len(raw)
    assert session.stats.chunks_received == sequence
    assert session.stats.events_sent == len(events) - 1
    assert session.state is SessionState.ENDED


@pytest.mark.asyncio
async def test_silent_input_runs_no_model_and_has_no_transcription():
    model = PrefixModel()
    session = WebSocketStreamingSession(asr_model=model)
    await session.start()
    assert await session.process_audio_chunk(pcm(32000, 0), 0) == []
    assert [e.type for e in await session.end()] == [ServerMessageType.SESSION_ENDED]
    assert not model.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("during_flush", [False, True])
@pytest.mark.parametrize("invalid", [False, True])
async def test_failure_has_one_terminal_event_and_clears_all_audio(invalid, during_flush, caplog):
    class FailedModel:
        def transcribe(self, audio, **kwargs):
            if invalid:
                return [SimpleNamespace(start=0, end=1, text=123)], None
            raise RuntimeError("sensitive provider message")

    session = WebSocketStreamingSession(asr_model=FailedModel())
    await session.start()
    events = await session.process_audio_chunk(pcm(3200 if during_flush else 16000), 1)
    if during_flush:
        assert not events
        events = await session.end()
    (event,) = events
    assert event.type == ServerMessageType.ERROR
    assert event.payload["code"] == ("asr_output_invalid" if invalid else "asr_inference_failed")
    assert event.payload["recoverable"] is False
    assert session.state is SessionState.ERROR
    assert session.stats.errors == 1
    assert not session._audio_buffer
    assert session._asr_adapter.incremental.active_audio_bytes == 0
    assert "sensitive provider message" not in caplog.text + str(event.to_dict())
    with pytest.raises(RuntimeError):
        await session.process_audio_chunk(pcm(320), 2)


@pytest.mark.asyncio
async def test_odd_terminal_fragment_does_not_retain_a_prefix():
    session = WebSocketStreamingSession(asr_model=PrefixModel())
    await session.start()
    assert await session.process_audio_chunk(pcm(3200) + b"\x01", 1) == []
    (error,) = await session.end()
    assert error.payload["code"] == "streaming_pcm_incomplete"
    assert session._asr_adapter.incremental.active_audio_bytes == 0
    assert session._asr_adapter.framing_metrics.residual_bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [{"sample_rate": 8000}, {"audio_format": "mp3"}])
async def test_direct_model_requires_16khz_pcm(options):
    session = WebSocketStreamingSession(
        config=WebSocketSessionConfig(**options), asr_model=PrefixModel()
    )
    with pytest.raises(ValueError, match="16 kHz"):
        await session.start()
    assert session.state is SessionState.CREATED


@pytest.mark.asyncio
async def test_final_results_direct_session_skips_interim_inference():
    model = PrefixModel()
    session = WebSocketStreamingSession(
        config=WebSocketSessionConfig.from_dict({"partial_results": False}),
        asr_model=model,
        asr_config=StreamingASRConfig(min_chunk_duration_sec=0.5, vad_silence_duration_sec=0.1),
    )
    await session.start()
    assert await session.process_audio_chunk(pcm(16000), 1) == []
    assert model.calls == []
    events = await session.process_audio_chunk(pcm(1600, 0) + pcm(4000), 2)
    events.extend(await session.end())
    assert [e.type for e in events] == ["FINALIZED", "FINALIZED", "SESSION_ENDED"]
    assert [e.payload["text"] for e in events[:-1]] == ["one two", "three"]
    assert [n for n, _ in model.calls] == [16000, 4000]
    assert session.stats.segments_partial == 0
