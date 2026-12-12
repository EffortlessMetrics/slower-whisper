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


@pytest.mark.smoke
@pytest.mark.timeout(120)
def test_cpu_legacy_split_matches_two_independent_model_calls():
    import asyncio

    from transcription.streaming_asr import StreamingASRAdapter, StreamingASRConfig
    from transcription.streaming_pcm import pcm_s16le_to_float32

    fixture = (
        Path(__file__).resolve().parents[1] / "benchmarks/data/asr/audio/status_update_clean.wav"
    )
    with wave.open(str(fixture), "rb") as audio:
        samples = audio.readframes(audio.getnframes())

    model = TranscriptionEngine(
        AsrConfig(model_name="tiny", device="cpu", compute_type="int8", language="en")
    ).model
    config = StreamingASRConfig(
        min_chunk_duration_sec=4, max_chunk_duration_sec=4, language="en", beam_size=2
    )
    adapter = StreamingASRAdapter(model, config)

    async def run():
        first = await adapter.ingest_audio(samples)
        last = await adapter.flush()
        assert await adapter.flush() == []
        return first, last

    first, last = asyncio.run(run())
    boundary = 4 * 16_000 * 2
    for raw, offset, actual in ((samples[:boundary], 0, first), (samples[boundary:], 4, last)):
        segments, _ = model.transcribe(pcm_s16le_to_float32(raw), language="en", beam_size=2)
        reference = [
            (offset + s.start, offset + s.end, s.text.strip()) for s in segments if s.text.strip()
        ]
        assert reference
        assert [(c["start"], c["end"], c["text"]) for c in actual] == reference
    assert adapter.pending_duration_sec == 0


@pytest.mark.smoke
@pytest.mark.timeout(120)
def test_direct_session_real_cpu_revisions_are_invariant_to_odd_byte_boundaries():
    import asyncio

    from transcription.streaming_asr import StreamingASRConfig
    from transcription.streaming_ws import ServerMessageType, WebSocketStreamingSession

    fixture = (
        Path(__file__).resolve().parents[1] / "benchmarks/data/asr/audio/status_update_clean.wav"
    )
    with wave.open(str(fixture), "rb") as audio:
        samples = audio.readframes(audio.getnframes())
    model = TranscriptionEngine(
        AsrConfig(model_name="tiny", device="cpu", compute_type="int8", language="en")
    ).model
    config = StreamingASRConfig(
        min_chunk_duration_sec=4, vad_silence_duration_sec=2, language="en", beam_size=2
    )

    async def run(width):
        session = WebSocketStreamingSession(asr_model=model, asr_config=config)
        events = [await session.start()]
        for sequence, offset in enumerate(range(0, len(samples), width)):
            events.extend(
                await session.process_audio_chunk(samples[offset : offset + width], sequence)
            )
        events.extend(await session.end())
        assert events[-1].type == ServerMessageType.SESSION_ENDED
        assert any(e.type == ServerMessageType.PARTIAL for e in events)
        finals = [e for e in events if e.type == ServerMessageType.FINALIZED]
        assert len(finals) == 1 and finals[0].payload["text"].strip()
        return [(e.event_id, e.segment_id, e.type, e.payload) for e in events[1:-1]]

    assert asyncio.run(run(len(samples))) == asyncio.run(run(537))
