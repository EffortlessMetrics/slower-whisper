"""Exercise the installed client and ASGI service with real CPU inference on loopback."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest
from test_public_streaming_real_asr import app_with_engine
from test_streaming_reconnect import live_service

from transcription.asr_engine import TranscriptionEngine
from transcription.streaming_client import StreamingClient, StreamingConfig


@pytest.mark.asyncio
@pytest.mark.smoke
@pytest.mark.timeout(120)
async def test_streaming_finals_match_after_odd_packet_resume_without_prefix_decodes():
    fixture = (
        Path(__file__).resolve().parents[1] / "benchmarks/data/asr/audio/status_update_clean.wav"
    )
    with wave.open(str(fixture), "rb") as audio:
        assert (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) == (16000, 1, 2)
        pcm = audio.readframes(audio.getnframes())

    calls = []

    class MeasuredEngine(TranscriptionEngine):
        def transcribe_pcm(self, pcm_s16le, *, sample_rate):
            calls.append(len(pcm_s16le) // 2)
            return super().transcribe_pcm(pcm_s16le, sample_rate=sample_rate)

    def projection(events):
        assert len(events) == 1
        segment = events[0].payload
        assert segment["text"].strip()
        return segment["text"], segment["start_sample"], segment["end_sample"]

    app, runtime = app_with_engine(MeasuredEngine)
    async with live_service(app, startup=75, duration=40) as (url, _):
        assert runtime.ready
        config = StreamingConfig(url=url, ping_interval=0, ping_timeout=30)
        interim, baseline = [], []
        async with StreamingClient(config, interim.append, baseline.append) as client:
            await client.start_session(max_gap_sec=2.0)
            for offset in range(0, len(pcm), 32000):
                await client.send_audio(pcm[offset : offset + 32000])
            await client.end_session()
        assert interim and len(calls) > 1
        expected = projection(baseline)
        assert calls[-1] == expected[2] - expected[1]
        calls.clear()

        interim, resumed = [], []
        cut = 64001
        async with StreamingClient(config, interim.append, resumed.append) as client:
            started = await client.start_session(max_gap_sec=2.0, partial_results=False)
            await client.send_audio(pcm[:cut])
            assert (await client.ping()).payload["last_audio_sequence"] == 1
            token, cursor = client.attach_token, client.last_event_id
        assert not interim and not resumed and not calls
        async with StreamingClient(config, interim.append, resumed.append) as client:
            await client.resume_session(started.stream_id, cursor, attach_token=token)
            assert client.attachment_epoch == 2
            for offset in range(cut, len(pcm), 4097):
                await client.send_audio(pcm[offset : offset + 4097])
            terminal = await client.end_session()
        assert terminal[-1].type == "SESSION_ENDED"
        assert terminal[-1].payload["stats"]["segments_partial"] == 0
        assert not interim
        assert projection(resumed) == expected
        assert calls == [expected[2] - expected[1]]
