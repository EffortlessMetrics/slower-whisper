"""The public demo checks file headers before making any remote request."""

from __future__ import annotations

import wave

import pytest

pytest.importorskip("websockets")

from examples.streaming import websocket_client_demo as demo  # noqa: E402


def write_wav(path, rate=16000, channels=1):
    with wave.open(str(path), "wb") as source:
        source.setnchannels(channels)
        source.setsampwidth(2)
        source.setframerate(rate)
        source.writeframes(bytes(2 * channels * 3217))


@pytest.mark.asyncio
@pytest.mark.parametrize("use_callbacks", [False, True])
@pytest.mark.parametrize("rate,channels", [(16000, 2), (8000, 1)])
async def test_invalid_wav_never_opens_a_websocket(
    tmp_path, monkeypatch, use_callbacks, rate, channels
):
    path = tmp_path / "unsupported.wav"
    write_wav(path, rate, channels)

    async def unexpected(*args, **kwargs):
        pytest.fail("Opened a connection before checking the WAV header")

    monkeypatch.setattr(demo.StreamingClient, "connect", unexpected)
    with pytest.raises(ValueError, match="mono 16000 Hz"):
        await demo.run_demo("ws://localhost/stream", path, 1, False, use_callbacks)


def test_valid_wav_keeps_short_tail_and_reads_incrementally(tmp_path, monkeypatch):
    path = tmp_path / "supported.wav"
    write_wav(path)
    original = wave.Wave_read.readframes
    reads = []

    def measure(self, nframes):
        reads.append(nframes)
        return original(self, nframes)

    monkeypatch.setattr(wave.Wave_read, "readframes", measure)
    chunks = demo.load_audio_chunks(path)
    assert reads == []
    assert len(next(chunks)) == 3200
    assert reads == [1600]
    assert [len(block) for block in chunks] == [3200, 34]
    assert set(reads) == {1600}
