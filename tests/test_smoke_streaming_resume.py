"""Verify real CPU inference across an odd-byte reconnect and an uninterrupted control."""

from __future__ import annotations

import os
import re
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_public_streaming_real_asr import (
    audio_message,
    profile,
    receive_json_bounded,
    start_message,
)
from test_streaming_reconnect import detached, resume

from transcription.service import create_app
from transcription.service_runtime import ASRRuntime


@pytest.mark.smoke
@pytest.mark.timeout(120)
@pytest.mark.skipif(
    os.environ.get("SLOWER_WHISPER_TEST_REAL") != "1",
    reason="Set SLOWER_WHISPER_TEST_REAL=1 to exercise the real tiny CPU runtime",
)
def test_real_cpu_utterances_survive_disconnect():
    with wave.open(
        str(
            Path(__file__).resolve().parents[1]
            / "benchmarks/data/diarization/meeting_dual_voice.wav"
        ),
        "rb",
    ) as source:
        assert (source.getframerate(), source.getsampwidth(), source.getnchannels()) == (
            16000,
            2,
            1,
        )
        audio = source.readframes(source.getnframes())

    def until(socket, kind):
        events = []
        while len(events) < 128:
            event = receive_json_bounded(socket, timeout=40)
            assert event["type"] != "ERROR", event["payload"]["code"]
            if event["type"] == kind:
                return events
            events.append(event)
        pytest.fail(f"Missing {kind}")

    def send(socket, data, size, start):
        for sequence, pos in enumerate(range(0, len(data), size), start):
            socket.send_json(audio_message(data[pos : pos + size], sequence))

    runtime = ASRRuntime(profile())
    app = create_app(runtime_factory=lambda: runtime)
    with TestClient(app) as client:
        assert runtime.ready
        with client.websocket_connect("/stream") as first:
            first.send_json(start_message())
            started = receive_json_bounded(first)
            sid = started["stream_id"]
            token = started["payload"]["attach_token"]
            send(first, audio[:96_001], 6401, 1)
            first.send_json({"type": "PING"})
            before = until(first, "PONG")
            accepted = next(e for e in before if e["type"] == "PARTIAL")
            index = before.index(accepted)
        status = detached(client, sid, token)
        with client.websocket_connect("/stream") as second:
            second.send_json(resume(sid, token, accepted["event_id"]))
            replayed = until(second, "SESSION_STARTED")
            send(second, audio[96_001:], 9147, status["last_audio_sequence"] + 1)
            second.send_json({"type": "END_SESSION"})
            interrupted = before[: index + 1] + replayed + until(second, "SESSION_ENDED")
            assert {event["stream_id"] for event in interrupted} == {sid}
            ids = [event["event_id"] for event in interrupted]
            assert ids == sorted(set(ids))
        with client.websocket_connect("/stream") as uninterrupted:
            uninterrupted.send_json(start_message())
            send(uninterrupted, audio, 96_000, 1)
            uninterrupted.send_json({"type": "END_SESSION"})
            control = until(uninterrupted, "SESSION_ENDED")

    def finals(events):
        return [(e["segment_id"], e["payload"]) for e in events if e["type"] == "FINALIZED"]

    expected = finals(control)
    # The generated meeting mentions Alice twice and discusses a sprint recap.
    words = set(re.findall(r"[a-z]+", " ".join(payload["text"] for _, payload in expected).lower()))
    assert words.intersection({"alice", "sprint", "recap", "deployment", "blockers", "tomorrow"})
    assert len({segment for segment, _ in expected}) == len(expected)
    assert finals(interrupted) == expected
