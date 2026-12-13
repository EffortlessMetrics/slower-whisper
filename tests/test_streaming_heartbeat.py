"""Exercise client liveness and event boundaries with the mounted CPU service."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import WebSocket
from fastapi.testclient import TestClient
from test_public_streaming_real_asr import (
    DeterministicEngine,
    pcm,
    receive_json_bounded,
    start_message,
)
from test_streaming_reconnect import application, collect, live_service

from transcription.streaming_client import (
    ClientState,
    ProtocolError,
    StreamEvent,
    StreamingClient,
    StreamingConfig,
)


@pytest.mark.asyncio
async def test_missed_heartbeat_resumes_audio_once_and_restarts_heartbeats(monkeypatch):
    original = WebSocket.send_json
    dropped = asyncio.Event()
    started = asyncio.Event()
    reattached = asyncio.Event()
    responsive = asyncio.Event()

    async def skip_one_reply(self, event, *args, **kwargs):
        if event["type"] == "PONG" and started.is_set() and not dropped.is_set():
            dropped.set()
            return
        await original(self, event, *args, **kwargs)

    def attached(event):
        if event.payload["attachment_epoch"] > 1:
            reattached.set()

    monkeypatch.setattr(WebSocket, "send_json", skip_one_reply)
    async with live_service(application()) as (url, _):
        config = StreamingConfig(
            url=url, ping_interval=0.05, ping_timeout=1, reconnect_attempts=4, reconnect_delay=0.05
        )
        async with StreamingClient(config, on_session_started=attached) as client:
            first = await client.start_session()

            async def observe():
                events = []
                async for event in client.events():
                    events.append(event)
                    if event.type == "PONG" and reattached.is_set():
                        responsive.set()
                return events

            async with asyncio.TaskGroup() as group:
                observed = group.create_task(observe())
                await client.send_audio(pcm(4000, 800))
                started.set()
                await dropped.wait()
                await reattached.wait()
                await responsive.wait()
                assert client.stream_id == first.stream_id
                assert client.stats.resent_chunks == 0
                await client.send_audio(pcm(4000, 800))
                final = await client.end_session()
            events = observed.result()
            assert events[-1].type == "SESSION_ENDED"
            assert events[-1].payload["stats"]["chunks_received"] == 2
            assert sum(e.type == "SESSION_STARTED" for e in events) == 2
            assert [e.event_id for e in events] == sorted({e.event_id for e in events})
            assert [e.payload["text"] for e in final if e.type == "FINALIZED"] == ["samples:8000"]
            assert client.stats.ping_count == client.stats.pong_count + 1
        assert client.state is ClientState.CLOSED
        assert client._ping_task is client._receive_task is None
    assert DeterministicEngine.calls == [8000]


@pytest.mark.parametrize(
    "fields",
    [
        {"event_id": True},
        {"stream_id": ""},
        {"type": ""},
        {"ts_server": None},
        {"ts_server": True},
        {"ts_server": 5.2},
        {"ts_server": -1},
        {"segment_id": 3},
        {"segment_id": ""},
        {"ts_audio_start": "0"},
        {"ts_audio_start": True},
        {"ts_audio_start": -1},
        {"ts_audio_end": float("inf")},
        {"ts_audio_end": float("nan")},
        {"ts_audio_start": 0.25, "ts_audio_end": 0.2},
    ],
)
def test_invalid_event_metadata_is_rejected(fields):
    data = {
        "event_id": 1,
        "stream_id": "stream",
        "type": "FINALIZED",
        "ts_server": 0,
        "payload": {},
    }
    with pytest.raises(ValueError):
        StreamEvent.from_dict({**data, **fields})


@pytest.mark.parametrize("start, end", [(None, None), (0, None), (None, 0.2), (0, 0), (1.25, 1.5)])
def test_optional_audio_times_round_trip_without_inventing_bounds(start, end):
    data = {
        "event_id": 1,
        "stream_id": "stream",
        "type": "FINALIZED",
        "ts_server": 0,
        "payload": {},
        "ts_audio_start": start,
        "ts_audio_end": end,
    }
    event = StreamEvent.from_dict(data)
    assert (event.ts_audio_start, event.ts_audio_end) == (start, end)
    assert StreamEvent.from_dict(event.to_dict()) == event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed", [b"[]", b'{"ts_server":12}', b'{"bad":0}', "bad-clock", "bad-score"]
)
async def test_invalid_wire_data_ends_the_reader_before_delivery(monkeypatch, malformed):
    original = WebSocket.send_json

    async def send(self, event, *args, **kwargs):
        if event["type"] != "FINALIZED":
            return await original(self, event, *args, **kwargs)
        if malformed == "bad-clock":
            body = json.dumps({**event, "ts_audio_start": -1})
        elif malformed == "bad-score":
            body = json.dumps({**event, "payload": {"score": float("nan")}})
        else:
            body = malformed.decode()
        await self.send_text(body)

    monkeypatch.setattr(WebSocket, "send_json", send)
    seen = []
    async with live_service(application()) as (url, _):
        async with StreamingClient(
            StreamingConfig(url=url, ping_interval=0), on_finalized=seen.append
        ) as client:
            await client.start_session()
            await client.send_audio(pcm(4000, 800))
            with pytest.raises(ProtocolError):
                await client.end_session()
            with pytest.raises(ProtocolError):
                await collect(client)
            assert seen == [] and client.stats.finalized_received == 0


def test_idle_session_expires_with_a_terminal_error():
    with TestClient(application(max_session_duration_sec=0.5)) as client:
        with client.websocket_connect("/stream") as socket:
            socket.send_json(start_message())
            started = receive_json_bounded(socket)
            assert started["type"] == "SESSION_STARTED"
            expired = receive_json_bounded(socket)
            assert expired["type"] == "ERROR"
            assert expired["stream_id"] == started["stream_id"]
            assert expired["payload"]["recoverable"] is False
            assert expired["event_id"] > started["event_id"]
    assert not DeterministicEngine.calls
