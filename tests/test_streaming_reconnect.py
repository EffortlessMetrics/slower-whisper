"""Process-local resume through REST, the real ASGI route and the installed client."""

from __future__ import annotations

import asyncio
import socket
import time
from contextlib import asynccontextmanager

import httpx
import pytest
import uvicorn
from fastapi import WebSocket
from fastapi.testclient import TestClient
from test_public_streaming_real_asr import (
    DeterministicEngine,
    app_with_engine,
    audio_message,
    pcm,
    receive_json_bounded,
    reset_engine,
    start_message,
)

from transcription.streaming_client import (
    ConnectionError,
    ProtocolError,
    ReconnectError,
    ResumeGapError,
    StreamEvent,
    StreamingClient,
    StreamingConfig,
)
from transcription.streaming_registry import StreamingSessionRegistry
from transcription.streaming_transport import StreamingTransportLimits


def application(**limits):
    reset_engine()
    app, _ = app_with_engine(DeterministicEngine)
    app.state.streaming_transport_limits = StreamingTransportLimits(**limits)
    return app


def authorization(token):
    return {"Authorization": f"Bearer {token}"}


def resume(sid, token, cursor=0):
    return {
        "type": "RESUME_SESSION",
        "session_id": sid,
        "attach_token": token,
        "last_event_id": cursor,
    }


def rejected(client, message, path="/stream"):
    with client.websocket_connect(path) as socket:
        socket.send_json(message)
        error = receive_json_bounded(socket)
        assert error["type"] == "ERROR"
        assert error["payload"]["code"] == "session_unavailable"
        assert error["payload"]["recoverable"] is False
        return error["payload"]


def detached(client, sid, token):
    # TestClient can return while the ASGI cancellation shield is still settling.
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        response = client.get(f"/stream/sessions/{sid}", headers=authorization(token))
        assert response.status_code == 200, response.text
        data = response.json()
        if data["status"] == "disconnected":
            return data
    pytest.fail("Socket did not release its claim")


def projection(finals):
    return [
        (
            e["payload"]["text"],
            e["payload"]["start_sample"],
            e["payload"]["end_sample"],
            e["payload"]["revision"],
            e["payload"]["final_reason"],
        )
        for e in finals
    ]


def test_resume_after_partial_preserves_pcm_and_replays_only_missed_state(caplog):
    app = application()
    with TestClient(app) as client:
        data = client.post("/stream/sessions", params={"max_gap_sec": 0.5}).json()
        sid, key, path = data["session_id"], data["attach_token"], data["websocket_url"]
        denied = rejected(client, {"type": "START_SESSION"}, path)
        assert rejected(client, resume(sid, "bad")) == denied
        assert rejected(client, resume("str-missing", key)) == denied
        assert rejected(client, resume(sid, key, True)) == denied
        assert rejected(client, resume(sid, key), "/stream?session_id=other") == denied
        assert (
            rejected(client, {**resume(sid, key), "config": {"enable_diarization": True}}) == denied
        )
        assert rejected(client, {"type": "START_SESSION", "attach_token": key}) == denied

        before = pcm(16_000, 700)
        tail = pcm(8_000, 800) + pcm(8_000, 0) + pcm(20_000, 900)
        with client.websocket_connect(path) as first:
            first.send_json(resume(sid, key))
            started = receive_json_bounded(first)
            assert started["type"] == "SESSION_STARTED"
            active = started["payload"]["attach_token"]
            assert active != key and started["payload"]["attachment_epoch"] == 1
            assert rejected(client, resume(sid, active)) == denied
            assert rejected(client, resume(sid, key)) == denied
            for i, chunk in enumerate((before[:1], before[1:777], before[777:]), 1):
                first.send_json(audio_message(chunk, i))
            partial = receive_json_bounded(first)
            assert partial["type"] == "PARTIAL"
            first.send_json(audio_message(tail[:64_001], 4))
            missed = [receive_json_bounded(first) for _ in range(2)]
            assert [event["type"] for event in missed] == ["FINALIZED", "PARTIAL"]
        state = detached(client, sid, active)
        assert state["last_audio_sequence"] == 4
        assert state["last_event_id"] == missed[-1]["event_id"]
        assert state["stats"]["segments_finalized"] == 1
        assert state["config"]["max_gap_sec"] == 0.5
        assert active not in str(state)
        assert rejected(client, resume(sid, key)) == denied
        with client.websocket_connect("/stream") as second:
            second.send_json(resume(sid, active, partial["event_id"]))
            final, pending, ack = [receive_json_bounded(second) for _ in range(3)]
            assert [final, pending] == missed
            assert final["segment_id"] == partial["segment_id"]
            assert ack["type"] == "SESSION_STARTED" and ack["payload"]["resumed"]
            rotated = ack["payload"]["attach_token"]
            assert rotated not in (active, key)
            assert ack["payload"]["attachment_epoch"] == 2
            assert ack["payload"]["replayed_durable"] == 1
            assert ack["payload"]["replayed_transient"] == 1
            assert ack["payload"]["last_audio_sequence"] == 4
            assert ack["payload"]["disconnected_seconds"] >= 0
            assert (
                client.get(f"/stream/sessions/{sid}", headers=authorization(active)).status_code
                == 404
            )
            second.send_json(audio_message(tail[64_001:], 5))
            second.send_json({"type": "END_SESSION"})
            last, ended = [receive_json_bounded(second) for _ in range(2)]
            assert last["type"] == "FINALIZED"
            assert last["segment_id"] == pending["segment_id"] != final["segment_id"]
            assert ended["type"] == "SESSION_ENDED"
            assert ended["payload"]["stats"]["chunks_received"] == 5
            received = [started, partial, final, pending, ack, last, ended]
            assert {event["stream_id"] for event in received} == {sid}
            ids = [event["event_id"] for event in received]
            assert ids == sorted(set(ids))
        assert rejected(client, resume(sid, rotated)) == denied
        with client.websocket_connect("/stream") as uninterrupted:
            uninterrupted.send_json(start_message())
            uninterrupted.send_json(audio_message(before + tail, 1))
            uninterrupted.send_json({"type": "END_SESSION"})
            control = [receive_json_bounded(uninterrupted) for _ in range(6)]
            assert control[-1]["type"] == "SESSION_ENDED"
            assert projection([final, last]) == projection(
                [e for e in control if e["type"] == "FINALIZED"]
            )
    assert all(token not in caplog.text for token in (key, active, rotated))


def test_abandoned_direct_stream_expires_once_and_excludes_new_clients():
    now = [time.monotonic()]
    app = application(disconnect_ttl_sec=5, max_disconnected_sessions=1)
    registry = StreamingSessionRegistry(clock=lambda: now[0])
    app.state.streaming_registry = registry
    with TestClient(app) as client:
        assert registry.running
        with client.websocket_connect("/stream") as socket:
            socket.send_json(start_message())
            started = receive_json_bounded(socket)
            sid, token = started["stream_id"], started["payload"]["attach_token"]
            record = client.portal.call(registry.authorized, sid, token)
            assert record is not None
            socket.send_json(audio_message(pcm(5_000, 1000), 1))
            socket.send_json({"type": "PING", "timestamp": 45})
            assert receive_json_bounded(socket)["payload"]["last_audio_sequence"] == 1
        detached(client, sid, token)
        assert DeterministicEngine.calls == []
        assert client.post("/stream/sessions").status_code == 503
        now[0] += 5
        assert rejected(client, resume(sid, token))
        assert client.portal.call(registry.expire) == 1
        assert client.portal.call(registry.expire) == 0
        assert record.closed.is_set() and record.close_reason == "ttl"
        assert DeterministicEngine.calls == [5_000]
        assert client.post("/stream/sessions").status_code == 201
    assert not registry.running and registry.detached_count == 0
    assert DeterministicEngine.calls == [5_000]


def test_owning_client_can_end_an_active_session_through_rest():
    app = application()
    with TestClient(app) as client, client.websocket_connect("/stream") as socket:
        socket.send_json(start_message())
        started = receive_json_bounded(socket)
        sid, token = started["stream_id"], started["payload"]["attach_token"]
        path = f"/stream/sessions/{sid}"
        assert client.delete(path).status_code == 404
        socket.send_json(audio_message(pcm(8000, 500), 1))
        socket.send_json({"type": "PING"})
        assert receive_json_bounded(socket)["type"] == "PONG"
        assert client.delete(path, headers=authorization(token)).status_code == 200
        assert receive_json_bounded(socket)["type"] == "FINALIZED"
        assert receive_json_bounded(socket)["type"] == "SESSION_ENDED"
        assert client.get(path, headers=authorization(token)).status_code == 404
    assert DeterministicEngine.calls == [8_000]


def test_durable_eviction_has_a_terminal_resume_gap():
    app = application(max_durable_replay_events=1)
    with TestClient(app) as client:
        with client.websocket_connect("/stream") as socket:
            socket.send_json(start_message(max_gap_sec=0.1))
            started = receive_json_bounded(socket)
            sid, token = started["stream_id"], started["payload"]["attach_token"]
            socket.send_json(audio_message((pcm(5000, 1000) + pcm(2000, 0)) * 2, 1))
            assert [receive_json_bounded(socket)["type"] for _ in range(2)] == [
                "FINALIZED",
                "FINALIZED",
            ]
        detached(client, sid, token)
        with client.websocket_connect("/stream") as socket:
            socket.send_json(resume(sid, token, 1))
            error = receive_json_bounded(socket)
            assert error["type"] == "ERROR" and error["payload"]["code"] == "RESUME_GAP"
            assert not error["payload"]["recoverable"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"enable_diarization": True},
        {"enable_categorical_emotion": True},
        {"sample_rate": 8000},
        {"max_gap_sec": float("inf")},
        {"max_gap_sec": float("nan")},
        {"max_gap_sec": True},
        {"max_gap_sec": 0},
        {"max_gap_sec": 10.001},
        {"max_gap_sec": 10**400},
        {"partial_results": "false"},
        {"partial_results": 0},
        {"partial_results": 1},
        {"partial_results": None},
        {"stereo": True},
    ],
)
def test_public_route_rejects_unavailable_modes_before_audio(invalid):
    app = application()
    with TestClient(app) as client, client.websocket_connect("/stream") as socket:
        socket.send_json(start_message(**invalid))
        error = receive_json_bounded(socket)
        assert error["type"] == "ERROR"
        assert error["payload"]["code"] == "streaming_audio_unsupported"
    assert DeterministicEngine.calls == []


@asynccontextmanager
async def live_service(app, *, startup=8, duration=15):
    """Start a real server on a loopback port reserved by this test."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        base = f"127.0.0.1:{listener.getsockname()[1]}"
        config = uvicorn.Config(app, ws="websockets-sansio", log_config=None, access_log=False)
        server = uvicorn.Server(config)
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(startup):
                while not server.started:
                    if task.done():
                        await task
                        pytest.fail("Uvicorn failed to start")
                    await asyncio.sleep(0.005)
            async with asyncio.timeout(duration):
                yield f"ws://{base}/stream", f"http://{base}"
        finally:
            server.should_exit = True
            await asyncio.wait_for(task, 8)


async def collect(client):
    return [event async for event in client.events()]


@pytest.mark.asyncio
async def test_real_client_lifecycle_ping_and_silence():
    async with live_service(application()) as (url, _):
        async with StreamingClient(StreamingConfig(url=url, ping_interval=0)) as client:
            observer = asyncio.create_task(collect(client))
            pong = await client.ping()
            assert pong.type == "PONG" and "server_timestamp" in pong.payload
            assert client.last_event_id == 0
            started = await client.start_session()
            assert started.type == "SESSION_STARTED" and client.stream_id == started.stream_id
            assert client.attach_token and "attach_token" not in started.payload
            await client.send_audio(bytes(32000))
            one, two = await asyncio.gather(client.ping(), client.ping())
            assert one.payload["timestamp"] != two.payload["timestamp"]
            final = await client.end_session()
            assert [event.type for event in final] == ["SESSION_ENDED"]
            assert final[0].payload["stats"]["chunks_received"] == 1
            assert await observer == [pong, started, one, two, final[0]]
            assert client.stats.pong_count == 3
            assert client.attach_token is None


@pytest.mark.asyncio
async def test_real_client_reconnect_keeps_one_reader_and_resends_only_unconfirmed_audio(
    monkeypatch,
):
    app = application()
    callbacks = []
    async with live_service(app) as (url, _):
        config = StreamingConfig(url=url, ping_interval=0, reconnect_delay=0.02)
        async with StreamingClient(config, on_finalized=callbacks.append) as client:
            observer = asyncio.create_task(collect(client))
            started = await client.start_session()
            reader, original = client._receive_task, client.attach_token
            await client.send_audio(pcm(16_000, 1000))
            assert (await client.ping()).payload["last_audio_sequence"] == 1
            # Simulate a write accepted by the socket but lost before the server sees it.
            connection = client._websocket

            async def lose_frame(message):
                await connection.close()

            monkeypatch.setattr(connection, "send", lose_frame)
            await client.send_audio(pcm(4_000, 1000))
            while client.attachment_epoch < 2:
                await asyncio.sleep(0.005)
            assert client._receive_task is reader
            assert client.attach_token != original
            assert client.stream_id == started.stream_id
            assert 1 <= client.stats.reconnect_count <= client.config.reconnect_attempts
            assert client.stats.resent_chunks == 1
            assert (await client.ping()).payload["last_audio_sequence"] == 2
            await client.send_audio(pcm(1000, 700))
            final = await client.end_session()
            received = await observer
            assert [e.type for e in received] == [
                "SESSION_STARTED",
                "PARTIAL",
                "PONG",
                "SESSION_STARTED",
                "PONG",
                "FINALIZED",
                "SESSION_ENDED",
            ]
            assert len(callbacks) == 1 and callbacks[0] == final[0]
            assert callbacks[0].payload["text"] == "samples:21000"
            assert callbacks[0].segment_id == received[1].segment_id
            assert final[-1].payload["stats"]["chunks_received"] == 3
            ids = [e.event_id for e in received]
            assert ids == sorted(set(ids))
    assert DeterministicEngine.calls == [16000, 21000]


@pytest.mark.asyncio
async def test_real_client_manual_handoff_preserves_replay_for_public_observer():
    async with live_service(application()) as (url, base), httpx.AsyncClient(base_url=base) as http:
        record = (await http.post("/stream/sessions")).json()
        sid = record["session_id"]
        config = StreamingConfig(url=url, ping_interval=0)
        async with StreamingClient(config) as first:
            assert await first.resume_session(sid, attach_token=record["attach_token"]) == []
            assert first.attachment_epoch == 1
            token = first.attach_token
            cursor = first.last_event_id
            await first.send_audio(pcm(16000, 1000))
            await first.ping()
        async with StreamingClient(config) as second:
            observer = asyncio.create_task(collect(second))
            replay = await second.resume_session(sid, cursor, attach_token=token)
            assert second.stats.replayed_events == 1
            assert len(replay) == 1 and replay[0].type == "PARTIAL"
            assert second.attachment_epoch == 2
            await second.send_audio(pcm(2000, 700))
            final = await second.end_session()
            received = await observer
            assert [event.type for event in received] == [
                "PARTIAL",
                "SESSION_STARTED",
                "FINALIZED",
                "SESSION_ENDED",
            ]
            assert received[0] == replay[0]
            assert final == received[2:]
            assert final[0].payload["text"] == "samples:18000"
            assert final[0].segment_id == replay[0].segment_id


@pytest.mark.asyncio
@pytest.mark.parametrize("delayed", [False, True])
async def test_ping_before_reattachment_preserves_the_session_cursor(monkeypatch, delayed):
    async with live_service(application()) as (url, base), httpx.AsyncClient(base_url=base) as http:
        client = StreamingClient(StreamingConfig(url=url, ping_interval=0))
        async with client:
            session = (await client.start_session()).stream_id
            await client.send_audio(pcm(4000, 800))
            assert (await client.ping()).payload["last_audio_sequence"] == 1
            token, cursor = client.attach_token, client.last_event_id
        while (await http.get(f"/stream/sessions/{session}", headers=authorization(token))).json()[
            "status"
        ] != "disconnected":
            await asyncio.sleep(0.01)

        if delayed:
            received, resuming = asyncio.Event(), asyncio.Event()
            original = WebSocket.send_json

            async def hold_pong(self, event, *args, **kwargs):
                if event["type"] == "PONG" and "last_audio_sequence" not in event["payload"]:
                    received.set()
                    await resuming.wait()
                await original(self, event, *args, **kwargs)

            async def resume():
                await received.wait()
                resuming.set()
                return await client.resume_session(session)

            monkeypatch.setattr(WebSocket, "send_json", hold_pong)

        async with client:
            if delayed:
                pong, replay = await asyncio.gather(client.ping(), resume())
            else:
                pong = await client.ping()
                assert (client.stream_id, client.attach_token, client.last_event_id) == (
                    session,
                    token,
                    cursor,
                )
                replay = await client.resume_session(session)
            assert pong.stream_id != session and "last_audio_sequence" not in pong.payload
            assert replay == [] and client.stats.replayed_events == 0
            assert client.attachment_epoch == 2
            await client.send_audio(pcm(4000, 800))
            assert (await client.ping()).payload["last_audio_sequence"] == 2
            final = await client.end_session()
            assert final[-1].payload["stats"]["chunks_received"] == 2
            events = await collect(client)
            assert events[0] == pong
            assert all(
                event.stream_id == session and event.event_id > cursor for event in events[1:]
            )
    assert DeterministicEngine.calls == [8000]


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [False, True])
async def test_foreign_pong_cannot_acknowledge_a_session(monkeypatch, active):
    original = WebSocket.send_json

    async def foreign_pong(self, event, *args, **kwargs):
        if event["type"] == "PONG":
            event["stream_id"] = "str-other"
            if active:
                event["payload"].pop("last_audio_sequence")
            else:
                event["payload"]["last_audio_sequence"] = 0
        await original(self, event, *args, **kwargs)

    monkeypatch.setattr(WebSocket, "send_json", foreign_pong)
    async with live_service(application()) as (url, _):
        client = StreamingClient(StreamingConfig(url=url, ping_interval=0))
        async with client:
            session = (await client.start_session()).stream_id
            cursor = client.last_event_id
            if not active:
                await client.close()
                await client.connect()
            with pytest.raises(ProtocolError, match="different stream"):
                await client.ping()
            assert client.stream_id == session and client.last_event_id == cursor
            assert client.stats.pong_count == 0


@pytest.mark.asyncio
async def test_cancelling_a_control_does_not_stop_the_reader(monkeypatch):
    async with live_service(application()) as (url, _):
        async with StreamingClient(StreamingConfig(url=url, ping_interval=0)) as client:
            reader = client._receive_task
            await client.start_session()
            written = asyncio.Event()
            original = client._write

            async def suspended(message):
                await original(message)
                written.set()
                await asyncio.Future()

            with monkeypatch.context() as context:
                context.setattr(client, "_write", suspended)
                operation = asyncio.create_task(client.ping())
                await written.wait()
                operation.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await operation
            await client.ping()
            assert client._receive_task is reader and not reader.done()
            await client.end_session()
            assert [e.type for e in await collect(client)] == [
                "SESSION_STARTED",
                "PONG",
                "PONG",
                "SESSION_ENDED",
            ]


@pytest.mark.asyncio
async def test_exhausted_reconnects_leave_accepted_events_readable(monkeypatch):
    async with live_service(application()) as (url, _):
        config = StreamingConfig(url=url, ping_interval=0, reconnect_delay=0, reconnect_attempts=2)
        async with StreamingClient(config) as client:
            start = await client.start_session()
            pong = await client.ping()

            async def unavailable():
                raise ConnectionError("service unavailable")

            monkeypatch.setattr(client, "_open", unavailable)
            await client._websocket.close()
            received = []
            with pytest.raises(ReconnectError) as failure:
                async for event in client.events():
                    received.append(event)
            assert failure.value.attempts == client.stats.reconnect_count == 2
            assert received == [start, pong]
            assert await collect(client) == []


@pytest.mark.asyncio
async def test_pressure_is_explicit_and_never_acknowledges_a_dropped_event():
    async with live_service(application()) as (url, _):
        config = StreamingConfig(url=url, ping_interval=0, max_pending_events=1)
        async with StreamingClient(config) as client:
            accepted = await client.start_session()
            with pytest.raises(ProtocolError, match="backlog"):
                await client.ping()
            assert client.last_event_id == accepted.event_id
            assert client.stats.events_received == 1 and client.stats.pong_count == 0
            events = client.events()
            assert await anext(events) == accepted
            with pytest.raises(ProtocolError, match="backlog"):
                await anext(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("full", ["observer", "result"])
async def test_rejected_delivery_leaves_control_result_and_cursor_intact(replay, full):
    client = StreamingClient(StreamingConfig(max_pending_events=1))
    client._stream_id = "str-example"
    final = StreamEvent(
        event_id=6, stream_id="str-example", type="FINALIZED", ts_server=1, payload={}
    )
    ended = StreamEvent(
        event_id=7, stream_id="str-example", type="SESSION_ENDED", ts_server=2, payload={}
    )
    events = client.events()
    if full == "observer":
        # This event predates the request, filling only the public queue.
        await client._handle_event(final)
    results = []
    if replay:
        client._resuming = True
        client._replay = results
    else:
        client._final = results
    if full == "result":
        await client._handle_event(final)
        assert await anext(events) == final

    with pytest.raises(ProtocolError, match="backlog"):
        await client._handle_event(ended)
    assert results == ([final] if full == "result" else [])
    assert client.last_event_id == final.event_id
    assert client.stats.events_received == 1
    assert client.stats.replayed_events == int(replay and full == "result")
    await client.close()
    assert [event async for event in events] == ([final] if full == "observer" else [])


def test_failed_first_delivery_is_not_in_replay_history_and_is_recovered_once(monkeypatch):
    app = application()
    original = WebSocket.send_json

    async def fail_final(self, data, *args, **kwargs):
        if data["type"] == "FINALIZED":
            raise OSError("writer disconnected")
        await original(self, data, *args, **kwargs)

    with TestClient(app) as client:
        monkeypatch.setattr(WebSocket, "send_json", fail_final)
        with client.websocket_connect("/stream") as first:
            first.send_json(start_message())
            start = receive_json_bounded(first)
            sid, token = start["stream_id"], start["payload"]["attach_token"]
            first.send_json(audio_message(pcm(8000, 500) + pcm(8000, 0), 1))
            assert first.receive()["type"] == "websocket.close"
        monkeypatch.setattr(WebSocket, "send_json", original)
        state = detached(client, sid, token)
        assert state["last_event_id"] == start["event_id"]
        assert state["replay"]["durable_replay_events"] == 0
        with client.websocket_connect("/stream") as second:
            second.send_json(resume(sid, token, start["event_id"]))
            recovered, ack = receive_json_bounded(second), receive_json_bounded(second)
            assert (
                recovered["type"] == "FINALIZED" and recovered["payload"]["text"] == "samples:8000"
            )
            assert ack["type"] == "SESSION_STARTED" and ack["payload"]["replayed_events"] == 0
            second.send_json({"type": "END_SESSION"})
            assert receive_json_bounded(second)["type"] == "SESSION_ENDED"
    assert DeterministicEngine.calls == [8000]


def test_wire_messages_validate_against_the_shipped_schema():
    import json
    from importlib.resources import files

    from jsonschema import Draft202012Validator

    schema = json.loads(
        files("transcription")
        .joinpath("schemas/stream_event.schema.json")
        .read_text(encoding="utf-8")
    )
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema).evolve(schema={"$ref": "#StableWebSocketEvent"})
    with TestClient(application()) as client, client.websocket_connect("/stream") as connection:
        connection.send_json(start_message())
        connection.send_json(audio_message(pcm(16_000, 900), 1))
        connection.send_json({"type": "PING", "timestamp": 23})
        connection.send_json({"type": "AUDIO_CHUNK", "sequence": 1, "data": "invalid"})
        connection.send_json({"type": "END_SESSION"})
        for kind in ("SESSION_STARTED", "PARTIAL", "PONG", "ERROR", "FINALIZED", "SESSION_ENDED"):
            event = receive_json_bounded(connection)
            assert event["type"] == kind
            # Never include the private credential in an assertion message.
            errors = [(e.json_path, e.validator) for e in validator.iter_errors(event)]
            assert not errors, (kind, errors)
            assert not validator.is_valid({k: v for k, v in event.items() if k != "schema_version"})
            if kind in {"PARTIAL", "FINALIZED"}:
                assert event["payload"]["segment"]["speaker_id"] is None
                without_revision = dict(event["payload"])
                without_revision.pop("revision")
                assert not validator.is_valid({**event, "payload": without_revision})
                for extra in ({"speaker_id": "spk_0"}, {"audio_state": {}}):
                    segment = {**event["payload"]["segment"], **extra}
                    assert not validator.is_valid(
                        {**event, "payload": {**event["payload"], "segment": segment}}
                    )
                assert not validator.is_valid(
                    {**event, "payload": {**event["payload"], "final": kind == "PARTIAL"}}
                )
    with TestClient(application()) as client, client.websocket_connect("/stream") as connection:
        connection.send_json(start_message(enable_diarization=True))
        failure = receive_json_bounded(connection)
        assert failure["type"] == "ERROR"
        validator.validate(failure)


@pytest.mark.asyncio
async def test_replayed_duplicate_is_suppressed_and_live_id_regression_is_an_error():
    client = StreamingClient()
    client._stream_id = "str-example"
    final = StreamEvent(
        event_id=10, stream_id="str-example", type="FINALIZED", ts_server=23, payload={}
    )
    await client._handle_event(final)
    client._resuming = True
    await client._handle_event(final)
    assert client.stats.duplicates_suppressed == 1
    assert client.stats.finalized_received == 1
    client._resuming = False
    with pytest.raises(ProtocolError, match="Non-monotonic"):
        await client._handle_event(final)
    await client.close()
    assert await collect(client) == [final]


@pytest.mark.asyncio
async def test_failed_send_resumes_and_pending_audio_budget_triggers_confirmation(monkeypatch):
    async with live_service(application()) as (url, _):
        config = StreamingConfig(
            url=url, ping_interval=0, max_pending_chunks=1, reconnect_delay=0.02
        )
        async with StreamingClient(config) as client:
            await client.start_session()

            async def failed_write(_data):
                raise OSError("write failed before delivery")

            monkeypatch.setattr(client._websocket, "send", failed_write)
            await client.send_audio(pcm(8000, 1000))
            assert client.stats.resent_chunks == 1 and client.attachment_epoch == 2
            await client.send_audio(pcm(8000, 1000))
            assert client.stats.pong_count == 1
            final = await client.end_session()
            assert final[-1].payload["stats"]["chunks_received"] == 2
            assert len([e for e in await collect(client) if e.type == "FINALIZED"]) == 1


@pytest.mark.asyncio
async def test_resume_gap_fails_the_control_and_is_visible_to_the_observer():
    async with live_service(application()) as (url, base), httpx.AsyncClient(base_url=base) as http:
        created = (await http.post("/stream/sessions")).json()
        async with StreamingClient(StreamingConfig(url=url, ping_interval=0)) as client:
            with pytest.raises(ResumeGapError) as error:
                await client.resume_session(
                    created["session_id"], 80, attach_token=created["attach_token"]
                )
            assert error.value.requested_event_id == 80
            assert [e.payload["code"] for e in await collect(client)] == ["RESUME_GAP"]


def test_unsupported_flags_cannot_be_silently_ignored_outside_config():
    with TestClient(application()) as client:
        assert client.post("/stream/sessions", json={"enable_diarization": True}).status_code == 422
        with client.websocket_connect("/stream") as connection:
            connection.send_json({"type": "START_SESSION", "enable_diarization": True})
            assert (
                receive_json_bounded(connection)["payload"]["code"] == "streaming_audio_unsupported"
            )


def test_server_honors_ten_second_gap_independent_of_ingress_message_limit():
    with (
        TestClient(application(max_decoded_audio_message_bytes=16000)) as client,
        client.websocket_connect("/stream") as connection,
    ):
        connection.send_json(start_message(max_gap_sec=10))
        assert receive_json_bounded(connection)["type"] == "SESSION_STARTED"
        connection.send_json(audio_message(pcm(8000, 900), 1))
        for sequence in range(2, 21):
            connection.send_json(audio_message(pcm(8000, 0), sequence))
        connection.send_json({"type": "PING"})
        assert receive_json_bounded(connection)["type"] == "PONG"
        connection.send_json(audio_message(pcm(8000, 0), 21))
        final = receive_json_bounded(connection)
        assert final["type"] == "FINALIZED" and final["payload"]["text"] == "samples:8000"
        connection.send_json({"type": "END_SESSION"})
        assert receive_json_bounded(connection)["type"] == "SESSION_ENDED"


def test_stable_config_schema_matches_negotiation_and_defaults():
    import json
    from importlib.resources import files

    from jsonschema import Draft202012Validator

    schema = json.loads(
        files("transcription").joinpath("schemas/stream_event.schema.json").read_text()
    )
    config_validator = Draft202012Validator(schema).evolve(
        schema={"$ref": "#StableWebSocketConfig"}
    )
    stable = schema["$defs"]["StableWebSocketConfig"]["properties"]
    defaults = {k: v.get("const", v.get("default")) for k, v in stable.items()}
    config_validator.validate({})
    config_validator.validate(defaults)
    client_defaults = StreamingConfig()
    assert all(
        getattr(client_defaults, k) == v for k, v in defaults.items() if hasattr(client_defaults, k)
    )
    with TestClient(application()) as client:
        response = client.get("/stream/config").json()
        assert response["default_config"] == defaults
        assert response["schemas"] == {
            "config": "stream_event.schema.json#StableWebSocketConfig",
            "server": "stream_event.schema.json#StableWebSocketEvent",
        }
        assert (
            response["message_types"]["server"]
            == schema["$defs"]["StableWebSocketEvent"]["properties"]["type"]["enum"]
        )
        assert response["supported_sample_rates"] == [defaults["sample_rate"]]
        assert response["supported_audio_formats"] == [defaults["audio_format"]]
        assert response["supported_channels"] == [defaults["channels"]]
        gap = stable["max_gap_sec"]
        assert response["max_gap_sec_range"] == [gap["minimum"], gap["maximum"]]
        assert response["optional_live_enrichment"] is False
        assert response["resume"] == {
            "scope": "process",
            "requires_attach_token": True,
            "max_live_attachments": 1,
        }
        for accepted in (
            defaults,
            {"sample_rate": 16000.0, "channels": 1.0},
            {"partial_results": False},
        ):
            config_validator.validate(accepted)
            with client.websocket_connect("/stream") as socket:
                socket.send_json({"type": "START_SESSION", "config": accepted})
                assert receive_json_bounded(socket)["type"] == "SESSION_STARTED"
                socket.send_json({"type": "END_SESSION"})
                assert receive_json_bounded(socket)["type"] == "SESSION_ENDED"
        for invalid in (
            {"enable_diarization": True},
            {"enable_prosody": True},
            {"enable_emotion": True},
            {"enable_categorical_emotion": True},
            {"enable_semantics": True},
            {"channels": 2},
            {"sample_rate": 44100},
            {"audio_format": "mp3"},
            {"max_gap_sec": 10.1},
            {"partial_results": "invalid"},
        ):
            assert not config_validator.is_valid(invalid)
            assert client.post("/stream/sessions", params=invalid).status_code == 422
            with client.websocket_connect("/stream") as socket:
                socket.send_json({"type": "START_SESSION", "config": invalid})
                error = receive_json_bounded(socket)
                assert error["type"] == "ERROR"
                assert error["payload"]["code"] == "streaming_audio_unsupported"
    assert DeterministicEngine.calls == []


def test_final_results_rest_reservation_keeps_unfinished_audio_through_resume():
    with TestClient(application()) as client:
        response = client.post(
            "/stream/sessions", params={"partial_results": "false", "max_gap_sec": 0.5}
        )
        assert response.status_code == 201
        data = response.json()
        assert data["config"]["partial_results"] is False
        sid = data["session_id"]
        with client.websocket_connect(data["websocket_url"]) as ws:
            ws.send_json(resume(sid, data["attach_token"]))
            started = receive_json_bounded(ws)
            token = started["payload"]["attach_token"]
            ws.send_json(audio_message(pcm(24000, 700) + pcm(8000, 0) + pcm(16000, 800), 1))
            missed = receive_json_bounded(ws)
            assert missed["type"] == "FINALIZED"
        assert detached(client, sid, token)["config"]["partial_results"] is False
        assert DeterministicEngine.calls == [24000]
        with client.websocket_connect("/stream") as ws:
            ws.send_json(resume(sid, token, started["event_id"]))
            assert receive_json_bounded(ws) == missed
            ack = receive_json_bounded(ws)
            assert ack["payload"]["replayed_durable"] == 1
            assert ack["payload"]["replayed_transient"] == 0
            ws.send_json(audio_message(pcm(4000, 700), 2))
            ws.send_json({"type": "END_SESSION"})
            last = receive_json_bounded(ws)
            assert projection([missed, last]) == [
                ("samples:24000", 0, 24000, 1, "vad_boundary"),
                ("samples:20000", 32000, 52000, 1, "end_of_stream"),
            ]
            assert receive_json_bounded(ws)["type"] == "SESSION_ENDED"
        assert DeterministicEngine.calls == [24000, 20000]


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
async def test_final_results_client_never_decodes_a_prefix(override):
    async with live_service(application()) as (url, _):
        config = StreamingConfig(url=url, ping_interval=0, partial_results=override)
        async with StreamingClient(config) as client:
            observer = asyncio.create_task(collect(client))
            await client.start_session(**({"partial_results": False} if override else {}))
            await client.send_audio(pcm(48000, 800))
            assert (await client.ping()).payload["last_audio_sequence"] == 1
            assert DeterministicEngine.calls == []
            await client.end_session()
            events = await observer
            assert [e.type for e in events] == [
                "SESSION_STARTED",
                "PONG",
                "FINALIZED",
                "SESSION_ENDED",
            ]
            assert events[-2].payload["text"] == "samples:48000"
            assert events[-1].payload["stats"]["segments_partial"] == 0
            assert DeterministicEngine.calls == [48000]


@pytest.mark.parametrize("value", [None, 0, 1, [], "false"])
def test_final_results_rejects_non_boolean_python_config(value):
    from transcription.streaming_ws import WebSocketSessionConfig

    with pytest.raises(ValueError, match="partial_results"):
        StreamingConfig(partial_results=value)
    with pytest.raises(ValueError, match="partial_results"):
        WebSocketSessionConfig.from_dict({"partial_results": value})
    with pytest.raises(ValueError, match="partial_results"):
        WebSocketSessionConfig(partial_results=value)


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [False, True])
async def test_default_client_omits_new_option_for_older_servers(monkeypatch, override):
    async with live_service(application()) as (url, _):
        config = StreamingConfig(url=url, ping_interval=0, partial_results=not override)
        async with StreamingClient(config) as client:
            request = client._request

            async def check_start(message, *args, **kwargs):
                if message["type"] == "START_SESSION":
                    assert "partial_results" not in message["config"]
                return await request(message, *args, **kwargs)

            monkeypatch.setattr(client, "_request", check_start)
            await client.start_session(**({"partial_results": True} if override else {}))
            await client.send_audio(pcm(16000, 900))
            await client.ping()
            assert DeterministicEngine.calls == [16000]
            await client.end_session()
