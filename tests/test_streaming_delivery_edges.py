"""Failure windows around attachment, handoff, control cancellation and final delivery."""

from __future__ import annotations

import asyncio
import threading

import httpx
import pytest
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.testclient import TestClient
from test_public_streaming_real_asr import (
    DeterministicEngine,
    audio_message,
    pcm,
    receive_json_bounded,
    start_message,
)
from test_streaming_reconnect import (
    application,
    authorization,
    collect,
    detached,
    live_service,
    rejected,
    resume,
)

from transcription.streaming_client import (
    ClientState,
    ConnectionError,
    ProtocolError,
    SessionError,
    StreamEvent,
    StreamingClient,
    StreamingConfig,
)


@pytest.mark.parametrize("source", ["direct", "reservation", "resume"])
def test_stream_is_ready_when_start_reaches_client(monkeypatch, source):
    """Hold the writer after delivery, before send_json returns to the route."""
    sent = WebSocket.send_json
    release = asyncio.Event()

    async def hold_start(self, data, *args, **kwargs):
        await sent(self, data, *args, **kwargs)
        if data["type"] == "SESSION_STARTED":
            await asyncio.wait_for(release.wait(), timeout=5)

    with TestClient(application()) as client:
        message = start_message()
        previous = None
        if source == "reservation":
            created = client.post("/stream/sessions").json()
            previous = created["attach_token"]
            message = resume(created["session_id"], previous)
        elif source == "resume":
            with client.websocket_connect("/stream") as first:
                first.send_json(start_message())
                initial = receive_json_bounded(first)
            previous = initial["payload"]["attach_token"]
            detached(client, initial["stream_id"], previous)
            message = resume(initial["stream_id"], previous, initial["event_id"])

        monkeypatch.setattr(WebSocket, "send_json", hold_start)
        with client.websocket_connect("/stream") as socket:
            socket.send_json(message)
            started = receive_json_bounded(socket)
            try:
                assert started["type"] == "SESSION_STARTED"
                path = f"/stream/sessions/{started['stream_id']}"
                current = started["payload"]["attach_token"]
                status = client.get(path, headers=authorization(current))
                assert status.status_code == 200
                assert status.json()["status"] == "active"
                if previous:
                    assert client.get(path, headers=authorization(previous)).status_code == 404
            finally:
                client.portal.call(release.set)
            socket.send_json({"type": "END_SESSION"})
            assert receive_json_bounded(socket)["type"] == "SESSION_ENDED"


@pytest.mark.parametrize("write_error", [OSError, asyncio.CancelledError])
def test_reservation_can_retry_after_failed_start_write(monkeypatch, write_error):
    original = WebSocket.send_json
    released = threading.Event()

    async def fail_start(self, data, *args, **kwargs):
        if data["type"] == "SESSION_STARTED":
            raise write_error("start write interrupted")
        await original(self, data, *args, **kwargs)

    app = application()
    with TestClient(app) as client:
        reservation = client.post("/stream/sessions").json()
        attach = resume(reservation["session_id"], reservation["attach_token"])
        registry = app.state.streaming_registry
        release = registry.release

        def mark_released(*args, **kwargs):
            release(*args, **kwargs)
            released.set()

        with monkeypatch.context() as fault:
            fault.setattr(WebSocket, "send_json", fail_start)
            fault.setattr(registry, "release", mark_released)
            with client.websocket_connect("/stream") as socket:
                socket.send_json(attach)
                # A close frame alone does not guarantee teardown has finished.
                assert released.wait(timeout=5)
                assert socket.receive()["type"] == "websocket.close"
        with client.websocket_connect("/stream") as retry:
            retry.send_json(attach)
            ready = receive_json_bounded(retry)
            assert ready["type"] == "SESSION_STARTED"
            assert ready["stream_id"] == reservation["session_id"]
            retry.send_json({"type": "END_SESSION"})
            assert receive_json_bounded(retry)["type"] == "SESSION_ENDED"
    assert DeterministicEngine.calls == []


@pytest.mark.parametrize("fail_type", ["FINALIZED", "SESSION_ENDED"])
@pytest.mark.parametrize("write_error", [OSError, asyncio.CancelledError])
def test_failed_terminal_write_can_only_resume_delivery(monkeypatch, fail_type, write_error):
    original = WebSocket.send_json

    async def fail_once(self, data, *args, **kwargs):
        if data["type"] == fail_type:
            raise write_error("simulated terminal writer failure")
        await original(self, data, *args, **kwargs)

    with TestClient(application()) as client:
        with monkeypatch.context() as fault:
            fault.setattr(WebSocket, "send_json", fail_once)
            with client.websocket_connect("/stream") as first:
                first.send_json(start_message())
                started = receive_json_bounded(first)
                sid, token = started["stream_id"], started["payload"]["attach_token"]
                first.send_json(audio_message(pcm(8000, 600), 1))
                first.send_json({"type": "END_SESSION"})
                cursor = started["event_id"]
                if fail_type == "SESSION_ENDED":
                    accepted = receive_json_bounded(first)
                    assert accepted["type"] == "FINALIZED"
                    cursor = accepted["event_id"]
                with pytest.raises(WebSocketDisconnect) as closed:
                    receive_json_bounded(first)
                assert closed.value.code == 1011
        status = detached(client, sid, token)
        assert status["last_event_id"] == cursor
        assert status["stats"]["segments_finalized"] == 1
        with client.websocket_connect("/stream") as second:
            second.send_json(resume(sid, token, cursor))
            if fail_type == "FINALIZED":
                accepted = receive_json_bounded(second)
            assert accepted["type"] == "FINALIZED"
            assert accepted["payload"]["text"] == "samples:8000"
            ended = receive_json_bounded(second)
            assert ended["type"] == "SESSION_ENDED"
            assert ended["event_id"] > accepted["event_id"]
            assert second.receive()["type"] == "websocket.close"
        rejected(client, resume(sid, token, cursor))
    assert DeterministicEngine.calls == [8000]


def test_lost_attachment_reply_can_be_retried_until_peer_progress():
    with TestClient(application()) as client:
        created = client.post("/stream/sessions").json()
        sid, initial = created["session_id"], created["attach_token"]
        url = f"/stream/sessions/{sid}"
        previous = initial
        for epoch in (1, 2, 3):
            with client.websocket_connect("/stream") as peer:
                peer.send_json(resume(sid, initial))
                event = receive_json_bounded(peer)
                assert event["type"] == "SESSION_STARTED"
                assert event["payload"]["attachment_epoch"] == epoch
                current = event["payload"]["attach_token"]
                assert current not in (initial, previous)
                assert client.get(url, headers=authorization(initial)).status_code == 404
                rejected(client, resume(sid, initial))
                if epoch == 3:
                    peer.send_json({"type": "PING", "timestamp": 2})
                    assert receive_json_bounded(peer)["type"] == "PONG"
            detached(client, sid, current)
            if previous != initial:
                rejected(client, resume(sid, previous))
            previous = current
        rejected(client, resume(sid, initial))
        with client.websocket_connect("/stream") as peer:
            peer.send_json(resume(sid, current))
            assert receive_json_bounded(peer)["type"] == "SESSION_STARTED"
            peer.send_json({"type": "END_SESSION"})
            assert receive_json_bounded(peer)["type"] == "SESSION_ENDED"


@pytest.mark.asyncio
async def test_callback_only_has_no_queue_or_hidden_consumer():
    received = []
    config = StreamingConfig(ping_interval=0, max_pending_events=1, callback_only=True)
    async with live_service(application()) as (url, _):
        config.url = url
        async with StreamingClient(config, on_finalized=received.append) as client:
            await client.start_session(max_gap_sec=0.5)
            for _ in range(9):
                await client.send_audio(pcm(8000, 600) + pcm(8000, 0))
                await client.ping()
            await client.send_audio(pcm(8000, 700))
            ended = await client.end_session()
            assert [event.type for event in ended] == ["SESSION_ENDED"]
            assert len(received) == 10 and len({event.segment_id for event in received}) == 10
            assert client.stats.pong_count == 9
            with pytest.raises(RuntimeError, match="callback_only"):
                await anext(client.events())


@pytest.mark.asyncio
@pytest.mark.parametrize("exception", [RuntimeError, asyncio.CancelledError])
async def test_callback_failure_notifies_once_without_stopping_reader(exception, caplog):
    complaints = []

    def fail(_event):
        raise exception("private callback detail")

    def report(event):
        complaints.append(event)
        raise asyncio.CancelledError("private error handler detail")

    async with live_service(application()) as (url, _):
        config = StreamingConfig(url=url, ping_interval=0)
        async with StreamingClient(config, on_session_started=fail, on_error=report) as client:
            original = await client.start_session()
            pong = await client.ping()
            (ended,) = await client.end_session()
            assert await collect(client) == [original, pong, ended]
            (complaint,) = complaints
            assert complaint.is_error and complaint.is_recoverable
            assert complaint.payload["code"] == "callback_error"
            assert complaint.event_id == original.event_id
            assert "private" not in str(complaint.payload) and "private" not in caplog.text


class BlockedSocket:
    def __init__(self):
        self.closed = False
        self.sending = asyncio.Event()

    async def recv(self):
        await asyncio.Future()

    async def send(self, message):
        self.sending.set()

    async def close(self):
        self.closed = True


@pytest.mark.asyncio
async def test_connect_claims_opener_while_draining_previous_reader(monkeypatch):
    client = StreamingClient()
    started, finish = asyncio.Event(), asyncio.Event()
    opened = []

    async def drain():
        started.set()
        await finish.wait()

    async def open_socket():
        opened.append(BlockedSocket())
        return opened[-1]

    monkeypatch.setattr(client, "_open", open_socket)
    client._receive_task = asyncio.create_task(drain())
    await started.wait()
    first = asyncio.create_task(client.connect())
    await asyncio.sleep(0)
    with pytest.raises(RuntimeError):
        await client.connect()
    finish.set()
    await first
    assert len(opened) == 1 and client.is_connected
    await client.close()
    assert opened[0].closed


@pytest.mark.asyncio
async def test_close_invalidates_late_opener_without_closing_new_connection(monkeypatch):
    client = StreamingClient()
    old, new = BlockedSocket(), BlockedSocket()
    opening, go = asyncio.Event(), asyncio.Event()

    async def deferred():
        if opening.is_set():
            return new
        opening.set()
        await go.wait()
        return old

    monkeypatch.setattr(client, "_open", deferred)
    first = asyncio.create_task(client.connect())
    await opening.wait()
    await client.close()
    assert client.state is ClientState.CLOSED
    await client.connect()
    go.set()
    with pytest.raises(ConnectionError, match="closed"):
        await first
    assert old.closed and not new.closed and client._websocket is new
    assert client.state is ClientState.CONNECTED
    await client.close()
    assert new.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_abandoned_start_cannot_acknowledge_another_request(monkeypatch, cancel):
    socket = BlockedSocket()

    async def open_socket():
        return socket

    client = StreamingClient()
    monkeypatch.setattr(client, "_open", open_socket)
    original = client._request

    async def bounded(*args):
        return await original(*args, timeout=10 if cancel else 0.025)

    monkeypatch.setattr(client, "_request", bounded)
    await client.connect()
    pending = asyncio.create_task(client.start_session(max_gap_sec=1.5))
    await asyncio.wait_for(socket.sending.wait(), 2)
    if cancel:
        pending.cancel()
    with pytest.raises(asyncio.CancelledError if cancel else SessionError):
        await pending
    assert socket.closed and client.state is ClientState.CLOSED
    with pytest.raises(RuntimeError):
        await client.start_session(max_gap_sec=0.5)


@pytest.mark.asyncio
async def test_cancel_end_before_send_restores_active_heartbeat(monkeypatch):
    async with live_service(application()) as (url, _):
        async with StreamingClient(StreamingConfig(url=url, ping_interval=60)) as client:
            await client.start_session()
            stopped = asyncio.Event()
            original = client._stop_ping

            async def pause():
                await original()
                stopped.set()
                await asyncio.Future()

            with monkeypatch.context() as suspend:
                suspend.setattr(client, "_stop_ping", pause)
                pending = asyncio.create_task(client.end_session())
                await stopped.wait()
                pending.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await pending
            assert client.has_active_session and client._ping_task and not client._ping_task.done()
            await client.send_audio(pcm(8000, 700))
            assert [event.type for event in await client.end_session()] == [
                "FINALIZED",
                "SESSION_ENDED",
            ]
    assert DeterministicEngine.calls == [8000]


@pytest.mark.asyncio
async def test_manual_handoff_back_to_original_client_uses_latest_sequence():
    async with live_service(application()) as (url, base), httpx.AsyncClient(base_url=base) as http:
        config = StreamingConfig(url=url, ping_interval=0)
        first = StreamingClient(config)
        second = StreamingClient(config)
        token = None
        sid = None
        cursor = 0
        for epoch, client in enumerate((first, second, first), 1):
            async with client:
                if epoch == 1:
                    await client.start_session()
                    sid = client.stream_id
                else:
                    await client.resume_session(sid, cursor, attach_token=token)
                assert client.attachment_epoch == epoch
                await client.send_audio(pcm(2000, 900))
                assert (await client.ping()).payload["last_audio_sequence"] == epoch
                token = client.attach_token
                cursor = client.last_event_id
                if epoch == 3:
                    assert (await client.end_session())[-1].payload["stats"]["chunks_received"] == 3
                    break
            while (await http.get(f"/stream/sessions/{sid}", headers=authorization(token))).json()[
                "status"
            ] != "disconnected":
                await asyncio.sleep(0.01)
        assert DeterministicEngine.calls == [6000]


@pytest.mark.asyncio
async def test_automatic_resume_still_rejects_unissued_sequence():
    client = StreamingClient()
    client._resuming = True
    client._epoch = 1
    event = StreamEvent(
        event_id=3,
        stream_id="stream",
        ts_server=0,
        type="SESSION_STARTED",
        payload={"last_audio_sequence": 55},
    )
    with pytest.raises(ProtocolError, match="unsent audio"):
        client._ack_audio(event)
    await client.close()


@pytest.mark.asyncio
async def test_automatic_recovery_loses_first_resumed_ack(monkeypatch):
    async with live_service(application()) as (url, _):
        config = StreamingConfig(
            url=url, ping_interval=0, reconnect_attempts=5, reconnect_delay=0.025
        )
        async with StreamingClient(config) as client:
            await client.start_session()
            await client.send_audio(pcm(4000, 800))
            await client.ping()
            original = client._read
            lost = asyncio.Event()

            async def drop_first_resumed():
                event = await original()
                if event.type == "SESSION_STARTED" and not lost.is_set():
                    lost.set()
                    await client._websocket.close()
                    raise ConnectionError("lost before acceptance")
                return event

            monkeypatch.setattr(client, "_read", drop_first_resumed)
            await client._websocket.close()
            await lost.wait()
            while client.attachment_epoch < 3:
                await asyncio.sleep(0.005)
            await client.send_audio(pcm(4000, 800))
            assert (await client.ping()).payload["last_audio_sequence"] == 2
            assert (await client.end_session())[0].payload["text"] == "samples:8000"
            assert client.stats.resent_chunks == 0
    assert DeterministicEngine.calls == [8000]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_type", ["FINALIZED", "SESSION_ENDED", "END_SESSION"])
async def test_automatic_recovery_in_end_session(monkeypatch, fail_type):
    dropped = False
    original = WebSocket.send_json

    async def send(self, data, *args, **kwargs):
        nonlocal dropped
        if data["type"] == fail_type and not dropped:
            dropped = True
            raise OSError("lost write")
        await original(self, data, *args, **kwargs)

    async def lost_end(data):
        nonlocal dropped
        dropped = True
        raise OSError("request lost")

    monkeypatch.setattr(WebSocket, "send_json", send)
    async with live_service(application()) as (url, _):
        config = StreamingConfig(
            url=url, ping_interval=0, reconnect_attempts=4, reconnect_delay=0.02
        )
        async with StreamingClient(config) as client:
            await client.start_session()
            await client.send_audio(pcm(8000, 800))
            await client.ping()
            if fail_type == "END_SESSION":
                monkeypatch.setattr(client._websocket, "send", lost_end)
            result = await client.end_session()
            assert dropped
            assert [event.type for event in result] == ["FINALIZED", "SESSION_ENDED"]
            received = await collect(client)
            assert [
                event for event in received if event.type in ("SESSION_ENDED", "FINALIZED")
            ] == result
            assert len({event.event_id for event in received}) == len(received)
            assert result[0].payload["text"] == "samples:8000"
            assert result[1].payload["stats"]["segments_finalized"] == 1
    assert DeterministicEngine.calls == [8000]


@pytest.mark.asyncio
@pytest.mark.parametrize("callback_only", [False, True])
async def test_manual_resume_receives_terminal_delivery_without_reopening(
    monkeypatch, callback_only
):
    original = WebSocket.send_json
    failed = False

    async def drop_final(self, data, *args, **kwargs):
        nonlocal failed
        if data["type"] == "FINALIZED" and not failed:
            failed = True
            raise OSError("final delivery interrupted")
        await original(self, data, *args, **kwargs)

    monkeypatch.setattr(WebSocket, "send_json", drop_final)
    async with live_service(application()) as (url, _):
        config = StreamingConfig(url=url, ping_interval=0, reconnect_attempts=0)
        async with StreamingClient(config) as first:
            started = await first.start_session()
            await first.send_audio(pcm(8000, 800))
            await first.ping()
            token = first.attach_token
            cursor = first.last_event_id
            with pytest.raises(ConnectionError):
                await first.end_session()
            assert failed
        received = []
        config.callback_only = callback_only
        config.max_pending_events = 1 if callback_only else 2
        async with StreamingClient(config, on_finalized=received.append) as second:
            replay = await second.resume_session(started.stream_id, cursor, attach_token=token)
            assert replay[-1].type == "SESSION_ENDED"
            assert second.attach_token is None and not second.has_active_session
            assert len(received) == 1 and received[0].payload["text"] == "samples:8000"
            if callback_only:
                assert len(replay) == 1
            else:
                assert replay == await collect(second) == [received[0], replay[-1]]
    assert DeterministicEngine.calls == [8000]


@pytest.mark.asyncio
async def test_cancel_sent_end_keeps_final_events_observable(monkeypatch):
    async with live_service(application()) as (url, _):
        async with StreamingClient(StreamingConfig(url=url, ping_interval=0)) as client:
            await client.start_session()
            await client.send_audio(pcm(8000, 800))
            await client.ping()
            ready, deliver = asyncio.Event(), asyncio.Event()
            original = client._handle_event

            async def hold(event):
                if event.type == "FINALIZED":
                    ready.set()
                    await deliver.wait()
                await original(event)

            monkeypatch.setattr(client, "_handle_event", hold)
            closing = asyncio.create_task(client.end_session())
            await ready.wait()
            closing.cancel()
            with pytest.raises(asyncio.CancelledError):
                await closing
            deliver.set()
            assert [event.type for event in (await collect(client))[-2:]] == [
                "FINALIZED",
                "SESSION_ENDED",
            ]
            assert not client.has_active_session


@pytest.mark.parametrize("attached", [False, True])
def test_expiration_is_inclusive_at_the_exact_deadline(attached):
    import math

    from transcription.streaming_registry import StreamingSessionRegistry
    from transcription.streaming_transport import StreamingTransportLimits
    from transcription.streaming_ws import WebSocketStreamingSession

    # Starting near a clock boundary can lose precision when subtracting
    # timestamps. Use a time for which (start + 5) - start rounds below 5.
    start = 4095.9
    deadline = start + 5
    limits = StreamingTransportLimits(
        max_session_duration_sec=5 if attached else 60, disconnect_ttl_sec=5
    )
    registry = StreamingSessionRegistry(clock=lambda: start)
    record, _ = registry.create(WebSocketStreamingSession(), limits, reserve=True)
    if attached:
        record.last_detached = None
    assert not record.expired(math.nextafter(deadline, -math.inf))
    assert record.expired(deadline)
