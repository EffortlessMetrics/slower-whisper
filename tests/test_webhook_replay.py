"""Recover failed events through the real CLI and an in-memory HTTP transport."""

from __future__ import annotations

import json
from contextlib import contextmanager
from unittest.mock import AsyncMock

import httpx
import pytest

from transcription import cli, writers
from transcription.integrations import WebhookConfig, WebhookQueueError, WebhookSink
from transcription.integrations import _webhook_queue as queues
from transcription.integrations.events import create_session_started_event
from transcription.integrations.webhooks import HttpResponse
from transcription.models import Segment, Transcript

URL = "https://example.invalid/delivery"


@pytest.fixture
def requests(monkeypatch):
    seen = []
    statuses = iter([400, 400, 204])

    def receive(request):
        seen.append(json.loads(request.content))
        return httpx.Response(next(statuses))

    client = httpx.AsyncClient
    mock = httpx.MockTransport(receive)
    monkeypatch.setattr(httpx, "AsyncClient", lambda: client(transport=mock))
    return seen


@pytest.mark.parametrize("action", ["test", "send"])
def test_cli_restores_the_same_event_and_retires_only_after_success(tmp_path, requests, action):
    queue = tmp_path / "pending" / "failed.json"
    path = tmp_path / "call.json"
    writers.write_json(Transcript("call.wav", "en", [Segment(0, 0, 1, "Hello")]), path)
    command = ["webhook", action]
    if action == "send":
        command += [str(path), "--url"]
    args = [URL, "--dead-letter-path", str(queue)]
    assert cli.main([*command, *args]) == 1
    assert len(requests) == 1
    (pending,) = json.loads(queue.read_bytes())
    assert pending["event"] == requests[0] and pending["attempts"] == 1
    previous = queue.read_bytes()
    retry = ["webhook", "retry", "--url"]
    assert cli.main([*retry, URL + "/other", "--dead-letter-path", str(queue)]) == 1
    assert len(requests) == 1 and queue.read_bytes() == previous
    assert cli.main([*retry, *args]) == 1
    (pending,) = json.loads(queue.read_bytes())
    assert pending["event"] == requests[0] and pending["attempts"] == 2
    assert cli.main([*retry, *args]) == 0
    assert json.loads(queue.read_bytes()) == []
    assert cli.main([*retry, *args]) == 0
    assert requests == [requests[0]] * 3


@pytest.mark.parametrize("bad", [b"[", b"{}", b"[null]", b'[{"event": {}}]'])
def test_invalid_queues_are_never_treated_as_empty_or_replaced(tmp_path, requests, bad):
    path = tmp_path / "pending.json"
    path.write_bytes(bad)
    for action in (["retry", "--url"], ["test"]):
        assert cli.main(["webhook", *action, URL, "--dead-letter-path", str(path)]) == 1
        assert not requests and path.read_bytes() == bad


def test_validate_all_records_before_replaying_the_first_one(tmp_path, requests):
    path = tmp_path / "events.json"
    assert cli.main(["webhook", "test", URL, "--dead-letter-path", str(path)]) == 1
    (first,) = json.loads(path.read_bytes())
    damaged = dict(first, event={"event_type": first["event"]["event_type"]})
    path.write_text(json.dumps([first, damaged]), encoding="utf-8")
    previous = path.read_bytes()
    assert cli.main(["webhook", "retry", "--url", URL, "--dead-letter-path", str(path)]) == 1
    assert len(requests) == 1 and path.read_bytes() == previous


@pytest.mark.parametrize("number", ["NaN", "Infinity", "1e999"])
def test_nonfinite_payload_in_a_later_entry_prevents_all_delivery(tmp_path, requests, number):
    path = tmp_path / "events.json"
    assert cli.main(["webhook", "test", URL, "--dead-letter-path", str(path)]) == 1
    (first,) = json.loads(path.read_bytes())
    event = dict(first["event"], event_id="next", payload={"value": "number"})
    records = json.dumps([first, dict(first, event=event)]).replace('"number"', number)
    path.write_text(records, encoding="utf-8")
    assert cli.main(["webhook", "retry", "--url", URL, "--dead-letter-path", str(path)]) == 1
    assert len(requests) == 1 and path.read_text(encoding="utf-8") == records


@pytest.mark.asyncio
async def test_nonfinite_live_payload_is_rejected_before_delivery(requests):
    event = create_session_started_event("first")
    event.payload["value"] = float("inf")
    sink = WebhookSink(WebhookConfig(url=URL))
    try:
        with pytest.raises(ValueError):
            await sink.send_event(event, blocking=True)
    finally:
        await sink.close()
    assert not requests


def test_queue_must_be_distinct_from_the_input(tmp_path, requests):
    path = tmp_path / "call.json"
    writers.write_json(Transcript("call.wav", "en", [Segment(0, 0, 1, "Hello")]), path)
    previous = path.read_bytes()
    args = ["webhook", "send", str(path), "--url", URL, "--dead-letter-path", str(path)]
    assert cli.main(args) == 1
    assert not requests and path.read_bytes() == previous


@pytest.mark.asyncio
async def test_batch_commits_once_preserves_order_and_honors_clear(tmp_path, monkeypatch):
    writes = []
    atomic = queues.atomic_text

    @contextmanager
    def count(path):
        writes.append(path)
        with atomic(path) as stream:
            yield stream

    path = tmp_path / "queue.json"
    monkeypatch.setattr(queues, "atomic_text", count)
    client = AsyncMock()
    client.post.return_value = HttpResponse(400)
    sink = WebhookSink(WebhookConfig(url=URL, dead_letter_path=path), http_client=client)
    events = [create_session_started_event(str(i)) for i in range(300)]
    assert await sink.send_batch(events, blocking=True) == [False] * 300
    assert writes == [path]
    pending = json.loads(path.read_bytes())
    assert {row["event"]["event_id"] for row in pending} == {event.event_id for event in events}
    assert sink.clear_dead_letter_queue() == 300
    await sink.close()
    assert writes == [path, path] and json.loads(path.read_bytes()) == []


@pytest.mark.asyncio
async def test_failed_publication_is_reported_and_can_be_retried(tmp_path, monkeypatch):
    path = tmp_path / "queue.json"
    client = AsyncMock()
    client.post.return_value = HttpResponse(400)
    config = WebhookConfig(url=URL, dead_letter_path=path)
    sink = WebhookSink(config, http_client=client)
    event = create_session_started_event("first")
    assert not await sink.send_event(event, blocking=True)
    previous = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("could not publish")

    with monkeypatch.context() as context:
        context.setattr(queues.json, "dump", fail)
        with pytest.raises(WebhookQueueError, match="Cannot save"):
            await sink.send_event(create_session_started_event("second"), blocking=True)
        assert path.read_bytes() == previous
        assert len(sink.get_dead_letter_queue()) == 2
        assert not list(tmp_path.glob(".slower-whisper-*"))
    await sink.close()
    assert len(json.loads(path.read_bytes())) == 2


@pytest.mark.asyncio
async def test_failed_clear_and_destination_change_keep_pending_events(tmp_path, monkeypatch):
    config = WebhookConfig(url=URL, dead_letter_path=tmp_path / "queue.json")
    client = AsyncMock()
    client.post.return_value = HttpResponse(400)
    sink = WebhookSink(config, http_client=client)
    assert not await sink.send_event(create_session_started_event("sample"), blocking=True)
    config.url = URL + "/other"
    with pytest.raises(WebhookQueueError, match="original"):
        await sink.retry_dead_letters()
    client.post.assert_awaited_once()

    def fail(*args):
        raise OSError("could not open")

    with monkeypatch.context() as context:
        context.setattr(queues, "atomic_text", fail)
        with pytest.raises(WebhookQueueError, match="Cannot save"):
            sink.clear_dead_letter_queue()
    assert len(sink.get_dead_letter_queue()) == 1
    await sink.close()
    assert len(json.loads((tmp_path / "queue.json").read_bytes())) == 1
