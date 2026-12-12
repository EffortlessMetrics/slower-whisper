"""Delivery checks at the HTTP body, retry file and shutdown boundaries."""

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from transcription.integrations.events import create_session_started_event
from transcription.integrations.webhooks import (
    HttpResponse,
    RetryPolicy,
    WebhookConfig,
    WebhookSink,
    verify_webhook_signature,
)

URL = "https://example.invalid/receive"


@pytest.mark.asyncio
async def test_signs_raw_utf8_body_and_reuses_it_for_retries(monkeypatch):
    requests = []

    def capture(request):
        requests.append(request)
        return httpx.Response(503 if len(requests) == 1 else 200)

    transport = httpx.MockTransport(capture)
    client = httpx.AsyncClient(transport=transport)
    monkeypatch.setattr(httpx, "AsyncClient", lambda: client)
    config = WebhookConfig(url=URL, hmac_secret="local-example", retry=RetryPolicy(base_delay=0))
    sink = WebhookSink(config)
    event = create_session_started_event("réunion 一")
    assert await sink.send_event(event, blocking=True)
    await sink.close()
    assert client.is_closed
    assert len(requests) == 2
    assert requests[0].content == requests[1].content
    for request in requests:
        assert json.loads(request.content) == event.to_dict()
        assert verify_webhook_signature(
            request.content, request.headers[config.hmac_header], config.hmac_secret
        )


@pytest.mark.parametrize("limit", [0, -1, 0.5, True])
def test_concurrency_must_be_positive_integer(limit):
    with pytest.raises(ValueError, match="max_concurrency"):
        WebhookConfig.from_dict({"url": URL, "max_concurrency": limit})


@pytest.mark.asyncio
async def test_batch_workers_shared_limit_and_ordered_partial_results():
    client = AsyncMock()
    active = peak = 0

    async def post(url, *, json, **kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return HttpResponse(400 if json["source"] == "bad" else 200)

    client.post.side_effect = post
    config = WebhookConfig.from_dict({"url": URL, "max_concurrency": 3})
    sink = WebhookSink(config, http_client=client)
    events = [create_session_started_event("bad" if i == 1 else str(i)) for i in range(120)]
    first, second = await asyncio.gather(
        *(sink.send_batch(events, blocking=True) for _ in range(2))
    )
    assert first == second == [i != 1 for i in range(120)]
    assert peak == 3
    assert len(sink.get_dead_letter_queue()) == 2
    assert all(e.attempts == 1 for e in sink.get_dead_letter_queue())
    await sink.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["single", "batch", "retry"])
async def test_shutdown_joins_blocking_work_once_despite_cancelled_waiter(tmp_path, mode):
    client = AsyncMock()
    started = asyncio.Event()
    unblock = asyncio.Event()

    async def hold(*args, **kwargs):
        started.set()
        await unblock.wait()
        return HttpResponse(200)

    path = tmp_path / "dead.json"
    sink = WebhookSink(WebhookConfig(url=URL, dead_letter_path=path), http_client=client)
    event = create_session_started_event("meeting")
    if mode == "retry":
        client.post.return_value = HttpResponse(400)
        assert not await sink.send_event(event, blocking=True)
        operation = sink.retry_dead_letters()
    elif mode == "batch":
        operation = sink.send_batch([event], blocking=True)
    else:
        operation = sink.send_event(event, blocking=True)

    client.post.side_effect = hold
    delivery = asyncio.create_task(operation)
    await asyncio.wait_for(started.wait(), 2)
    closing = asyncio.create_task(sink.close())
    await asyncio.sleep(0)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    client.close.assert_not_awaited()
    with pytest.raises(RuntimeError, match="closed"):
        await sink.send_event(event)
    unblock.set()
    await asyncio.wait_for(asyncio.gather(delivery, sink.close(), sink.close()), 2)
    client.close.assert_awaited_once()
    assert not sink.get_dead_letter_queue()
    assert json.loads(path.read_text()) == []


@pytest.mark.asyncio
async def test_cancelled_retries_and_closed_sink_preserve_pending_disk_entries(tmp_path):
    path = tmp_path / "dead.json"
    config = WebhookConfig(url=URL, dead_letter_path=path)
    client = AsyncMock()
    client.post.return_value = HttpResponse(400)
    sink = WebhookSink(config, http_client=client)
    events = [create_session_started_event(str(i)) for i in range(4)]
    assert await sink.send_batch(events, blocking=True) == [False] * len(events)
    client.post.side_effect = [HttpResponse(200), asyncio.CancelledError()]
    with pytest.raises(asyncio.CancelledError):
        await sink.retry_dead_letters()
    await sink.close()
    with pytest.raises(RuntimeError, match="closed"):
        await sink.retry_dead_letters()
    restored = WebhookSink(config, http_client=client)
    assert [item.event["event_id"] for item in restored.get_dead_letter_queue()] == [
        e.event_id for e in events[1:]
    ]
    await restored.close()
