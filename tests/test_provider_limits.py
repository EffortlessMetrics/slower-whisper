"""Request admission and accounting using a controlled provider and a virtual clock."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from transcription import llm_guardrails
from transcription.llm_guardrails import (
    CostBudgetExceeded,
    GuardedLLMProvider,
    LLMGuardrails,
    RateLimitExceeded,
    RequestTimeout,
)
from transcription.llm_provider import LLMConfig, LLMResponse


def guarded(limits, *, response=None, side_effect=None, provider="openai"):
    backend = SimpleNamespace(
        config=LLMConfig(provider=provider, max_tokens=1000),
        complete=AsyncMock(
            return_value=response or LLMResponse("{}", tokens_used=500), side_effect=side_effect
        ),
    )
    return GuardedLLMProvider(backend, limits)


@pytest.mark.asyncio
@pytest.mark.parametrize("warning", [True, False])
@pytest.mark.parametrize("block", [True, False])
@pytest.mark.parametrize("field", ["system", "user"])
async def test_warning_and_blocking_are_independent(caplog, warning, block, field):
    address = "test@example.invalid"
    prompts = {"system": "hello", "user": "hello", field: address}
    limits = LLMGuardrails(pii_warning=warning, block_on_pii=block)
    client = guarded(limits)
    if block:
        with pytest.raises(ValueError, match="PII detected") as caught:
            await client.complete(**prompts)
        assert address not in str(caught.value)
        client.provider.complete.assert_not_called()
    else:
        await client.complete(**prompts)
        client.provider.complete.assert_awaited_once()
    assert ("PII detected" in caplog.text) == warning
    assert address not in caplog.text
    assert limits.stats.pii_warnings_count == int(warning)


class Clock:
    def __init__(self):
        self.now = 0.0
        self.waiters = []

    def monotonic(self):
        return self.now

    async def sleep(self, seconds):
        assert seconds > 0
        future = asyncio.get_running_loop().create_future()
        self.waiters.append(future)
        await future

    async def advance(self, seconds):
        # Wake even early sleepers. A wake-up alone never grants a token.
        self.now += seconds
        waiters, self.waiters = self.waiters, []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)
        await asyncio.sleep(0)
        await asyncio.sleep(0)  # let the next caller take its turn


@pytest.mark.asyncio
async def test_early_wakeup_and_cancellation_do_not_grant_extra_tokens(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(llm_guardrails, "time", clock)
    limits = LLMGuardrails(rate_limit_rpm=60)
    monkeypatch.setattr(llm_guardrails, "sleep", clock.sleep)
    for _ in range(60):
        assert await limits.check_rate_limit() is None
    tasks = [asyncio.create_task(limits.check_rate_limit()) for _ in range(4)]
    try:
        await asyncio.sleep(0)
        assert len(clock.waiters) == 1
        tasks[1].cancel()
        await clock.advance(0.25)
        assert sum(t.done() for t in tasks) == 1
        for i, delta in enumerate((0.75, 1, 1), start=1):
            await clock.advance(delta)
            assert sum(t.done() for t in tasks) == i + 1
        assert [t.result() for t in tasks if not t.cancelled()] == [1, 2, 3]
        assert limits.stats.rate_limited_count == 4
        with pytest.raises(RateLimitExceeded) as caught:
            await limits.check_rate_limit(block=False)
        assert caught.value.wait_seconds == 1
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize("rpm", [0, -1, False, 0.5, float("nan")])
def test_invalid_token_bucket_never_starts_a_wait(rpm):
    with pytest.raises(ValueError, match="rate_limit_rpm"):
        LLMGuardrails(rate_limit_rpm=rpm)


@pytest.mark.asyncio
async def test_cancelled_leader_hands_off_to_another_event_loop(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(llm_guardrails, "time", clock)
    monkeypatch.setattr(llm_guardrails, "sleep", clock.sleep)
    limits = LLMGuardrails(rate_limit_rpm=1)
    await limits.check_rate_limit()
    first = asyncio.create_task(limits.check_rate_limit())
    await asyncio.sleep(0)
    assert len(clock.waiters) == 1
    loop = asyncio.get_running_loop()
    queued = asyncio.Event()

    async def follower():
        task = asyncio.create_task(limits.check_rate_limit())
        await asyncio.sleep(0)
        loop.call_soon_threadsafe(queued.set)
        return await asyncio.wait_for(task, 5)

    other = asyncio.create_task(asyncio.to_thread(asyncio.run, follower()))
    try:
        await asyncio.wait_for(queued.wait(), 5)
        assert len(clock.waiters) == 1
        clock.now = 60
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await other == 60
        assert limits.stats.rate_limited_count == 2
    finally:
        first.cancel()
        await asyncio.gather(first, other, return_exceptions=True)


@pytest.mark.parametrize("name", ["anthropic", "openai"])
def test_history_can_be_blocked_without_logging_the_input(name, caplog):
    from transcription.semantic_adapter import ChunkContext, create_adapter

    limits = LLMGuardrails(pii_warning=False, block_on_pii=True)
    client = create_adapter(name, api_key="test-key", guardrails=limits, max_retries=0)
    client._provider.complete = AsyncMock()
    value = "example@example.invalid"
    context = ChunkContext(previous_chunks=[value])
    result = client.annotate_chunk("next question", context)
    assert result.confidence == 0 and "PII detected" in result.raw_model_output["error"]
    assert value not in str(result.raw_model_output) and value not in caplog.text
    client._provider.complete.assert_not_called()


@pytest.mark.parametrize("budget", [-1.0, False, float("nan")])
def test_invalid_budget_cannot_disable_admission(budget):
    with pytest.raises(ValueError, match="cost_budget_usd"):
        LLMGuardrails(cost_budget_usd=budget)


@pytest.mark.asyncio
async def test_multiple_clients_share_the_same_pending_estimates():
    async def delayed(*args):
        await asyncio.sleep(0)
        return LLMResponse("{}", tokens_used=500)

    limits = LLMGuardrails(cost_budget_usd=0.007)
    clients = [guarded(limits, side_effect=delayed) for _ in range(20)]
    results = await asyncio.gather(
        *(c.complete("a", "bc") for c in clients), return_exceptions=True
    )
    assert sum(isinstance(r, CostBudgetExceeded) for r in results) == 19
    assert sum(isinstance(r, LLMResponse) for r in results) == 1
    assert sum(c.provider.complete.await_count for c in clients) == 1
    assert limits.stats.total_requests == 1
    assert limits.stats.budget_exceeded_count == 19


@pytest.mark.asyncio
async def test_waiter_rechecks_budget_before_dispatch(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(llm_guardrails, "time", clock)
    limits = LLMGuardrails(rate_limit_rpm=1, cost_budget_usd=0.007)
    await limits.check_rate_limit()
    monkeypatch.setattr(llm_guardrails, "sleep", clock.sleep)
    client = guarded(limits)
    task = asyncio.create_task(client.complete("a", "bc"))
    await asyncio.sleep(0)
    assert clock.waiters
    limits.track_cost("gpt-4o", 0, 500)
    await clock.advance(60)
    with pytest.raises(CostBudgetExceeded):
        await asyncio.wait_for(task, 5)
    client.provider.complete.assert_not_called()
    assert await limits.check_rate_limit(block=False) is None


@pytest.mark.parametrize("input_tokens,output_tokens", [(-1, 0), (1, -2)])
def test_negative_token_counts_cannot_erase_usage(input_tokens, output_tokens):
    limits = LLMGuardrails()
    with pytest.raises(ValueError):
        limits.track_cost("gpt-4o", input_tokens, output_tokens)
    assert limits.stats.total_cost_usd == limits.stats.total_tokens_used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", ["reset_budget", "reset_stats"])
async def test_pending_budget_survives_reset_and_releases_on_cancellation(reset):
    started = asyncio.Event()

    async def wait(*args):
        started.set()
        await asyncio.Future()

    limits = LLMGuardrails(cost_budget_usd=0.007)
    first = asyncio.create_task(guarded(limits, side_effect=wait).complete("a", "bc"))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        getattr(limits, reset)()
        with pytest.raises(CostBudgetExceeded):
            limits.check_budget(0.005)
        with pytest.raises(CostBudgetExceeded):
            await guarded(limits).complete("a", "bc")
    finally:
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
    assert limits.stats.total_cost_usd == 0
    await guarded(limits).complete("a", "bc")
    assert limits.stats.total_requests == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [(OSError("failure"), OSError), (TimeoutError(), RequestTimeout)],
)
async def test_failed_calls_return_their_reservation(error, expected):
    limits = LLMGuardrails(cost_budget_usd=0.007)
    with pytest.raises(expected):
        await guarded(limits, side_effect=error).complete("a", "bc")
    assert limits.stats.total_cost_usd == 0
    await guarded(limits).complete("a", "bc")
    assert limits.stats.total_requests == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "usage", "expected"),
    [
        ("openai", {"prompt_tokens": 8, "completion_tokens": 2}, 40),
        ("anthropic", {"input_tokens": 8, "output_tokens": 2}, 54),
    ],
)
async def test_reported_token_split_takes_precedence_over_length(name, usage, expected):
    limits = LLMGuardrails()
    raw = SimpleNamespace(usage=SimpleNamespace(**usage))
    response = LLMResponse("{}", tokens_used=10, raw_response=raw)
    await guarded(limits, response=response, provider=name).complete("a", "bc")
    assert limits.stats.total_tokens_used == 10
    assert limits.stats.total_cost_usd == pytest.approx(expected / 1_000_000)


@pytest.mark.asyncio
async def test_unreported_usage_retains_estimate_without_inventing_tokens():
    limits = LLMGuardrails(cost_budget_usd=0.007)
    client = guarded(limits, response=LLMResponse("{}"))
    await client.complete("a", "bc")
    assert limits.stats.total_requests == 1
    assert limits.stats.total_tokens_used == 0
    assert limits.stats.total_cost_usd == pytest.approx(limits.estimate_cost("gpt-4o", 1, 500))
    with pytest.raises(CostBudgetExceeded):
        await client.complete("a", "bc")
    client.provider.complete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "split",
    [
        {"prompt_tokens": -1, "completion_tokens": 11},
        {"prompt_tokens": 10, "completion_tokens": 10},
        {"prompt_tokens": None, "completion_tokens": 1},
    ],
)
async def test_inconsistent_usage_cannot_change_the_reported_total(split):
    limits = LLMGuardrails()
    raw = SimpleNamespace(usage=SimpleNamespace(**split))
    response = LLMResponse("{}", tokens_used=10, raw_response=raw)
    await guarded(limits, response=response).complete("a", "bc")
    assert limits.stats.total_tokens_used == 10
    assert limits.stats.total_cost_usd == limits.estimate_cost("gpt-4o", 1, 9)


@pytest.mark.asyncio
async def test_warning_only_budget_admits_and_records_each_call(caplog):
    limits = LLMGuardrails(cost_budget_usd=0.0, block_on_budget=False)
    client = guarded(limits)
    await asyncio.gather(*(client.complete("a", "bc") for _ in range(8)))
    assert client.provider.complete.await_count == 8
    assert limits.stats.total_requests == 8
    assert limits.stats.budget_exceeded_count == 8
    assert caplog.text.count("Cost budget exceeded") == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [0, -1])
async def test_invalid_rate_after_reconfiguration_fails_before_sleep(rate, monkeypatch):
    limits = LLMGuardrails(rate_limit_rpm=1)
    await limits.check_rate_limit()
    limits.rate_limit_rpm = rate
    unexpected = AsyncMock(side_effect=AssertionError("cannot refill at this rate"))
    monkeypatch.setattr(llm_guardrails, "sleep", unexpected)
    with pytest.raises(ValueError, match="rate_limit_rpm"):
        await limits.check_rate_limit()
    unexpected.assert_not_awaited()


@pytest.mark.asyncio
async def test_out_of_order_cancellations_return_even_small_reservations():
    # A small estimate must survive cancellation of a much larger one.
    events = [asyncio.Event(), asyncio.Event()]

    async def hold(system, user):
        events[int(user)].set()
        await asyncio.Future()

    limits = LLMGuardrails()
    clients = [guarded(limits, side_effect=hold) for _ in events]
    clients[0].config.max_tokens = 10_000
    tasks = [asyncio.create_task(client.complete("a", str(i))) for i, client in enumerate(clients)]
    try:
        for event in events:
            await asyncio.wait_for(event.wait(), 5)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        limits.cost_budget_usd = limits.estimate_cost("gpt-4o", 0, 500)
        with pytest.raises(CostBudgetExceeded) as error:
            limits.check_budget()
        assert error.value.current_cost == limits.cost_budget_usd
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert limits.check_budget()
    assert limits.stats.total_cost_usd == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["anthropic", "openai"])
async def test_synchronous_bridge_cannot_wait_on_its_own_loop(monkeypatch, name):
    from transcription.semantic_adapter import ChunkContext, create_adapter

    clock = Clock()
    monkeypatch.setattr(llm_guardrails, "time", clock)
    monkeypatch.setattr(llm_guardrails, "sleep", clock.sleep)
    limits = LLMGuardrails(rate_limit_rpm=1)
    await limits.check_rate_limit()
    leader = guarded(limits)
    first = asyncio.create_task(leader.complete("system", "one"))
    client = create_adapter(
        name, api_key="test-key", guardrails=limits, timeout_ms=100, max_retries=0
    )
    client._provider.complete = AsyncMock(return_value=LLMResponse('{"topics":["one"]}'))
    try:
        await asyncio.sleep(0)
        assert len(clock.waiters) == 1
        result = client.annotate_chunk("two", ChunkContext())
        assert result.confidence == 0 and result.raw_model_output["error_type"] == "rate_limit"
        with pytest.raises(RateLimitExceeded) as caught:
            client.complete_prompt("system", "three")
        assert caught.value.wait_seconds == 120

        # No worker or retry can make progress until the caller returns to its loop.
        import concurrent.futures

        def unexpected(*args, **kwargs):
            raise AssertionError("synchronous request tried to start a worker")

        with monkeypatch.context() as no_worker:
            no_worker.setattr(concurrent.futures.ThreadPoolExecutor, "submit", unexpected)
            client._max_retries = 3
            with pytest.raises(RateLimitExceeded):
                client._make_request_sync("system", "four")
            with pytest.raises(RateLimitExceeded):
                client.complete_prompt("system", "five")
            result = client.annotate_chunk("six", ChunkContext())
            assert result.raw_model_output["error_type"] == "rate_limit"
        client._provider.complete.assert_not_called()
        assert limits.stats.rate_limited_count == 6
        assert limits.stats.timeout_count == 0
        await clock.advance(60)
        await asyncio.wait_for(first, 2)
        assert not limits._waiters and limits._pending == 0
        await clock.advance(60)
        assert client.complete_prompt("system", "seven") == '{"topics":["one"]}'
        client._provider.complete.assert_awaited_once()
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["anthropic", "openai"])
async def test_async_cloud_requests_wait_in_order_with_direct_calls(monkeypatch, name):
    from transcription.semantic_adapter import ChunkContext, create_adapter

    clock = Clock()
    monkeypatch.setattr(llm_guardrails, "time", clock)
    monkeypatch.setattr(llm_guardrails, "sleep", clock.sleep)
    limits = LLMGuardrails(rate_limit_rpm=1)
    await limits.check_rate_limit()
    client = create_adapter(name, api_key="test-key", guardrails=limits, max_retries=0)
    client._provider.complete = AsyncMock(return_value=LLMResponse('{"topics":["sample"]}'))
    prompt = client.complete_prompt_async
    annotate = client.annotate_chunk_async
    direct = guarded(limits)
    tasks = [
        asyncio.create_task(direct.complete("system", "first")),
        asyncio.create_task(annotate("second", ChunkContext())),
        asyncio.create_task(prompt("system", "cancelled")),
        asyncio.create_task(prompt("system", "last")),
    ]
    try:
        for _ in range(3):
            await asyncio.sleep(0)
        assert len(limits._waiters) == 4
        tasks[2].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[2]
        assert len(limits._waiters) == 3
        await clock.advance(60)
        await asyncio.wait_for(tasks[0], 2)
        client._provider.complete.assert_not_called()
        await clock.advance(60)
        result = await asyncio.wait_for(tasks[1], 2)
        assert result.normalized.topics == ["sample"]
        assert not tasks[3].done()
        await clock.advance(60)
        assert await asyncio.wait_for(tasks[3], 2) == '{"topics":["sample"]}'
        assert client._provider.complete.await_count == 2
        assert limits.stats.total_requests == 3
        assert not limits._waiters and limits._pending == 0
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_synchronous_bridge_can_wait_behind_a_different_running_loop(monkeypatch):
    from transcription.semantic_adapter import OpenAISemanticAdapter

    clock = Clock()
    monkeypatch.setattr(llm_guardrails, "time", clock)
    monkeypatch.setattr(llm_guardrails, "sleep", clock.sleep)
    limits = LLMGuardrails(rate_limit_rpm=2)
    for _ in range(2):
        await limits.check_rate_limit()
    caller = asyncio.get_running_loop()
    queued = asyncio.Event()
    take_slot = limits._take_slot

    def observe(estimate, ahead):
        result = take_slot(estimate, ahead)
        if ahead:
            caller.call_soon_threadsafe(queued.set)
        return result

    monkeypatch.setattr(limits, "_take_slot", observe)
    first = asyncio.create_task(limits.check_rate_limit())
    await asyncio.sleep(0)
    adapter = OpenAISemanticAdapter(
        api_key="test-key", guardrails=limits, timeout_ms=5000, max_retries=0
    )
    adapter._provider.complete = AsyncMock(return_value=LLMResponse("done"))

    async def on_another_loop():
        return adapter.complete_prompt("system", "second")

    other = asyncio.create_task(asyncio.to_thread(asyncio.run, on_another_loop()))
    try:
        await asyncio.wait_for(queued.wait(), 5)
        adapter._provider.complete.assert_not_called()
        await clock.advance(60)
        assert await first == 60
        assert await asyncio.wait_for(other, 5) == "done"
        adapter._provider.complete.assert_awaited_once()
        assert not limits._waiters and limits._pending == 0
    finally:
        first.cancel()
        await asyncio.gather(first, other, return_exceptions=True)


@pytest.mark.asyncio
async def test_async_annotation_uses_the_same_retry_and_failure_contract():
    from transcription.semantic_adapter import AnthropicSemanticAdapter, ChunkContext

    limits = LLMGuardrails()
    adapter = AnthropicSemanticAdapter(
        api_key="test-key", guardrails=limits, max_retries=1, max_backoff_ms=0
    )
    adapter._provider.complete = AsyncMock(
        side_effect=[
            RuntimeError("temporary network error"),
            LLMResponse('{"topics":["retry"]}'),
            LLMResponse("malformed"),
            asyncio.CancelledError(),
            LLMResponse("legacy"),
        ]
    )
    result = await adapter.annotate_chunk_async("retry", ChunkContext())
    assert result.normalized.topics == ["retry"]
    assert result.raw_model_output["retry_history"][0]["action"] == "retry"
    result = await adapter.annotate_chunk_async("invalid", ChunkContext())
    assert result.confidence == 0 and result.raw_model_output["error_type"] == "malformed"
    with pytest.raises(asyncio.CancelledError):
        await adapter.annotate_chunk_async("cancel", ChunkContext())
    assert not limits._waiters and limits._pending == 0
    assert adapter._make_request_sync("system", "legacy") == ("legacy", 0)
    assert limits.stats.total_requests == 3
