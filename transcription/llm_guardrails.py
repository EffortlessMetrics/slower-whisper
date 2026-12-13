"""
LLM Guardrails for rate limiting, cost tracking, and PII detection.

This module provides safety wrappers around LLM providers to enforce:
- Rate limits using token bucket algorithm
- Cost budgets per session
- PII detection warnings
- Request timeouts

Usage:
    from transcription.llm_guardrails import LLMGuardrails, GuardedLLMProvider
    from transcription.llm_provider import create_llm_provider, LLMConfig

    config = LLMConfig(provider="openai", model="gpt-4o")
    provider = create_llm_provider(config)

    guardrails = LLMGuardrails(
        rate_limit_rpm=60,
        cost_budget_usd=1.0,
        pii_warning=True,
        timeout_ms=30000,
    )

    guarded = GuardedLLMProvider(provider, guardrails)
    response = await guarded.complete(system="...", user="...")
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import threading
import time
from asyncio import sleep
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING

from ._llm_usage import token_counts
from .llm_provider import DEFAULT_ANTHROPIC_MODEL

if TYPE_CHECKING:
    from transcription.llm_provider import LLMProvider, LLMResponse

logger = logging.getLogger(__name__)


# Estimated USD per million tokens at standard input and output rates.
MODEL_PRICING: dict[str, dict[str, float]] = {
    # OpenAI models
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4-turbo": {"input": 10.00, "output": 30.00},
    "gpt-4": {"input": 30.00, "output": 60.00},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "o1": {"input": 15.00, "output": 60.00},
    "o1-mini": {"input": 3.00, "output": 12.00},
    "o1-preview": {"input": 15.00, "output": 60.00},
    # Anthropic models
    "claude-3-5-sonnet-20241022": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-3-5-haiku-20241022": {"input": 0.80, "output": 4.00},
    "claude-3-opus-20240229": {"input": 15.00, "output": 75.00},
    # Default fallback for unknown models
    "_default": {"input": 5.00, "output": 15.00},
}


@dataclass
class PIIMatch:
    """Represents a detected PII pattern match."""

    type: str  # email, phone, ssn, credit_card
    start: int
    end: int
    masked: str  # The masked version of the match


@dataclass
class GuardrailStats:
    """Statistics tracked by guardrails."""

    total_requests: int = 0
    total_tokens_used: int = 0
    total_cost_usd: float = 0.0
    rate_limited_count: int = 0
    pii_warnings_count: int = 0
    timeout_count: int = 0
    budget_exceeded_count: int = 0


class RateLimitExceeded(Exception):
    """Raised when rate limit is exceeded."""

    def __init__(self, wait_seconds: float):
        self.wait_seconds = wait_seconds
        super().__init__(f"Rate limit exceeded. Wait {wait_seconds:.2f} seconds.")


class CostBudgetExceeded(Exception):
    """Raised when cost budget is exceeded."""

    def __init__(self, current_cost: float, budget: float):
        self.current_cost = current_cost
        self.budget = budget
        super().__init__(f"Cost budget exceeded: ${current_cost:.4f} >= ${budget:.2f}")


class RequestTimeout(Exception):
    """Raised when request times out."""

    def __init__(self, timeout_ms: int):
        self.timeout_ms = timeout_ms
        super().__init__(f"Request timed out after {timeout_ms}ms")


@dataclass
class LLMGuardrails:
    """
    Configurable guardrails for LLM requests.

    Attributes:
        rate_limit_rpm: Token bucket capacity and refill per minute (default: 60)
        cost_budget_usd: Estimated budget per session in USD (default: 1.0)
        pii_warning: Whether to warn if PII is detected (default: True)
        timeout_ms: Per-request timeout in milliseconds (default: 30000)
        block_on_pii: Block a match even if warnings are off (default: False).
        block_on_budget: Block at the estimated budget (default: True), or only warn.
    """

    rate_limit_rpm: int = 60
    cost_budget_usd: float = 1.0
    pii_warning: bool = True
    timeout_ms: int = 30000
    block_on_pii: bool = False
    block_on_budget: bool = True

    # Internal state
    _token_bucket: float = field(default=0.0, init=False, repr=False)
    _last_token_refill: float = field(default=0.0, init=False, repr=False)
    _stats: GuardrailStats = field(default_factory=GuardrailStats, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    # Add and release the same estimate exactly, even when requests finish
    # out of order. Checking the total never needs to scan the active calls.
    _pending: Fraction = field(default_factory=Fraction, init=False, repr=False)
    _waiters: deque[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = field(
        default_factory=deque, init=False, repr=False
    )

    def __post_init__(self) -> None:
        """Initialize token bucket."""
        if type(self.cost_budget_usd) not in (int, float) or not self.cost_budget_usd >= 0:
            raise ValueError("cost_budget_usd must be a nonnegative number")
        self._token_bucket = self._capacity()
        self._last_token_refill = time.monotonic()

    def _capacity(self) -> float:
        # These public settings may change during a session.
        rpm = self.rate_limit_rpm
        if type(rpm) is not int or rpm < 1:
            raise ValueError("rate_limit_rpm must be a positive integer")
        return float(rpm)

    @property
    def stats(self) -> GuardrailStats:
        """Return current guardrail statistics."""
        return self._stats

    def reset_stats(self) -> None:
        """Reset completed statistics. Pending requests retain their reservations."""
        with self._lock:
            self._stats = GuardrailStats()

    def reset_budget(self) -> None:
        """Clear recorded spend while preserving in-flight reservations."""
        with self._lock:
            self._stats.total_cost_usd = 0.0
            self._stats.budget_exceeded_count = 0

    async def check_rate_limit(self, block: bool = True) -> float | None:
        """
        Check and consume rate limit token.

        Args:
            block: If True, wait until token is available. If False, raise if unavailable.

        Returns:
            Time waited in seconds, or None if no wait needed.

        Raises:
            RateLimitExceeded: If block=False and no tokens available.
        """
        return await self._acquire(block=block)

    def _slot_delay(self, ahead: int) -> float | None:
        """Refill under the lock. Only the first caller can use an available token."""
        now = time.monotonic()
        elapsed = now - self._last_token_refill
        capacity = self._capacity()
        refill_rate = capacity / 60.0
        self._token_bucket = min(capacity, self._token_bucket + elapsed * refill_rate)
        self._last_token_refill = now
        if not ahead and self._token_bucket >= 1.0:
            return None
        return max(0.0, (ahead + 1 - self._token_bucket) / refill_rate)

    def _check_sync_caller(self) -> None:
        """A worker cannot wait behind a task on the loop its caller would pause."""
        try:
            caller = asyncio.get_running_loop()
        except RuntimeError:
            return
        with self._lock:
            # No new task on this loop can join the queue before the synchronous
            # call returns. Other loops can continue to release their waiters.
            if any(loop is caller for loop, _ in self._waiters):
                self._stats.rate_limited_count += 1
                raise RateLimitExceeded(self._slot_delay(len(self._waiters)) or 0.0)

    def _take_slot(self, estimate: Fraction | None, ahead: int) -> float | None:
        """Under the lock, reserve one slot or return the expected delay."""
        delay = self._slot_delay(ahead)
        if estimate is not None and (delay is None or self.block_on_budget):
            # Another request may have finished while this caller waited.
            self.check_budget(float(estimate))
        if delay is not None:
            return delay
        if estimate is not None:
            self._pending += estimate
        self._token_bucket -= 1.0
        return None

    async def _acquire(
        self, *, block: bool = True, estimate: Fraction | None = None
    ) -> float | None:
        """Only the first waiter runs a timer. Cancellation hands the turn to its successor."""
        start = time.monotonic()
        with self._lock:
            ahead = len(self._waiters)
            delay = self._take_slot(estimate, ahead)
            if delay is None:
                return None
            self._stats.rate_limited_count += 1
            if not block:
                raise RateLimitExceeded(delay)
            turn = (asyncio.get_running_loop(), asyncio.Event())
            self._waiters.append(turn)

        try:
            if ahead:
                await turn[1].wait()
            else:
                await sleep(delay)
            while True:
                with self._lock:
                    delay = self._take_slot(estimate, 0)
                    if delay is None:
                        return time.monotonic() - start
                await sleep(delay)
        finally:
            # Sync clients may run their coroutines on different event loops.
            with self._lock:
                first = self._waiters[0] is turn
                self._waiters.remove(turn)
                if first and self._waiters:
                    loop, event = self._waiters[0]
                    if loop is turn[0]:
                        event.set()
                    else:
                        loop.call_soon_threadsafe(event.set)

    def _finish(
        self, estimate: Fraction, model: str, estimated_input: int, response: LLMResponse | None
    ) -> None:
        """Release an unsuccessful request or exchange its estimate for the reported usage."""
        with self._lock:
            self._pending -= estimate
            if response is None:
                return
            counts = token_counts(response, estimated_input)
            if counts is None:
                # A successful completion may omit usage. Retain the original
                # estimated cost without claiming a reported token count.
                self._stats.total_cost_usd += float(estimate)
                self._stats.total_requests += 1
            else:
                self.track_cost(model, *counts)

    def check_budget(self, additional_cost: float = 0.0) -> bool:
        """
        Check if budget would be exceeded.

        Args:
            additional_cost: Additional cost to add before checking.

        Returns:
            True if within budget, False if exceeded.

        Raises:
            CostBudgetExceeded: If block_on_budget is True and budget exceeded.
        """
        with self._lock:
            projected_cost = math.fsum(
                (self._stats.total_cost_usd, float(self._pending), additional_cost)
            )
            if projected_cost < self.cost_budget_usd:
                return True
            self._stats.budget_exceeded_count += 1
            if self.block_on_budget:
                raise CostBudgetExceeded(projected_cost, self.cost_budget_usd)
            logger.warning(
                f"Cost budget exceeded: ${projected_cost:.4f} >= ${self.cost_budget_usd:.2f}"
            )
            return False

    def track_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """
        Track cost for a completed request.

        Args:
            model: Model name used
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens

        Returns:
            Cost in USD for this request.
        """
        cost = self.estimate_cost(model, input_tokens, output_tokens)
        with self._lock:
            self._stats.total_cost_usd += cost
            self._stats.total_tokens_used += input_tokens + output_tokens
            self._stats.total_requests += 1
        return cost

    def estimate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """
        Estimate cost for a request without tracking.

        Args:
            model: Model name
            input_tokens: Estimated input tokens
            output_tokens: Estimated output tokens

        Returns:
            Estimated cost in USD.
        """
        if any(type(n) is not int or n < 0 for n in (input_tokens, output_tokens)):
            raise ValueError("Token counts must be nonnegative integers")
        pricing = MODEL_PRICING.get(model, MODEL_PRICING["_default"])
        return (input_tokens / 1_000_000) * pricing["input"] + (
            output_tokens / 1_000_000
        ) * pricing["output"]

    def detect_pii(self, text: str) -> list[PIIMatch]:
        """
        Detect PII patterns in text.

        Detects:
        - Email addresses
        - Phone numbers (US format)
        - Social Security Numbers
        - Credit card numbers

        Args:
            text: Text to scan for PII

        Returns:
            List of PIIMatch objects for each detection.
        """
        matches: list[PIIMatch] = []

        # Email pattern
        email_pattern = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"
        for match in re.finditer(email_pattern, text):
            local, domain = match.group().split("@", 1)
            masked = f"{local[0]}***@{domain}"
            matches.append(
                PIIMatch(
                    type="email",
                    start=match.start(),
                    end=match.end(),
                    masked=masked,
                )
            )

        # US Phone pattern (various formats)
        phone_pattern = r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b"
        for match in re.finditer(phone_pattern, text):
            # Mask middle digits
            phone = match.group()
            masked = re.sub(r"\d", "*", phone[:-4]) + phone[-4:]
            matches.append(
                PIIMatch(
                    type="phone",
                    start=match.start(),
                    end=match.end(),
                    masked=masked,
                )
            )

        # SSN pattern (XXX-XX-XXXX)
        ssn_pattern = r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"
        # Filter out matches that look like phone numbers (already captured)
        for match in re.finditer(ssn_pattern, text):
            # Skip if this overlaps with a phone match
            is_phone = any(m.type == "phone" and m.start <= match.start() < m.end for m in matches)
            if not is_phone:
                matches.append(
                    PIIMatch(
                        type="ssn",
                        start=match.start(),
                        end=match.end(),
                        masked="***-**-" + match.group()[-4:],
                    )
                )

        # Credit card pattern (basic - 13-19 digits with optional separators)
        cc_pattern = r"\b(?:\d{4}[-\s]?){3,4}\d{1,4}\b"
        for match in re.finditer(cc_pattern, text):
            digits = re.sub(r"[-\s]", "", match.group())
            if 13 <= len(digits) <= 19:
                masked = "*" * (len(digits) - 4) + digits[-4:]
                matches.append(
                    PIIMatch(
                        type="credit_card",
                        start=match.start(),
                        end=match.end(),
                        masked=masked,
                    )
                )

        return matches

    def check_pii(self, text: str) -> list[PIIMatch]:
        """
        Check text for PII and optionally warn/block.

        Args:
            text: Text to check

        Returns:
            List of PII matches found.

        Raises:
            ValueError: If block_on_pii is True and PII is detected.
        """
        if not (self.pii_warning or self.block_on_pii):
            return []

        matches = self.detect_pii(text)

        if matches:
            pii_types = sorted({m.type for m in matches})
            if self.pii_warning:
                with self._lock:
                    self._stats.pii_warnings_count += 1
                logger.warning(
                    f"PII detected in request: {', '.join(pii_types)} ({len(matches)} instances)"
                )

            if self.block_on_pii:
                raise ValueError(f"PII detected in request: {', '.join(pii_types)}")

        return matches


class GuardedLLMProvider:
    """
    Wrapper around LLMProvider that enforces guardrails.

    Usage:
        provider = create_llm_provider(config)
        guardrails = LLMGuardrails(rate_limit_rpm=60, cost_budget_usd=1.0)
        guarded = GuardedLLMProvider(provider, guardrails)

        response = await guarded.complete(system="...", user="...")
    """

    def __init__(
        self,
        provider: LLMProvider,
        guardrails: LLMGuardrails,
    ):
        """
        Initialize guarded provider.

        Args:
            provider: The underlying LLM provider
            guardrails: Guardrail configuration
        """
        self.provider = provider
        self.guardrails = guardrails

    @property
    def config(self):
        """Access underlying provider config."""
        return self.provider.config

    @property
    def stats(self) -> GuardrailStats:
        """Get guardrail statistics."""
        return self.guardrails.stats

    async def complete(self, system: str, user: str) -> LLMResponse:
        """
        Send a guarded completion request.

        Enforces:
        1. PII detection in both prompts
        2. Rate limiting and estimated budget reservation
        3. Request timeout

        Args:
            system: System prompt
            user: User prompt

        Returns:
            LLMResponse from the underlying provider

        Raises:
            CostBudgetExceeded: If the projected cost reaches the configured budget
            ValueError: If PII detected and block_on_pii is True
            RequestTimeout: If request times out
        """
        # Check for PII in both prompts
        combined_text = system + " " + user
        self.guardrails.check_pii(combined_text)

        # Check budget before request
        # Estimate cost based on token count (rough estimate: 4 chars per token)
        estimated_input = len(combined_text) // 4
        estimated_output = self.provider.config.max_tokens // 2  # Assume half max
        model = self.config.model or (
            DEFAULT_ANTHROPIC_MODEL if self.config.provider == "anthropic" else "gpt-4o"
        )
        estimate = Fraction(self.guardrails.estimate_cost(model, estimated_input, estimated_output))
        await self.guardrails._acquire(estimate=estimate)
        response = None
        try:
            response = await asyncio.wait_for(
                self.provider.complete(system, user),
                timeout=self.guardrails.timeout_ms / 1000.0,
            )
            return response
        except TimeoutError:
            with self.guardrails._lock:
                self.guardrails._stats.timeout_count += 1
            raise RequestTimeout(self.guardrails.timeout_ms) from None
        finally:
            self.guardrails._finish(estimate, model, estimated_input, response)

    def complete_sync(self, system: str, user: str) -> LLMResponse:
        """Synchronous wrapper for complete()."""
        return asyncio.run(self.complete(system, user))


def create_guarded_provider(
    provider: LLMProvider,
    rate_limit_rpm: int = 60,
    cost_budget_usd: float = 1.0,
    pii_warning: bool = True,
    timeout_ms: int = 30000,
    block_on_pii: bool = False,
    block_on_budget: bool = True,
) -> GuardedLLMProvider:
    """
    Convenience function to create a guarded LLM provider.

    Args:
        provider: The underlying LLM provider
        rate_limit_rpm: Token bucket capacity and refill per minute
        cost_budget_usd: Estimated budget per session in USD
        pii_warning: Whether to warn if PII is detected
        timeout_ms: Per-request timeout in milliseconds
        block_on_pii: If True, block requests with PII
        block_on_budget: If True, raise exception on budget exceeded

    Returns:
        GuardedLLMProvider wrapping the given provider
    """
    guardrails = LLMGuardrails(
        rate_limit_rpm=rate_limit_rpm,
        cost_budget_usd=cost_budget_usd,
        pii_warning=pii_warning,
        timeout_ms=timeout_ms,
        block_on_pii=block_on_pii,
        block_on_budget=block_on_budget,
    )
    return GuardedLLMProvider(provider, guardrails)
