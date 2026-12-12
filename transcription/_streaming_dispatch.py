"""Non-destructive control routing for a single WebSocket reader."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .streaming_client import StreamEvent

Control = tuple[str, int | None]


class ClientDispatcher:
    """Mirror accepted messages to observers and matching control requests.

    A full queue fails the session explicitly. The reader must never block
    indefinitely behind an unconsumed response to the caller's own request.
    """

    def __init__(self, capacity: int, *, callback_only: bool = False) -> None:
        self._callback_only = callback_only
        self._capacity = capacity
        self._events: deque[StreamEvent] = deque()
        self._changed = asyncio.Event()
        self._pending: dict[Control, asyncio.Future[StreamEvent]] = {}
        self._failure: Exception | None = None
        self.finished = False
        self._iterating = False

    def register(self, key: Control) -> asyncio.Future[StreamEvent]:
        if self.finished:
            raise self._failure or RuntimeError("The streaming connection is closed")
        if key in self._pending:
            raise RuntimeError(f"Already waiting for {key[0]}")
        response = asyncio.get_running_loop().create_future()
        self._pending[key] = response
        return response

    def unregister(self, key: Control, response: asyncio.Future[StreamEvent]) -> None:
        if self._pending.get(key) is response:
            del self._pending[key]
        if response.done() and not response.cancelled():
            # A simultaneous send failure or cancellation may precede the await.
            response.exception()
        else:
            response.cancel()

    def publish(self, event: StreamEvent, *, terminal_resume: bool = False) -> None:
        if not self._callback_only:
            if len(self._events) >= self._capacity:
                raise asyncio.QueueFull
            self._events.append(event)
            self._changed.set()
        stamp = event.payload.get("timestamp") if event.type == "PONG" else None
        if stamp is not None and type(stamp) is not int:
            return
        response = self._pending.pop((event.type, stamp), None)
        if response is None and terminal_resume:
            response = self._pending.pop(("SESSION_STARTED", None), None)
        if response is not None and not response.done():
            response.set_result(event)

    def interrupt(self, error: Exception, *, keep_end: bool = False) -> None:
        """Final delivery can survive disconnect. Other controls must be reissued."""
        for key, response in tuple(self._pending.items()):
            if keep_end and key == ("SESSION_ENDED", None):
                continue
            del self._pending[key]
            if not response.done():
                response.set_exception(error)

    def finish(self, error: Exception | None = None, *, reported: bool = False) -> None:
        if self.finished:
            return
        self.finished = True
        self.interrupt(error or RuntimeError("The streaming connection is closed"))
        self._failure = None if reported else error
        self._changed.set()

    async def events(self) -> AsyncIterator[StreamEvent]:
        if self._callback_only:
            raise RuntimeError("events() is disabled by callback_only")
        if self._iterating:
            raise RuntimeError("Only one public events() iterator may run at a time")
        self._iterating = True
        try:
            while True:
                while self._events:
                    event = self._events.popleft()
                    yield event
                    if event.type == "SESSION_ENDED" or not event.is_recoverable:
                        return
                if self.finished:
                    if self._failure is not None:
                        error, self._failure = self._failure, None
                        raise error
                    return
                self._changed.clear()
                await self._changed.wait()
        finally:
            self._iterating = False


class PendingAudio:
    """Bound unconfirmed PCM until the server reports its accepted chunk cursor."""

    def __init__(self, max_bytes: int, max_chunks: int) -> None:
        self._max_bytes = max_bytes
        self._max_chunks = max_chunks
        self._bytes = 0
        self._chunks: deque[tuple[int, bytes]] = deque()
        self.confirmed = 0

    def fits(self, size: int) -> bool:
        return len(self._chunks) < self._max_chunks and self._bytes + size <= self._max_bytes

    def append(self, sequence: int, data: bytes) -> None:
        if not self.fits(len(data)):
            raise asyncio.QueueFull
        self._chunks.append((sequence, data))
        self._bytes += len(data)

    def acknowledge(self, sequence: int) -> None:
        self.confirmed = max(self.confirmed, sequence)
        while self._chunks and self._chunks[0][0] <= sequence:
            _, data = self._chunks.popleft()
            self._bytes -= len(data)

    def remaining(self) -> tuple[tuple[int, bytes], ...]:
        return tuple(self._chunks)

    def clear(self) -> None:
        self._bytes = 0
        self._chunks.clear()
