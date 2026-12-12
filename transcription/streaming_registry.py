"""Process-local ownership of live and reconnectable transcription sessions.

All transitions run on the ASGI application's event loop. Claiming and
releasing a socket never yield, so only one epoch can own a stream at a time.
The legacy session registry is kept for direct Python callers.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .exceptions import StreamingSessionLimitError, StreamingTransportCapacityError
from .streaming_revision_controller import RevisionStreamingController
from .streaming_transport import (
    DeliveredReplayLedger,
    EventDurability,
    OutboundEventController,
    StreamingTransportLimits,
    disable_legacy_replay,
    event_durability,
    serialized_event_size,
)
from .streaming_ws import EventEnvelope, SessionState, WebSocketStreamingSession

logger = logging.getLogger(__name__)


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def new_token() -> str:
    return secrets.token_urlsafe(32)


@dataclass(slots=True)
class ManagedStream:
    """ASR state survives a socket. The writer and read loop belong to one epoch."""

    session: WebSocketStreamingSession
    limits: StreamingTransportLimits
    token_hash: bytes = field(repr=False)
    created: float
    last_detached: float | None
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    controller: RevisionStreamingController | None = None
    ledger: DeliveredReplayLedger = field(init=False)
    transport: OutboundEventController | None = field(default=None, repr=False)
    epoch: int = 0
    close_reason: str | None = None
    closed: asyncio.Event = field(default_factory=asyncio.Event)
    disconnected_seconds: float = 0.0
    _retry_hash: bytes | None = field(default=None, repr=False)
    _unconfirmed: list[EventEnvelope] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        disable_legacy_replay(self.session)
        self.ledger = DeliveredReplayLedger(self.limits)
        self.ledger.bind_stream(self.session.stream_id)

    @property
    def id(self) -> str:
        return self.session.stream_id

    @property
    def status(self) -> str:
        if self.closed.is_set():
            return "closed"
        if self.close_reason:
            return "closing"
        if self.transport is not None:
            return "active"
        return "disconnected" if self.epoch else "created"

    def expired(self, now: float) -> bool:
        return now >= self.created + self.limits.max_session_duration_sec or (
            self.last_detached is not None
            and now >= self.last_detached + self.limits.disconnect_ttl_sec
        )

    def rotate_token(self, token: str, *, previous: str | None) -> None:
        # A successful write does not imply the peer read SESSION_STARTED.
        # Keep one credential for a detached retry only, never for REST access.
        self._retry_hash = _digest(previous) if previous is not None else None
        self.token_hash = _digest(token)

    def confirm_attachment(self) -> None:
        """The peer sent a frame after the acknowledgement. Retire its previous key."""
        self._retry_hash = None

    def can_retry(self, candidate: bytes) -> bool:
        return (
            self.transport is None
            and self._retry_hash is not None
            and hmac.compare_digest(candidate, self._retry_hash)
        )

    def outstanding(self) -> list[EventEnvelope]:
        """Exclude anything acknowledged by the writer from the first-delivery backlog."""
        self._unconfirmed = [
            e for e in self._unconfirmed if e.event_id > self.ledger.delivered_through
        ]
        return self._unconfirmed.copy()

    def stage(self, events: list[EventEnvelope]) -> None:
        """Retain only durable work until its first successful socket write.

        The entries reference the same envelopes as the live queue. They are
        never replay history until acknowledged by the writer.
        """
        self.outstanding()
        self._unconfirmed.extend(
            event for event in events if event_durability(event) is EventDurability.DURABLE
        )
        if (
            len(self._unconfirmed) > self.limits.max_queue_events
            or sum(serialized_event_size(e.to_dict()) for e in self._unconfirmed)
            > self.limits.max_queue_bytes
        ):
            raise StreamingTransportCapacityError("First delivery backlog exceeded its bound")

    def info(self) -> dict[str, Any]:
        return {
            "session_id": self.id,
            "status": self.status,
            "created_at": self.created_at,
            "last_activity": self.last_activity,
            "config": self.public_config(),
            "stats": self.session.stats.to_dict(),
            "last_event_id": self.ledger.delivered_through,
            "last_audio_sequence": self.session._last_chunk_sequence,
            "attachment_epoch": self.epoch,
            "disconnected_seconds": self.disconnected_seconds,
            "replay": self.ledger.occupancy(),
        }

    def public_config(self) -> dict[str, Any]:
        return {
            "max_gap_sec": self.session.config.max_gap_sec,
            "sample_rate": 16000,
            "channels": 1,
            "audio_format": "pcm_s16le",
            "enable_diarization": False,
            "enable_prosody": False,
            "enable_emotion": False,
            "enable_categorical_emotion": False,
        }


class StreamingSessionRegistry:
    """Own every stable stream in one application, including REST reservations."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._records: dict[str, ManagedStream] = {}
        self._cleanup: asyncio.Task[None] | None = None

    @property
    def running(self) -> bool:
        return self._cleanup is not None and not self._cleanup.done()

    @property
    def detached_count(self) -> int:
        return sum(item.transport is None for item in self._records.values())

    def create(
        self,
        session: WebSocketStreamingSession,
        limits: StreamingTransportLimits,
        *,
        reserve: bool,
    ) -> tuple[ManagedStream, str]:
        if reserve and self.detached_count >= limits.max_disconnected_sessions:
            raise StreamingSessionLimitError("No streaming reservations available")
        now = self._clock()
        token = new_token()
        record = ManagedStream(session, limits, _digest(token), now, now)
        self._records[record.id] = record
        return record, token

    def authorized(
        self, session_id: str, token: str, *, for_attachment: bool = False
    ) -> ManagedStream | None:
        entry = self._records.get(session_id)
        if len(token) != 43 or not token.isascii():
            return None
        candidate = _digest(token)
        current = hmac.compare_digest(candidate, entry.token_hash if entry else bytes(32))
        if not entry or entry.close_reason or entry.expired(self._clock()):
            return None
        if current or (for_attachment and entry.can_retry(candidate)):
            return entry
        return None

    def visible(self, token: str) -> list[ManagedStream]:
        return (
            [entry for key, entry in self._records.items() if self.authorized(key, token) is entry]
            if token
            else []
        )

    def attach(self, entry: ManagedStream, transport: OutboundEventController) -> int:
        if (
            self._records.get(entry.id) is not entry
            or entry.close_reason
            or entry.transport
            or entry.expired(self._clock())
        ):
            raise StreamingSessionLimitError("Stream unavailable")
        if entry.epoch and entry.last_detached is not None:
            entry.disconnected_seconds += self._clock() - entry.last_detached
        entry.last_detached = None
        entry.last_activity = time.time()
        entry.epoch += 1
        entry.transport = transport
        transport.replay = entry.ledger
        logger.info("Streaming attachment stream=%s epoch=%d", entry.id, entry.epoch)
        return entry.epoch

    def release(self, entry: ManagedStream, epoch: int, *, disconnected: bool) -> None:
        """Ignore stale connection teardown after a newer owner has attached."""
        if entry.epoch != epoch or self._records.get(entry.id) is not entry:
            return
        if (
            disconnected
            and not entry.close_reason
            and (
                entry.session.state is SessionState.ACTIVE
                or (entry.session.state is SessionState.ENDED and bool(entry.outstanding()))
            )
            and self.detached_count < entry.limits.max_disconnected_sessions
        ):
            entry.transport = None
            entry.last_detached = self._clock()
            entry.last_activity = time.time()
            entry.outstanding()
            logger.info("Streaming detach stream=%s epoch=%d", entry.id, epoch)
            return
        self._retire(entry, "detached_capacity" if disconnected else "session_end")

    def _retire(self, entry: ManagedStream, reason: str) -> None:
        if self._records.get(entry.id) is not entry:
            return
        del self._records[entry.id]
        entry.close_reason = entry.close_reason or reason
        entry.transport = None
        if entry.controller is not None:
            entry.controller.abort()
        entry.closed.set()
        logger.info(
            "Streaming close stream=%s epoch=%d reason=%s",
            entry.id,
            entry.epoch,
            entry.close_reason,
        )

    async def close(self, entry: ManagedStream, reason: str) -> None:
        """An attached route finalizes its own stream. Detached state has no writer."""
        if entry.closed.is_set():
            return
        if entry.close_reason:
            await entry.closed.wait()
            return
        entry.close_reason = reason
        if entry.transport is not None:
            entry.transport.request_end()
            await entry.closed.wait()
            return
        try:
            if entry.controller and entry.session.state is SessionState.ACTIVE:
                await entry.controller.end()
        except Exception as exc:
            logger.warning("Detached finalization failed (%s)", type(exc).__name__)
        finally:
            self._retire(entry, reason)

    async def expire(self) -> int:
        expired = [
            entry
            for entry in self._records.values()
            if not entry.close_reason and entry.expired(self._clock())
        ]
        closed = 0
        for entry in expired:
            if not entry.close_reason and entry.expired(self._clock()):
                await self.close(entry, "ttl")
                closed += 1
        return closed

    def start(self, interval: float) -> None:
        if self.running:
            return

        async def reap() -> None:
            while True:
                await asyncio.sleep(interval)
                await self.expire()

        self._cleanup = asyncio.create_task(reap(), name="slower-whisper-stream-expiry")

    async def shutdown(self) -> None:
        if self._cleanup is not None:
            self._cleanup.cancel()
            await asyncio.gather(self._cleanup, return_exceptions=True)
            self._cleanup = None
        for entry in list(self._records.values()):
            await self.close(entry, "shutdown")
