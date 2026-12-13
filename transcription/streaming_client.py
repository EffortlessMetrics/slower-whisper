"""
Reference Python client for WebSocket streaming transcription.

This module provides a high-level client for interacting with the
slower-whisper streaming WebSocket API. It handles:
- Connection lifecycle management
- Message serialization/deserialization
- Event handling via callbacks or async iteration
- Reconnection with resume (best-effort)
- Audio chunking and sequencing

Run events() alongside the audio producer, or configure callback_only=True.
Explicitly call end_session() to
finalize. Closing a socket without END_SESSION permits authenticated handoff
during the server's disconnect grace period. See docs/STREAMING_ARCHITECTURE.md.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import sys
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ._json_io import finite_nonnegative, loads_finite
from ._streaming_dispatch import ClientDispatcher, PendingAudio

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class StreamingConfig:
    """Configuration for streaming session.

    Attributes:
        url: WebSocket URL to connect to.
        max_gap_sec: Gap threshold to finalize segment (default: 1.0s).
        enable_prosody: Reserved for compatibility. The stable service rejects True.
        enable_emotion: Reserved for compatibility. The stable service rejects True.
        enable_categorical_emotion: Reserved for compatibility. The stable service rejects True.
        sample_rate: Expected audio sample rate (default: 16000 Hz).
        audio_format: Audio encoding format (default: "pcm_s16le").
        reconnect_attempts: Number of reconnection attempts on disconnect.
        reconnect_delay: Delay between reconnection attempts in seconds.
        ping_interval: Interval for sending ping messages (0 to disable).
        ping_timeout: Timeout for a heartbeat or a reconnect attempt.
        max_pending_events: Maximum number of accepted events awaiting iteration.
        max_pending_audio_bytes: Maximum bytes of unconfirmed PCM held for reconnect.
        max_pending_chunks: Maximum unconfirmed audio messages before a heartbeat.
        callback_only: Disable the iterator queue for callback-only applications.
        partial_results: Request interim hypotheses before finalization (default: True).
    """

    url: str = "ws://localhost:8000/stream"
    max_gap_sec: float = 1.0
    enable_prosody: bool = False
    enable_emotion: bool = False
    enable_categorical_emotion: bool = False
    sample_rate: int = 16000
    audio_format: str = "pcm_s16le"
    reconnect_attempts: int = 3
    reconnect_delay: float = 1.0
    ping_interval: float = 30.0
    ping_timeout: float = 10.0
    max_pending_events: int = 512
    max_pending_audio_bytes: int = 2 * 1024 * 1024
    max_pending_chunks: int = 256
    callback_only: bool = False
    partial_results: bool = True

    def __post_init__(self) -> None:
        if type(self.partial_results) is not bool:
            raise ValueError("partial_results must be a boolean")
        if type(self.callback_only) is not bool:
            raise ValueError("callback_only must be a boolean")
        for name in (
            "max_pending_events",
            "max_pending_audio_bytes",
            "max_pending_chunks",
            "reconnect_attempts",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "reconnect_attempts" else 1):
                raise ValueError(f"Invalid client limit {name}")
        for name in ("ping_interval", "ping_timeout", "reconnect_delay"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= sys.maxsize:
                raise ValueError(f"Invalid client delay {name}")
        if self.ping_timeout == 0:
            raise ValueError("ping_timeout must be positive")


# =============================================================================
# Events
# =============================================================================


class EventType(str, Enum):
    """Server event types."""

    SESSION_STARTED = "SESSION_STARTED"
    PARTIAL = "PARTIAL"
    FINALIZED = "FINALIZED"
    SPEAKER_TURN = "SPEAKER_TURN"
    SEMANTIC_UPDATE = "SEMANTIC_UPDATE"
    ERROR = "ERROR"
    SESSION_ENDED = "SESSION_ENDED"
    PONG = "PONG"


@dataclass
class StreamEvent:
    """Event received from the streaming server.

    Attributes:
        event_id: Monotonically increasing ID per stream.
        stream_id: Unique stream identifier.
        type: Server message type.
        ts_server: Server timestamp (Unix epoch milliseconds).
        payload: Message-specific payload data.
        segment_id: Segment identifier (for segment events).
        ts_audio_start: Audio timestamp start in seconds.
        ts_audio_end: Audio timestamp end in seconds.
    """

    event_id: int
    stream_id: str
    type: str
    ts_server: int
    payload: dict[str, Any]
    segment_id: str | None = None
    ts_audio_start: float | None = None
    ts_audio_end: float | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StreamEvent:
        """Create a StreamEvent from a dictionary.

        Args:
            data: Dictionary from JSON message.

        Returns:
            StreamEvent instance.

        Raises:
            ValueError: If required fields are missing or event metadata is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError("Streaming events must be JSON objects")
        required_fields = ["event_id", "stream_id", "type", "ts_server", "payload"]
        missing = [f for f in required_fields if f not in data]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        segment_id = data.get("segment_id")
        start = data.get("ts_audio_start")
        end = data.get("ts_audio_end")
        if (
            type(data["event_id"]) is not int
            or data["event_id"] < 1
            or not isinstance(data["stream_id"], str)
            or not data["stream_id"]
            or not isinstance(data["type"], str)
            or not data["type"]
            or type(data["ts_server"]) is not int
            or data["ts_server"] < 0
            or not isinstance(data["payload"], dict)
            or (segment_id is not None and (not isinstance(segment_id, str) or not segment_id))
        ):
            raise ValueError("Invalid streaming envelope")
        if (
            (start is not None and not finite_nonnegative(start))
            or (end is not None and not finite_nonnegative(end))
            or (start is not None and end is not None and end < start)
        ):
            raise ValueError("Invalid streaming audio interval")
        return cls(
            event_id=data["event_id"],
            stream_id=data["stream_id"],
            type=data["type"],
            ts_server=data["ts_server"],
            payload=data["payload"],
            segment_id=segment_id,
            ts_audio_start=start,
            ts_audio_end=end,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        result: dict[str, Any] = {
            "event_id": self.event_id,
            "stream_id": self.stream_id,
            "type": self.type,
            "ts_server": self.ts_server,
            "payload": self.payload,
        }
        if self.segment_id is not None:
            result["segment_id"] = self.segment_id
        if self.ts_audio_start is not None:
            result["ts_audio_start"] = self.ts_audio_start
        if self.ts_audio_end is not None:
            result["ts_audio_end"] = self.ts_audio_end
        return result

    @property
    def is_error(self) -> bool:
        """Check if this is an error event."""
        return self.type == EventType.ERROR.value

    @property
    def is_recoverable(self) -> bool:
        """Check if error is recoverable (only valid for ERROR events)."""
        if not self.is_error:
            return True
        return bool(self.payload.get("recoverable", True))


# =============================================================================
# Client State
# =============================================================================


class ClientState(str, Enum):
    """Client connection states."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    SESSION_ACTIVE = "session_active"
    SESSION_ENDING = "session_ending"
    CLOSED = "closed"


# =============================================================================
# Exceptions
# =============================================================================


class StreamingClientError(Exception):
    """Base exception for streaming client errors."""

    pass


class ConnectionError(StreamingClientError):
    """Raised when connection fails."""

    pass


class ReconnectError(ConnectionError):
    """Automatic resume failed after the configured retry budget."""

    def __init__(self, attempts: int):
        super().__init__(f"Stream resume failed after {attempts} attempts")
        self.attempts = attempts


class SessionError(StreamingClientError):
    """Raised when session operation fails."""

    pass


class ProtocolError(StreamingClientError):
    """Raised when protocol violation is detected."""

    pass


class ResumeGapError(SessionError):
    """Raised when session resume fails due to event gap.

    This indicates the server's replay buffer cannot satisfy the resume
    request because the client's last_event_id is too old. The client
    must restart the session.

    Attributes:
        requested_event_id: The event ID the client requested to resume from.
        oldest_available: The oldest event ID available in the server's buffer.
    """

    def __init__(
        self,
        message: str,
        requested_event_id: int | None = None,
        oldest_available: int | None = None,
    ) -> None:
        super().__init__(message)
        self.requested_event_id = requested_event_id
        self.oldest_available = oldest_available


# =============================================================================
# Statistics
# =============================================================================


@dataclass
class ClientStats:
    """Statistics tracked by the streaming client.

    Attributes:
        chunks_sent: Number of audio chunks sent.
        bytes_sent: Total audio bytes sent.
        events_received: Number of events accepted by the client.
        partials_received: Number of PARTIAL events received.
        finalized_received: Number of FINALIZED events received.
        errors_received: Number of ERROR events received.
        reconnect_count: Number of reconnection attempts.
        ping_count: Number of pings sent.
        pong_count: Number of pongs accepted by the client.
    """

    chunks_sent: int = 0
    bytes_sent: int = 0
    events_received: int = 0
    partials_received: int = 0
    finalized_received: int = 0
    errors_received: int = 0
    reconnect_count: int = 0
    ping_count: int = 0
    pong_count: int = 0
    duplicates_suppressed: int = 0
    resent_chunks: int = 0
    replayed_events: int = 0

    def to_dict(self) -> dict[str, int]:
        """Convert to dictionary."""
        return {
            "chunks_sent": self.chunks_sent,
            "bytes_sent": self.bytes_sent,
            "events_received": self.events_received,
            "partials_received": self.partials_received,
            "finalized_received": self.finalized_received,
            "errors_received": self.errors_received,
            "reconnect_count": self.reconnect_count,
            "ping_count": self.ping_count,
            "pong_count": self.pong_count,
            "duplicates_suppressed": self.duplicates_suppressed,
            "resent_chunks": self.resent_chunks,
            "replayed_events": self.replayed_events,
        }


# =============================================================================
# Streaming Client
# =============================================================================


class StreamingClient:
    """High-level client for WebSocket streaming transcription.

    Supports both callback-based and async iteration patterns.

    Example with callbacks:
        def on_finalized(event):
            print(f"Segment: {event.payload['segment']['text']}")

        config = StreamingConfig(callback_only=True)
        client = StreamingClient(config, on_finalized=on_finalized)
        async with client:
            await client.start_session(max_gap_sec=1.0)
            await client.send_audio(audio_bytes)
            await client.end_session()

    Example with async iteration:
        async with StreamingClient() as client:
            await client.start_session()

            # Send audio in background
            async def send_audio():
                for chunk in audio_chunks:
                    await client.send_audio(chunk)
                await client.end_session()
            asyncio.create_task(send_audio())

            # Receive events
            async for event in client.events():
                if event.type == "FINALIZED":
                    print(event.payload["segment"]["text"])
    """

    def __init__(
        self,
        config: StreamingConfig | None = None,
        on_partial: Callable[[StreamEvent], None] | None = None,
        on_finalized: Callable[[StreamEvent], None] | None = None,
        on_error: Callable[[StreamEvent], None] | None = None,
        on_session_started: Callable[[StreamEvent], None] | None = None,
        on_session_ended: Callable[[StreamEvent], None] | None = None,
    ) -> None:
        """Initialize the streaming client.

        Args:
            config: Client configuration. Defaults to StreamingConfig().
            on_partial: Callback for PARTIAL events.
            on_finalized: Callback for FINALIZED events.
            on_error: Callback for ERROR events.
            on_session_started: Callback for SESSION_STARTED event.
            on_session_ended: Callback for SESSION_ENDED event.
        """
        self.config = config or StreamingConfig()
        self._on_partial = on_partial
        self._on_finalized = on_finalized
        self._on_error = on_error
        self._on_session_started = on_session_started
        self._on_session_ended = on_session_ended

        # Connection state
        self._state = ClientState.DISCONNECTED
        self._generation = 0
        self._close_lock = asyncio.Lock()
        self._websocket: Any = None  # websockets.WebSocketClientProtocol
        self._stream_id: str | None = None

        # Sequencing
        self._sequence_counter = 0

        # Event ID tracking for resume support
        self._last_event_id: int = 0

        self._dispatch = ClientDispatcher(
            self.config.max_pending_events, callback_only=self.config.callback_only
        )
        self._audio = PendingAudio(
            self.config.max_pending_audio_bytes, self.config.max_pending_chunks
        )
        self._replay: list[StreamEvent] | None = None
        self._final: list[StreamEvent] | None = None
        self._write_lock = asyncio.Lock()
        self._audio_lock = asyncio.Lock()
        self._ready = asyncio.Event()
        self._ping_stamp = 0
        self._epoch = 0
        self._attach_token: str | None = None
        self._session_operation = False
        self._resuming = False
        self.stats = ClientStats()
        self._receive_task: asyncio.Task[None] | None = None
        self._ping_task: asyncio.Task[None] | None = None

    @property
    def state(self) -> ClientState:
        """Get current client state."""
        return self._state

    @property
    def stream_id(self) -> str | None:
        """Get current stream ID (available after session start)."""
        return self._stream_id

    @property
    def is_connected(self) -> bool:
        """Check if client is connected."""
        return self._state in (ClientState.CONNECTED, ClientState.SESSION_ACTIVE)

    @property
    def has_active_session(self) -> bool:
        """Check if there is an active session."""
        return self._state == ClientState.SESSION_ACTIVE

    @property
    def last_event_id(self) -> int:
        """Get the last accepted session event ID.

        A ping on an unattached socket leaves this resume cursor unchanged.
        """
        return self._last_event_id

    @property
    def attach_token(self) -> str | None:
        """Current credential for REST control or a controlled handoff. Keep it private."""
        return self._attach_token

    @property
    def attachment_epoch(self) -> int:
        """Monotonic server attachment number for this session."""
        return self._epoch

    async def _open(self) -> Any:
        try:
            import websockets
        except ImportError as exc:
            raise ConnectionError(
                "websockets package is required for StreamingClient. Install slower-whisper[api]."
            ) from exc
        try:
            return await websockets.connect(
                self.config.url,
                ping_interval=None,
                open_timeout=self.config.ping_timeout,
                close_timeout=min(5.0, self.config.ping_timeout),
            )
        except Exception as exc:
            raise ConnectionError("Failed to connect to the streaming service") from exc

    async def connect(self) -> None:
        """Claim the opener before yielding, including while a previous reader drains."""
        if self._close_lock.locked() or self._state not in (
            ClientState.DISCONNECTED,
            ClientState.CLOSED,
        ):
            raise RuntimeError(f"Cannot connect in state {self._state}")
        self._state = ClientState.CONNECTING
        generation = self._generation
        try:
            if self._receive_task is not None:
                await asyncio.shield(self._receive_task)
                if generation != self._generation:
                    raise ConnectionError("Client closed while waiting for previous reader")
                self._receive_task = None
            if self._dispatch.finished:
                self._dispatch = ClientDispatcher(
                    self.config.max_pending_events, callback_only=self.config.callback_only
                )
            self._ready.clear()
            socket = await self._open()
            if generation != self._generation:
                # This socket belongs to an obsolete opener. A newer connection
                # may already be active, so never install or close its socket.
                await socket.close()
                raise ConnectionError("Client closed while opening a connection")
        except (Exception, asyncio.CancelledError):
            if generation == self._generation:
                self._state = ClientState.DISCONNECTED
            raise
        self._websocket = socket
        self._state = ClientState.CONNECTED
        self._ready.set()
        self._receive_task = asyncio.create_task(self._receive_loop(), name="streaming-reader")

    async def start_session(self, **config_overrides: Any) -> StreamEvent:
        """Start a new logical session. Unsupported modes fail during negotiation."""
        if self._state != ClientState.CONNECTED or self._session_operation:
            raise RuntimeError(f"Cannot start session in state {self._state}")
        self._session_operation = True
        self._stream_id = self._attach_token = None
        self._epoch = self._last_event_id = self._sequence_counter = 0
        self._audio = PendingAudio(
            self.config.max_pending_audio_bytes, self.config.max_pending_chunks
        )
        config = {
            "max_gap_sec": self.config.max_gap_sec,
            "enable_prosody": self.config.enable_prosody,
            "enable_emotion": self.config.enable_emotion,
            "enable_categorical_emotion": self.config.enable_categorical_emotion,
            "sample_rate": self.config.sample_rate,
            "audio_format": self.config.audio_format,
            "partial_results": self.config.partial_results,
            **config_overrides,
        }
        # Older servers reject unknown options. Preserve the default wire message.
        if config["partial_results"] is True:
            del config["partial_results"]
        try:
            return await self._request(
                {"type": "START_SESSION", "config": config}, "SESSION_STARTED"
            )
        finally:
            self._session_operation = False

    async def resume_session(
        self,
        session_id: str,
        last_event_id: int | None = None,
        *,
        attach_token: str | None = None,
    ) -> list[StreamEvent]:
        """Claim a REST reservation or resume after the last accepted event.

        By default the replay is also available to events() and callbacks.
        In callback-only mode only a terminal SESSION_ENDED is returned.
        Read the rotated credential via attach_token after an active resume.
        """
        if self._state != ClientState.CONNECTED or self._session_operation:
            raise RuntimeError(f"Cannot resume session in state {self._state}")
        same = session_id == self._stream_id
        token = attach_token or (self._attach_token if same else None)
        if not session_id or not token:
            raise SessionError("A session_id and attach_token are required")
        if last_event_id is None:
            last_event_id = self._last_event_id if same else 0
        if type(last_event_id) is not int or last_event_id < 0:
            raise ValueError("last_event_id must be a nonnegative integer")
        if not same:
            self._epoch = 0
        if not same or token != self._attach_token:
            # A handoff may include work done by a different client.
            self._sequence_counter = 0
            self._audio = PendingAudio(
                self.config.max_pending_audio_bytes, self.config.max_pending_chunks
            )
        self._stream_id, self._attach_token = session_id, token
        self._last_event_id = max(self._last_event_id if same else 0, last_event_id)
        self._session_operation = self._resuming = True
        replay: list[StreamEvent] = []
        self._replay = replay
        try:
            await self._request(self._resume_message(), "SESSION_STARTED")
            return replay
        finally:
            self._replay = None
            self._session_operation = self._resuming = False

    def _resume_message(self) -> dict[str, Any]:
        return {
            "type": "RESUME_SESSION",
            "session_id": self._stream_id,
            "attach_token": self._attach_token,
            "last_event_id": self._last_event_id,
        }

    @staticmethod
    def _audio_message(sequence: int, data: bytes) -> dict[str, Any]:
        return {
            "type": "AUDIO_CHUNK",
            "sequence": sequence,
            "data": base64.b64encode(data).decode("ascii"),
        }

    async def send_audio(self, audio_bytes: bytes) -> None:
        """Sequence PCM once. Keep only unconfirmed messages for a possible resume."""
        async with self._audio_lock:
            await self._require_session("send audio")
            if not isinstance(audio_bytes, bytes) or not audio_bytes:
                raise ValueError("audio_bytes must be nonempty bytes")
            if len(audio_bytes) > self.config.max_pending_audio_bytes:
                raise ValueError("Audio chunk exceeds the client pending audio budget")
            if not self._audio.fits(len(audio_bytes)):
                await self.ping()
                if not self._audio.fits(len(audio_bytes)):
                    raise SessionError("Server did not confirm pending audio")
            async with self._write_lock:
                await self._require_session("send audio")
                self._sequence_counter += 1
                sequence = self._sequence_counter
                self._audio.append(sequence, audio_bytes)
                previous = self._websocket
                try:
                    await self._write(self._audio_message(sequence, audio_bytes))
                except ConnectionError:
                    # The reader owns reconnect and resends only unconfirmed audio.
                    # If the reader already replaced the socket, leave that
                    # writer alone. It has already inherited the pending chunk.
                    if self._websocket is previous and self.has_active_session:
                        self._ready.clear()
                        await self._close_socket()
                    await self._require_session("send audio")
            self.stats.chunks_sent += 1
            self.stats.bytes_sent += len(audio_bytes)

    async def _require_session(self, operation: str) -> None:
        if self._state == ClientState.SESSION_ACTIVE:
            await self._ready.wait()
            if not self.has_active_session:
                raise ConnectionError("Stream closed while awaiting reconnect")
        if self._state != ClientState.SESSION_ACTIVE:
            raise RuntimeError(f"Cannot {operation} in state {self._state}")

    async def end_session(self) -> list[StreamEvent]:
        """Drain final revisions and SESSION_ENDED without consuming public events.

        Callback-only clients receive final revisions solely through callbacks.
        The returned list then contains just SESSION_ENDED.
        """
        async with self._audio_lock:
            await self._require_session("end session")
            try:
                await self._stop_ping()
                await self._require_session("end session")
            except asyncio.CancelledError:
                self._start_ping()
                raise
            self._state = ClientState.SESSION_ENDING
            final: list[StreamEvent] = []
            self._final = final
            try:
                await self._request({"type": "END_SESSION"}, "SESSION_ENDED", timeout=30.0)
                return final
            finally:
                self._final = None

    async def ping(self) -> StreamEvent:
        """Issue a uniquely correlated application-level heartbeat."""
        if not self.is_connected:
            raise RuntimeError(f"Cannot ping in state {self._state}")
        self._ping_stamp = max(self._ping_stamp + 1, time.time_ns() // 1_000_000)
        self.stats.ping_count += 1
        return await self._request(
            {"type": "PING", "timestamp": self._ping_stamp},
            "PONG",
            stamp=self._ping_stamp,
            timeout=self.config.ping_timeout,
        )

    def events(self) -> AsyncIterator[StreamEvent]:
        """Read accepted public events in order, including responses to controls."""
        return self._dispatch.events()

    async def _request(
        self,
        message: dict[str, Any],
        expected: str,
        *,
        stamp: int | None = None,
        timeout: float = 10.0,
    ) -> StreamEvent:
        key = (expected, stamp)
        dispatch = self._dispatch
        response = dispatch.register(key)
        sent = False
        try:
            async with asyncio.timeout(timeout):
                await self._ready.wait()
                async with self._write_lock:
                    if not response.done():
                        previous = self._websocket
                        try:
                            await self._write(message)
                        except ConnectionError:
                            if expected != "SESSION_ENDED":
                                raise
                            if previous is self._websocket:
                                await self._close_socket()
                        else:
                            sent = True
                return await response
        except (TimeoutError, asyncio.CancelledError, ConnectionError) as exc:
            # Session acknowledgements have no correlation ID. Never let an
            # abandoned request satisfy another transaction on this socket.
            # Independently stamped pings can be cancelled without closing.
            if dispatch is self._dispatch and (
                expected == "SESSION_STARTED"
                or (
                    expected == "SESSION_ENDED"
                    and not (sent and isinstance(exc, asyncio.CancelledError))
                )
            ):
                await self.close()
            if isinstance(exc, TimeoutError):
                raise SessionError(f"Timeout waiting for {expected}") from exc
            raise
        finally:
            dispatch.unregister(key, response)

    async def _write(self, message: dict[str, Any]) -> None:
        try:
            async with asyncio.timeout(self.config.ping_timeout):
                await self._websocket.send(json.dumps(message, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ProtocolError("Message cannot be encoded as JSON") from exc
        except Exception as exc:
            raise ConnectionError("Socket write failed") from exc

    async def _read(self) -> StreamEvent:
        try:
            raw = await self._websocket.recv()
        except Exception as exc:
            raise ConnectionError("Socket disconnected") from exc
        try:
            return StreamEvent.from_dict(loads_finite(raw))
        except (TypeError, ValueError, KeyError, RecursionError) as exc:
            raise ProtocolError("Invalid streaming event") from exc

    async def _receive_loop(self) -> None:
        try:
            while not self._dispatch.finished:
                try:
                    event = await self._read()
                except ConnectionError:
                    if not (
                        self._state in (ClientState.SESSION_ACTIVE, ClientState.SESSION_ENDING)
                        and self._stream_id
                        and self._attach_token
                    ):
                        raise
                    await self._recover()
                else:
                    await self._handle_event(event)
        except asyncio.CancelledError:
            self._dispatch.finish(ConnectionError("Streaming reader stopped"))
            raise
        except StreamingClientError as exc:
            self._dispatch.finish(exc)
        except Exception as exc:
            logger.warning("Streaming reader stopped (%s)", type(exc).__name__)
            self._dispatch.finish(ProtocolError("Streaming reader failed"))
        finally:
            if self._state != ClientState.CLOSED:
                self._state = ClientState.DISCONNECTED
            self._ready.set()
            await self._stop_ping()
            await self._close_socket()

    async def _recover(self) -> None:
        """Reconnect inside the existing reader. Never start a replacement session."""
        self._ready.clear()
        ending = self._state == ClientState.SESSION_ENDING
        self._dispatch.interrupt(
            ConnectionError("Control interrupted by disconnect"), keep_end=ending
        )
        try:
            for attempt in range(self.config.reconnect_attempts):
                self._resuming = True
                self._ready.clear()
                await self._close_socket()
                delay = min(30.0, self.config.reconnect_delay * 2 ** min(attempt, 10))
                self.stats.reconnect_count += 1
                logger.info(
                    "Stream resume attempt=%d delay=%.3f epoch=%d cursor=%d",
                    attempt + 1,
                    delay,
                    self._epoch,
                    self._last_event_id,
                )
                await asyncio.sleep(delay)
                try:
                    async with asyncio.timeout(self.config.ping_timeout):
                        self._websocket = await self._open()
                        await self._write(self._resume_message())
                        while True:
                            event = await self._read()
                            if (
                                event.is_error
                                and event.payload.get("code") == "session_unavailable"
                            ):
                                # The prior writer may still be releasing its claim.
                                break
                            await self._handle_event(event)
                            if self._dispatch.finished:
                                return
                            if event.type == "SESSION_STARTED":
                                if ending:
                                    # The server accepted us as active, so it never processed END.
                                    await self._write({"type": "END_SESSION"})
                                return
                except (ConnectionError, TimeoutError):
                    continue
            raise ReconnectError(self.config.reconnect_attempts)
        finally:
            self._resuming = False

    def _ack_audio(self, event: StreamEvent) -> None:
        sequence = event.payload.get("last_audio_sequence")
        if sequence is None:
            if self._resuming and self._audio.confirmed:
                raise ProtocolError("Missing confirmed audio sequence")
            return
        if type(sequence) is not int or sequence < self._audio.confirmed:
            raise ProtocolError("Invalid confirmed audio sequence")
        handoff = self._session_operation and self._resuming and event.type == "SESSION_STARTED"
        if sequence > self._sequence_counter and not handoff:
            raise ProtocolError("Server confirmed unsent audio")
        self._audio.acknowledge(sequence)
        self._sequence_counter = max(self._sequence_counter, sequence)

    async def _accept_attachment(self, event: StreamEvent) -> None:
        epoch = event.payload.get("attachment_epoch")
        token = event.payload.pop("attach_token", None)
        if (
            type(epoch) is not int
            or epoch <= self._epoch
            or not isinstance(token, str)
            or not token
            or event.payload.get("session_id") != event.stream_id
        ):
            raise ProtocolError("Invalid streaming attachment")
        self._ack_audio(event)
        self._epoch = epoch
        self._stream_id = event.stream_id
        self._attach_token = token
        # No public sender can pass the readiness barrier until this replay is done.
        for sequence, data in self._audio.remaining():
            await self._write(self._audio_message(sequence, data))
            self.stats.resent_chunks += 1
        if self._state != ClientState.SESSION_ENDING:
            self._state = ClientState.SESSION_ACTIVE
        self._resuming = False
        self._ready.set()
        self._start_ping()

    def _start_ping(self) -> None:
        if self.has_active_session and self.config.ping_interval > 0 and self._ping_task is None:
            self._ping_task = asyncio.create_task(self._ping_loop(), name="streaming-heartbeat")

    @staticmethod
    def _server_error(event: StreamEvent) -> SessionError:
        payload = event.payload
        code = payload.get("code")
        if code == "RESUME_GAP":
            details = payload.get("context", payload.get("details", {}))
            return ResumeGapError(
                "Server cannot satisfy the replay cursor",
                requested_event_id=details.get("requested_event_id"),
                oldest_available=details.get("oldest_available"),
            )
        return SessionError(f"Streaming server rejected request ({code})")

    def _publish(self, event: StreamEvent, *, replaying: bool = False) -> None:
        """Accept an event in all applicable buffers before updating counters."""
        terminal = event.type == "SESSION_ENDED"
        replay = self._replay if replaying and event.type != "SESSION_STARTED" else None
        final = self._final if terminal or event.type == "FINALIZED" else None
        if self.config.callback_only and not terminal:
            replay = final = None

        capacity = self.config.max_pending_events
        try:
            if (replay is not None and len(replay) >= capacity) or (
                final is not None and len(final) >= capacity
            ):
                raise asyncio.QueueFull
            self._dispatch.publish(event, terminal_resume=replaying and terminal)
        except asyncio.QueueFull as exc:
            raise ProtocolError("Client event backlog exceeded max_pending_events") from exc

        if replay is not None:
            replay.append(event)
        if final is not None:
            final.append(event)
        self.stats.events_received += 1
        if event.type == "PONG":
            self.stats.pong_count += 1
        if replaying and not event.is_error:
            self.stats.replayed_events += 1

    async def _handle_event(self, event: StreamEvent) -> None:
        """Route each accepted event once to every interested consumer."""
        same_session = event.stream_id == self._stream_id
        # A socket can answer PING before attachment, even while RESUME_SESSION
        # is in flight. Its reply belongs to the connection's own event sequence.
        if (
            self._state == ClientState.CONNECTED
            and event.type == "PONG"
            and not same_session
            and "last_audio_sequence" not in event.payload
        ):
            self._publish(event)
            return
        if self._stream_id is not None and not same_session and event.is_recoverable:
            raise ProtocolError("Event belongs to a different stream")
        if same_session and event.event_id <= self._last_event_id and event.is_recoverable:
            if self._resuming and event.type != "SESSION_STARTED":
                self.stats.duplicates_suppressed += 1
                logger.info(
                    "Suppressed replay event=%d cursor=%d", event.event_id, self._last_event_id
                )
                return
            raise ProtocolError("Non-monotonic stream event ID")
        if event.type == "SESSION_STARTED":
            await self._accept_attachment(event)
        elif event.type == "PONG":
            self._ack_audio(event)
        self._publish(event, replaying=self._resuming)
        if self._stream_id is None or event.stream_id == self._stream_id:
            self._last_event_id = event.event_id
        if event.type == "PARTIAL":
            self.stats.partials_received += 1
        elif event.type == "FINALIZED":
            self.stats.finalized_received += 1
        elif event.is_error:
            self.stats.errors_received += 1
            if not event.is_recoverable:
                self._dispatch.finish(self._server_error(event), reported=True)
        elif event.type == "SESSION_ENDED":
            self._attach_token = None
            self._audio.clear()
            self._dispatch.finish()
        callback = {
            "PARTIAL": self._on_partial,
            "FINALIZED": self._on_finalized,
            "SESSION_STARTED": self._on_session_started,
            "SESSION_ENDED": self._on_session_ended,
            "ERROR": self._on_error,
        }.get(event.type)
        if callback is not None:
            try:
                callback(event)
            except (Exception, asyncio.CancelledError) as exc:
                logger.warning("Streaming callback failed (%s)", type(exc).__name__)
                if event.type != "ERROR" and self._on_error is not None:
                    notice = StreamEvent(
                        event_id=event.event_id,
                        stream_id=event.stream_id,
                        type="ERROR",
                        ts_server=event.ts_server,
                        payload={
                            "code": "callback_error",
                            "message": f"{event.type} callback failed",
                            "recoverable": True,
                        },
                    )
                    try:
                        self._on_error(notice)
                    except (Exception, asyncio.CancelledError) as handler_error:
                        logger.warning(
                            "Streaming error callback failed (%s)", type(handler_error).__name__
                        )

    async def _ping_loop(self) -> None:
        while self.has_active_session:
            await asyncio.sleep(self.config.ping_interval)
            if not self.has_active_session or not self._ready.is_set():
                continue
            try:
                await self.ping()
            except StreamingClientError:
                if self._ready.is_set() and self.has_active_session:
                    await self._close_socket()

    async def _stop_ping(self) -> None:
        task, self._ping_task = self._ping_task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def _close_socket(self) -> None:
        socket, self._websocket = self._websocket, None
        if socket is not None:
            try:
                await socket.close()
            except Exception as exc:
                logger.debug("Socket close failed (%s)", type(exc).__name__)

    async def close(self) -> None:
        """Release transport resources. Closing without END_SESSION permits handoff."""
        async with self._close_lock:
            if self._state == ClientState.CLOSED:
                return
            self._generation += 1
            self._state = ClientState.CLOSED
            self._dispatch.finish()
            self._ready.set()
            await self._stop_ping()
            task, self._receive_task = self._receive_task, None
            if task is not None:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            await self._close_socket()
            self._audio.clear()

    async def __aenter__(self) -> StreamingClient:
        await self.connect()
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()


# =============================================================================
# Helper Functions
# =============================================================================


def create_client(
    url: str = "ws://localhost:8000/stream",
    **kwargs: Any,
) -> StreamingClient:
    """Create a StreamingClient with common defaults.

    This is a convenience function for creating a client with
    a URL and optional configuration overrides.

    Args:
        url: WebSocket URL.
        **kwargs: Configuration overrides (see StreamingConfig).

    Returns:
        StreamingClient instance.
    """
    config = StreamingConfig(url=url, **kwargs)
    return StreamingClient(config=config)


# =============================================================================
# Public API
# =============================================================================

__all__ = [
    # Main classes
    "StreamingClient",
    "StreamingConfig",
    "StreamEvent",
    "ClientStats",
    # Enums
    "EventType",
    "ClientState",
    # Exceptions
    "StreamingClientError",
    "ConnectionError",
    "ReconnectError",
    "SessionError",
    "ProtocolError",
    "ResumeGapError",
    # Factory function
    "create_client",
]
