"""Stable public WebSocket route backed by the process-owned ASR runtime."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any, cast

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from starlette.requests import HTTPConnection

from .exceptions import (
    ASRInferenceError,
    RuntimeNotReadyError,
    StreamingInboundLimitError,
    StreamingNegotiationError,
    StreamingSessionLimitError,
    StreamingTransportCapacityError,
    StreamingTransportDeliveryError,
    TranscriptionError,
)
from .service_runtime import ASRRuntime
from .service_stream_sessions import registry_for, transport_limits
from .service_stream_sessions import router as sessions_router
from .streaming_registry import ManagedStream, new_token
from .streaming_revision_controller import (
    RevisionStreamingController,
    SpeechClassifier,
)
from .streaming_transport import (
    MAX_GAP_SEC,
    EventDurability,
    OutboundEventController,
    StreamingAdmissionController,
    StreamingTransportLimits,
    decode_audio_chunk_bounded,
    disable_legacy_replay,
    event_durability,
    session_deadline,
)
from .streaming_ws import (
    ClientMessageType,
    EventEnvelope,
    ServerMessageType,
    SessionState,
    WebSocketSessionConfig,
    WebSocketStreamingSession,
    parse_client_message,
)

logger = logging.getLogger(__name__)
router = APIRouter()

SpeechClassifierFactory = Callable[[], SpeechClassifier]


async def _send(
    transport: OutboundEventController,
    event: EventEnvelope,
    *,
    replay_eligible: bool = True,
) -> None:
    await transport.publish(event, replay_eligible=replay_eligible)


async def _send_terminal(
    transport: OutboundEventController,
    event: EventEnvelope,
) -> None:
    await transport.publish_terminal(event)
    await transport.drain()


def _application_state(websocket: HTTPConnection) -> Any:
    application = websocket.scope.get("app")
    return getattr(application, "state", None)


def _runtime(websocket: WebSocket) -> ASRRuntime | None:
    runtime = getattr(_application_state(websocket), "asr_runtime", None)
    return runtime if isinstance(runtime, ASRRuntime) else None


def _classifier(websocket: WebSocket) -> SpeechClassifier | None:
    factory = getattr(
        _application_state(websocket),
        "streaming_speech_classifier_factory",
        None,
    )
    if factory is None:
        return None
    if not callable(factory):
        raise TypeError("streaming_speech_classifier_factory must be callable")
    return cast(SpeechClassifierFactory, factory)()


def _admission(
    websocket: WebSocket,
    limits: StreamingTransportLimits,
) -> StreamingAdmissionController:
    state = _application_state(websocket)
    configured = getattr(state, "streaming_admission_controller", None)
    if configured is None:
        configured = StreamingAdmissionController(limits.max_active_sessions)
        state.streaming_admission_controller = configured
    if not isinstance(configured, StreamingAdmissionController):
        raise TypeError("streaming_admission_controller must be StreamingAdmissionController")
    return configured


def _terminal_event(
    session: WebSocketStreamingSession,
    error: TranscriptionError,
) -> EventEnvelope:
    session.state = SessionState.ERROR
    session.stats.errors += 1
    session.stats.events_sent += 1
    if isinstance(error, StreamingNegotiationError):
        message = "Unsupported streaming audio configuration"
    elif isinstance(error, RuntimeNotReadyError):
        message = "Streaming ASR runtime is not ready"
    elif isinstance(error, StreamingInboundLimitError):
        message = "Streaming audio message exceeds the server limit"
    elif isinstance(error, StreamingSessionLimitError):
        message = "Streaming session limit reached"
    elif isinstance(error, StreamingTransportCapacityError):
        message = "Streaming client is not consuming events fast enough"
    elif isinstance(error, StreamingTransportDeliveryError):
        message = "Streaming delivery failed"
    else:
        message = "Streaming ASR failed"
    return session._create_envelope(
        ServerMessageType.ERROR,
        {
            "code": error.reason_code,
            "message": message,
            "recoverable": False,
            "context": dict(error.context),
        },
    )


def _recoverable_event(
    session: WebSocketStreamingSession,
    *,
    code: str,
    message: str,
) -> EventEnvelope:
    return session.create_error_event(
        code=code,
        message=message,
        recoverable=True,
    )


def _resume_gap_event(
    session: WebSocketStreamingSession,
    *,
    last_event_id: int,
) -> EventEnvelope:
    session.state = SessionState.ERROR
    session.stats.errors += 1
    return session._create_envelope(
        ServerMessageType.ERROR,
        {
            "code": "RESUME_GAP",
            "message": "Delivered replay history cannot satisfy the requested cursor",
            "recoverable": False,
            "context": {"requested_event_id": last_event_id},
        },
    )


def _client_timestamp(payload: dict[str, Any]) -> int:
    timestamp = payload.get("timestamp", 0)
    try:
        return int(timestamp)
    except (TypeError, ValueError, OverflowError):
        return 0


def _client_owned_limit_mismatches(config_data: dict[str, Any]) -> dict[str, str]:
    return {
        name: "server_owned"
        for name in (
            "replay_buffer_size",
            "backpressure_threshold",
            "max_outbound_queue_bytes",
            "max_outbound_queue_events",
            *StreamingTransportLimits.__dataclass_fields__,
        )
        if name in config_data
    }


def _session_config(payload: dict[str, Any]) -> tuple[WebSocketSessionConfig, dict[str, Any]]:
    if payload.keys() - {"config"}:
        raise StreamingNegotiationError(
            "Unknown start option", context={"mismatches": {"config": "unknown_option"}}
        )
    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise StreamingNegotiationError(
            "Invalid config", context={"mismatches": {"config": "must_be_object"}}
        )
    config = config.copy()
    mismatches = _client_owned_limit_mismatches(config)
    supported = {
        "sample_rate",
        "audio_format",
        "channels",
        "max_gap_sec",
        "enable_diarization",
        "enable_prosody",
        "enable_emotion",
        "enable_categorical_emotion",
    }
    if config.keys() - supported - mismatches.keys():
        mismatches["config"] = "unknown_option"
    for name in ("sample_rate", "channels"):
        # JSON Schema treats equivalent decimal and integer constants alike.
        # Normalize at the wire boundary and keep the PCM engine strictly integer.
        value = config.get(name)
        if type(value) is float and value.is_integer():
            config[name] = int(value)
        elif name in config and type(value) is not int:
            mismatches[name] = "integer_required"
    for name in (
        "enable_diarization",
        "enable_emotion",
        "enable_categorical_emotion",
        "enable_prosody",
    ):
        if name in config and type(config[name]) is not bool:
            mismatches[name] = "boolean_required"
    if "audio_format" in config and config["audio_format"] != "pcm_s16le":
        mismatches["audio_format"] = "pcm_s16le_required"
    gap = config.get("max_gap_sec", 1.0)
    if type(gap) not in (float, int) or not 0.1 <= gap <= MAX_GAP_SEC:
        mismatches["max_gap_sec"] = "out_of_range"
    if mismatches:
        raise StreamingNegotiationError(
            "Unsupported streaming configuration", context={"mismatches": mismatches}
        )
    try:
        return WebSocketSessionConfig.from_dict(config), config
    except (TypeError, ValueError, OverflowError) as exc:
        raise StreamingNegotiationError(
            "Invalid config", context={"mismatches": {"config": "invalid"}}
        ) from exc


async def _attach(
    record: ManagedStream,
    transport: OutboundEventController,
    cursor: int,
    started: EventEnvelope | None,
    previous_token: str | None,
) -> bool:
    """Replay delivered state, finish pending first deliveries, then rotate credentials."""
    replay, gap = record.ledger.events_since(cursor)
    session = record.session
    if gap or cursor > record.ledger.delivered_through:
        await _send_terminal(transport, _resume_gap_event(session, last_event_id=cursor))
        return False
    if started is None:
        session.stats.resume_attempts += 1
        await transport.publish_replay(replay)
        await transport.drain()
        await transport.publish_many(record.outstanding())
        await transport.drain()
        if session.state is SessionState.ENDED:
            # Only previously produced output may be delivered. No new ASR,
            # attachment acknowledgement or audio after SESSION_ENDED.
            return True
        started = session._create_envelope(
            ServerMessageType.SESSION_STARTED, {"session_id": record.id}
        )
    durable = sum(event_durability(item) is EventDurability.DURABLE for item in replay)
    token = new_token()
    started.payload.update(
        {
            "attach_token": token,
            "attachment_epoch": record.epoch,
            "last_audio_sequence": session._last_chunk_sequence,
            "disconnect_ttl_sec": record.limits.disconnect_ttl_sec,
            "resumed": record.epoch > 1,
            "replayed_events": len(replay),
            "replayed_durable": durable,
            "replayed_transient": len(replay) - durable,
            "disconnected_seconds": record.disconnected_seconds,
        }
    )
    # The acknowledgement is connection-specific and carries a secret. It
    # must never enter the ledger or become visible to another attachment.
    await _send(transport, started, replay_eligible=False)
    await transport.drain()
    record.rotate_token(token, previous=previous_token)
    logger.info(
        "Stream ready stream=%s epoch=%d cursor=%d delivered=%d durable=%d transient=%d detached_sec=%.3f",
        record.id,
        record.epoch,
        cursor,
        record.ledger.delivered_through,
        durable,
        len(replay) - durable,
        record.disconnected_seconds,
    )
    return True


async def _reject_attachment(
    transport: OutboundEventController, controls: WebSocketStreamingSession
) -> None:
    await _send_terminal(
        transport,
        controls.create_error_event(
            code="session_unavailable",
            message="Cannot attach to this session",
            recoverable=False,
        ),
    )


@router.websocket("/stream")
async def websocket_stream(websocket: WebSocket) -> None:
    """Run stable revision-aware ASR on one bounded WebSocket connection."""

    await websocket.accept()
    limits = transport_limits(websocket)
    transport = OutboundEventController(websocket.send_json, limits=limits)
    await transport.start()
    admission = _admission(websocket, limits)
    registry = registry_for(websocket)
    record: ManagedStream | None = None
    epoch = 0
    disconnected = False
    query_id = websocket.query_params.get("session_id")

    connection_controls = WebSocketStreamingSession()
    disable_legacy_replay(connection_controls)
    session: WebSocketStreamingSession | None = None
    controller: RevisionStreamingController | None = None
    admitted_stream_id: str | None = None
    started_at: float | None = None

    try:
        while True:
            try:
                remaining = (
                    session_deadline(started_at, limits=limits)
                    if started_at is not None
                    else limits.max_session_duration_sec
                )
                async with asyncio.timeout(remaining):
                    message = await transport.receive(websocket.receive_text)
                    if transport.end_requested.is_set():
                        message = {"type": "END_SESSION"}
                    if record is not None:
                        record.confirm_attachment()
                        record.last_activity = time.time()
            except WebSocketDisconnect:
                raise
            except StreamingInboundLimitError as error:
                await _send_terminal(
                    transport, _terminal_event(session or connection_controls, error)
                )
                await websocket.close(code=1009)
                return
            except (TimeoutError, StreamingSessionLimitError):
                duration_error = StreamingSessionLimitError(
                    "Streaming session duration limit reached",
                    context={
                        "max_session_duration_sec": limits.max_session_duration_sec,
                    },
                )
                await _send_terminal(
                    transport,
                    (
                        controller.terminal_error_event(duration_error)
                        if controller is not None
                        else _terminal_event(session or connection_controls, duration_error)
                    ),
                )
                await websocket.close(code=1008)
                return
            except StreamingTransportDeliveryError:
                raise
            except Exception as error:  # noqa: BLE001 - return bounded protocol detail
                logger.warning("Failed to decode WebSocket message", exc_info=error)
                await _send(
                    transport,
                    _recoverable_event(
                        session or connection_controls,
                        code="invalid_message",
                        message="WebSocket message is invalid",
                    ),
                    replay_eligible=session is not None,
                )
                continue

            try:
                if not isinstance(message, dict):
                    raise ValueError("Expected a JSON object")
                message_type, payload = parse_client_message(message)
            except (TypeError, ValueError):
                logger.warning("Invalid WebSocket message type")
                await _send(
                    transport,
                    _recoverable_event(
                        session or connection_controls,
                        code="invalid_message_type",
                        message="WebSocket message type is invalid",
                    ),
                    replay_eligible=session is not None,
                )
                continue

            if message_type is ClientMessageType.PING:
                pong = (session or connection_controls).create_pong_event(
                    _client_timestamp(payload)
                )
                if session:
                    pong.payload["last_audio_sequence"] = session._last_chunk_sequence
                await _send(transport, pong, replay_eligible=False)
                continue

            if message_type in (ClientMessageType.START_SESSION, ClientMessageType.RESUME_SESSION):
                if session is not None:
                    await _send(
                        transport,
                        _recoverable_event(
                            session,
                            code="session_already_started",
                            message="Session already started",
                        ),
                    )
                    continue

                target = payload.get("session_id", query_id)
                cursor = payload.get("last_event_id", 0)
                existing: ManagedStream | None = None
                supplied: str | None = None
                if (
                    "session_id" in payload
                    or "attach_token" in payload
                    or "last_event_id" in payload
                    or query_id is not None
                    or message_type is ClientMessageType.RESUME_SESSION
                ):
                    supplied = payload.get("attach_token")
                    if isinstance(target, str) and isinstance(supplied, str):
                        existing = registry.authorized(target, supplied, for_attachment=True)
                    if (
                        existing is None
                        or existing.transport is not None
                        or (query_id is not None and query_id != target)
                        or type(cursor) is not int
                        or cursor < 0
                        or payload.keys() - {"session_id", "attach_token", "last_event_id"}
                    ):
                        await _reject_attachment(transport, connection_controls)
                        await websocket.close(code=1008)
                        return
                    candidate = existing.session
                    config_data = existing.public_config()
                else:
                    try:
                        config, config_data = _session_config(payload)
                    except StreamingNegotiationError as error:
                        await _send_terminal(transport, _terminal_event(connection_controls, error))
                        await websocket.close(code=1003)
                        return
                    candidate = WebSocketStreamingSession(config=config)
                    cursor = 0

                runtime = _runtime(websocket)
                if runtime is None or not runtime.ready:
                    state = runtime.state.value if runtime is not None else "missing"
                    readiness_error = RuntimeNotReadyError(
                        "The process-owned ASR runtime is not ready", context={"state": state}
                    )
                    await _send_terminal(
                        transport, _terminal_event(connection_controls, readiness_error)
                    )
                    await websocket.close(code=1013)
                    return

                try:
                    await admission.acquire(candidate.stream_id)
                except StreamingSessionLimitError as error:
                    await _send_terminal(transport, _terminal_event(connection_controls, error))
                    await websocket.close(code=1013)
                    return
                # Recheck after admission before committing the claim. Do not
                # release another socket's slot on a concurrent attach.
                if existing is not None and existing.transport is not None:
                    await _reject_attachment(transport, connection_controls)
                    await websocket.close(code=1008)
                    return
                admitted_stream_id = candidate.stream_id
                if existing is not None and (
                    not supplied
                    or registry.authorized(candidate.stream_id, supplied, for_attachment=True)
                    is not existing
                ):
                    await _reject_attachment(transport, connection_controls)
                    await websocket.close(code=1008)
                    return
                session = candidate
                record = existing
                if record is None:
                    record, _ = registry.create(session, limits, reserve=False)
                try:
                    epoch = registry.attach(record, transport)
                except StreamingSessionLimitError:
                    await _reject_attachment(transport, connection_controls)
                    await websocket.close(code=1008)
                    return
                controller = record.controller
                started_at = record.created
                started = None
                try:
                    if controller is None:
                        controller = RevisionStreamingController(
                            session,
                            runtime,
                            classifier=_classifier(websocket),
                            config=limits.asr_config(),
                        )
                        record.controller = controller
                        started = await controller.start(config_data)
                except TranscriptionError as error:
                    await _send_terminal(transport, _terminal_event(session, error))
                    await websocket.close(code=1003)
                    return
                if not await _attach(record, transport, cursor, started, supplied):
                    await websocket.close(code=1008)
                    return
                if session.state is SessionState.ENDED:
                    await transport.close(drain=False)
                    await websocket.close(code=1000)
                    return
                continue

            if session is None or controller is None or record is None:
                await _send(
                    transport,
                    _recoverable_event(
                        connection_controls,
                        code="no_session",
                        message="Send START_SESSION before this message",
                    ),
                    replay_eligible=False,
                )
                continue

            if message_type is ClientMessageType.AUDIO_CHUNK:
                try:
                    audio_bytes, sequence = decode_audio_chunk_bounded(
                        payload,
                        max_decoded_bytes=limits.max_decoded_audio_message_bytes,
                    )
                    events = await controller.process_audio_chunk(
                        audio_bytes,
                        sequence,
                    )
                except StreamingInboundLimitError as error:
                    logger.warning(
                        "Streaming audio chunk exceeded the server limit",
                        exc_info=error,
                    )
                    await _send_terminal(
                        transport,
                        controller.terminal_error_event(error),
                    )
                    await websocket.close(code=1009)
                    return
                except (TypeError, ValueError) as error:
                    logger.warning("Invalid streaming audio chunk", exc_info=error)
                    await _send(
                        transport,
                        _recoverable_event(
                            session,
                            code="invalid_audio_chunk",
                            message="Audio chunk is invalid",
                        ),
                    )
                    continue
                except TranscriptionError as error:
                    logger.error(
                        "Streaming ASR failed [%s]",
                        error.reason_code,
                        exc_info=error,
                    )
                    await _send_terminal(
                        transport,
                        controller.terminal_error_event(error),
                    )
                    await websocket.close(code=1011)
                    return

                record.stage(events)
                await transport.publish_many(events)
                continue

            if message_type is ClientMessageType.END_SESSION:
                try:
                    events = await controller.end()
                except TranscriptionError as error:
                    logger.error(
                        "Streaming ASR finalization failed [%s]",
                        error.reason_code,
                        exc_info=error,
                    )
                    await _send_terminal(
                        transport,
                        controller.terminal_error_event(error),
                    )
                    await websocket.close(code=1011)
                    return
                record.stage(events)
                await transport.publish_many(events)
                await transport.drain()
                await transport.close(drain=False)
                try:
                    await websocket.close(code=1000)
                except (RuntimeError, WebSocketDisconnect):
                    # A peer can close as soon as it sees SESSION_ENDED. It
                    # must not turn a completed session into an ASR error.
                    logger.debug("Peer already closed after SESSION_ENDED")
                return

            if message_type is ClientMessageType.TTS_STATE:
                session.set_tts_state(payload.get("playing") is True)
                continue

    except (WebSocketDisconnect, asyncio.CancelledError) as exc:
        disconnected = True
        if isinstance(exc, asyncio.CancelledError):
            raise
        logger.info(
            "WebSocket disconnected: stream_id=%s",
            session.stream_id if session is not None else "no_session",
        )
    except StreamingTransportCapacityError as error:
        logger.warning("WebSocket queue capacity exceeded")
        if controller is not None:
            controller.abort()
        try:
            await _send_terminal(transport, _terminal_event(session or connection_controls, error))
        except (StreamingTransportCapacityError, StreamingTransportDeliveryError):
            logger.warning("Cannot deliver terminal transport error")
        await websocket.close(code=1013)
    except StreamingTransportDeliveryError:
        disconnected = True
        logger.warning("WebSocket writer disconnected")
        try:
            await websocket.close(code=1011)
        except Exception:
            logger.debug("Failed to close failed WebSocket", exc_info=True)
    except Exception as error:  # noqa: BLE001 - log locally, sanitize remotely
        logger.exception("Unexpected error in stable WebSocket handler")
        if session is not None:
            typed = ASRInferenceError(
                "Unexpected streaming failure",
                context={
                    "phase": "route",
                    "violation": "unexpected_streaming_error",
                },
            )
            typed.__cause__ = error
            try:
                event = (
                    controller.terminal_error_event(typed)
                    if controller is not None
                    else _terminal_event(session, typed)
                )
                await _send_terminal(transport, event)
            except Exception:
                logger.debug("Failed to send terminal WebSocket error", exc_info=True)
        try:
            await websocket.close(code=1011)
        except Exception:
            logger.debug("Failed to close failed WebSocket", exc_info=True)
    finally:
        # Stop the old writer before making the ledger available to a new epoch.
        async def cleanup() -> None:
            await transport.abort()
            if admitted_stream_id is not None:
                await admission.release(admitted_stream_id)
            if record is not None and epoch:
                registry.release(record, epoch, disconnected=disconnected)

        await asyncio.shield(cleanup())
        logger.info(
            "Stable WebSocket connection closed: transport=%s",
            transport.metrics_receipt(),
        )


@router.get(
    "/stream/config",
    summary="Get stable streaming configuration",
    tags=["Streaming"],
)
async def get_stream_config(request: Request) -> JSONResponse:
    """Return the presently earned public streaming contract."""

    limits = transport_limits(request)
    return JSONResponse(
        status_code=200,
        content={
            "default_config": {
                "max_gap_sec": 1.0,
                "enable_diarization": False,
                "enable_emotion": False,
                "enable_prosody": False,
                "enable_categorical_emotion": False,
                "sample_rate": 16_000,
                "channels": 1,
                "audio_format": "pcm_s16le",
            },
            "server_limits": {
                "max_decoded_audio_message_bytes": (limits.max_decoded_audio_message_bytes),
                "max_message_bytes": limits.max_message_bytes,
                "max_session_duration_sec": limits.max_session_duration_sec,
                "max_active_sessions": limits.max_active_sessions,
                "max_disconnected_sessions": limits.max_disconnected_sessions,
                "disconnect_ttl_sec": limits.disconnect_ttl_sec,
                "max_outbound_queue_events": limits.max_queue_events,
                "max_outbound_queue_bytes": limits.max_queue_bytes,
                "pressure_events": limits.pressure_events,
                "pressure_bytes": limits.pressure_bytes,
                "max_durable_replay_events": limits.max_durable_replay_events,
                "max_durable_replay_bytes": limits.max_durable_replay_bytes,
                "max_transient_replay_events": limits.max_transient_replay_events,
                "max_transient_replay_bytes": limits.max_transient_replay_bytes,
                "send_timeout_sec": limits.send_timeout_sec,
                "drain_timeout_sec": limits.drain_timeout_sec,
            },
            "max_gap_sec_range": [0.1, MAX_GAP_SEC],
            "supported_audio_formats": ["pcm_s16le"],
            "supported_sample_rates": [16_000],
            "supported_channels": [1],
            "optional_live_enrichment": False,
            "schemas": {
                "config": "stream_event.schema.json#StableWebSocketConfig",
                "server": "stream_event.schema.json#StableWebSocketEvent",
            },
            "resume": {
                "scope": "process",
                "requires_attach_token": True,
                "max_live_attachments": 1,
            },
            "message_types": {
                "client": [
                    "START_SESSION",
                    "AUDIO_CHUNK",
                    "END_SESSION",
                    "RESUME_SESSION",
                    "PING",
                    "TTS_STATE",
                ],
                "server": [
                    "SESSION_STARTED",
                    "PARTIAL",
                    "FINALIZED",
                    "ERROR",
                    "SESSION_ENDED",
                    "PONG",
                ],
            },
        },
    )


router.include_router(sessions_router)
