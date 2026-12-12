"""Authenticated REST reservations for the process-local streaming route."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.requests import HTTPConnection

from .exceptions import StreamingSessionLimitError
from .streaming_registry import ManagedStream, StreamingSessionRegistry
from .streaming_transport import (
    DEFAULT_STREAMING_TRANSPORT_LIMITS,
    MAX_GAP_SEC,
    StreamingTransportLimits,
)
from .streaming_ws import WebSocketSessionConfig, WebSocketStreamingSession

router = APIRouter(prefix="/stream/sessions", tags=["Streaming"])
_auth = HTTPBearer(auto_error=False)
Credentials = Annotated[HTTPAuthorizationCredentials | None, Depends(_auth)]


def transport_limits(connection: HTTPConnection) -> StreamingTransportLimits:
    limits = getattr(connection.app.state, "streaming_transport_limits", None)
    if limits is None:
        return DEFAULT_STREAMING_TRANSPORT_LIMITS
    if not isinstance(limits, StreamingTransportLimits):
        raise TypeError("streaming_transport_limits must be StreamingTransportLimits")
    return limits


def registry_for(connection: HTTPConnection) -> StreamingSessionRegistry:
    registry: StreamingSessionRegistry = connection.app.state.streaming_registry
    return registry


def _authorized(
    request: Request, session_id: str, auth: HTTPAuthorizationCredentials | None
) -> ManagedStream:
    entry = registry_for(request).authorized(session_id, auth.credentials if auth else "")
    if entry is None:
        raise HTTPException(404, "Streaming session not found")
    return entry


@router.post("", status_code=201, summary="Create a streaming session")
async def create_session(
    request: Request,
    response: Response,
    max_gap_sec: float = Query(default=1.0, ge=0.1, le=MAX_GAP_SEC),
    sample_rate: int = Query(default=16000),
    channels: int = Query(default=1),
    audio_format: str = Query(default="pcm_s16le"),
    enable_prosody: bool = Query(default=False),
    enable_emotion: bool = Query(default=False),
    enable_categorical_emotion: bool = Query(default=False),
    enable_diarization: bool = Query(default=False),
    partial_results: bool = Query(default=True),
) -> dict[str, Any]:
    """Reserve a session. Keep the returned attach_token private and out of URLs."""
    accepted = {
        "max_gap_sec",
        "partial_results",
        "sample_rate",
        "channels",
        "audio_format",
        "enable_prosody",
        "enable_emotion",
        "enable_categorical_emotion",
        "enable_diarization",
    }
    if (
        request.headers.get("content-length", "0") != "0"
        or "transfer-encoding" in request.headers
        or set(request.query_params) - accepted
        or sample_rate != 16000
        or channels != 1
        or audio_format != "pcm_s16le"
        or enable_prosody
        or enable_emotion
        or enable_categorical_emotion
        or enable_diarization
    ):
        raise HTTPException(422, "Only mono 16 kHz pcm_s16le without live enrichment is supported")
    limits = transport_limits(request)
    session = WebSocketStreamingSession(
        config=WebSocketSessionConfig(max_gap_sec=max_gap_sec, partial_results=partial_results)
    )
    try:
        entry, token = registry_for(request).create(session, limits, reserve=True)
    except StreamingSessionLimitError as exc:
        raise HTTPException(503, "Streaming reservation limit reached") from exc
    response.headers["Cache-Control"] = "no-store"
    return {
        "session_id": entry.id,
        "attach_token": token,
        "websocket_url": f"/stream?session_id={entry.id}",
        "disconnect_ttl_sec": limits.disconnect_ttl_sec,
        "expires_at": entry.created_at
        + min(limits.disconnect_ttl_sec, limits.max_session_duration_sec),
        "config": entry.public_config(),
    }


@router.get("", summary="List streaming sessions authorized by the bearer token")
async def list_sessions(request: Request, auth: Credentials) -> dict[str, Any]:
    """Do not reveal another client's sessions, tokens or aggregate activity."""
    registry = registry_for(request)
    entries = registry.visible(auth.credentials if auth else "")
    limits = transport_limits(request)
    return {
        "sessions": [entry.info() for entry in entries],
        "count": len(entries),
        "registry_stats": {
            "total_sessions": len(entries),
            "by_status": {entry.status: 1 for entry in entries},
            "connected_count": sum(entry.transport is not None for entry in entries),
            "disconnected_ttl_sec": limits.disconnect_ttl_sec,
            "max_session_duration_sec": limits.max_session_duration_sec,
            "cleanup_interval_sec": limits.cleanup_interval_sec,
            "cleanup_task_running": registry.running,
        },
    }


@router.get("/{session_id}", summary="Get streaming session status")
async def get_session_status(
    request: Request, session_id: str, auth: Credentials
) -> dict[str, Any]:
    return _authorized(request, session_id, auth).info()


@router.delete("/{session_id}", summary="Close a streaming session")
async def close_session(request: Request, session_id: str, auth: Credentials) -> dict[str, str]:
    entry = _authorized(request, session_id, auth)
    await registry_for(request).close(entry, "administrative")
    return {"session_id": entry.id, "message": "Streaming session closed"}
