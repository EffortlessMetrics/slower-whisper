"""Deprecated SSE transport for the completed result of a batch transcription."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from .config import TranscriptionConfig
from .models import Transcript
from .service_serialization import _segment_to_dict

logger = logging.getLogger(__name__)


class SSEStreamingSession:
    """Number non-resumable result events within one HTTP response."""

    def __init__(self) -> None:
        """Initialize a new SSE streaming session."""
        self.stream_id = f"sse-{uuid.uuid4()}"
        self._event_id_counter = 0
        self._segment_seq = 0
        self._start_time = time.monotonic()
        self._segments_finalized = 0
        self._errors = 0

    def _next_event_id(self) -> int:
        """Generate next monotonically increasing event ID."""
        self._event_id_counter += 1
        return self._event_id_counter

    def _next_segment_id(self) -> str:
        """Generate next segment ID."""
        seg_id = f"seg-{self._segment_seq}"
        self._segment_seq += 1
        return seg_id

    def _server_timestamp(self) -> int:
        """Get current server timestamp in milliseconds."""
        return int(time.time() * 1000)

    def create_envelope(
        self,
        event_type: str,
        payload: dict[str, Any],
        segment_id: str | None = None,
        ts_audio_start: float | None = None,
        ts_audio_end: float | None = None,
    ) -> dict[str, Any]:
        """Create an event envelope with current metadata."""
        result: dict[str, Any] = {
            "event_id": self._next_event_id(),
            "stream_id": self.stream_id,
            "type": event_type,
            "ts_server": self._server_timestamp(),
            "payload": payload,
        }
        if segment_id is not None:
            result["segment_id"] = segment_id
        if ts_audio_start is not None:
            result["ts_audio_start"] = ts_audio_start
        if ts_audio_end is not None:
            result["ts_audio_end"] = ts_audio_end
        return result

    def get_stats(self) -> dict[str, Any]:
        """Get session statistics."""
        duration = time.monotonic() - self._start_time
        return {
            "segments_partial": 0,
            "segments_finalized": self._segments_finalized,
            "errors": self._errors,
            "duration_sec": round(duration, 3),
        }


def _run_batch(
    audio_path: Path, config: TranscriptionConfig, source_name: str | None = None
) -> Transcript:
    """Process a normalized upload through the file API without writing output files."""
    from .diarization_orchestrator import _maybe_run_diarization
    from .service_runtime import RuntimeProfile
    from .transcription_helpers import _get_wav_duration_seconds, _maybe_build_chunks
    from .transcription_orchestrator import _transcribe_normalized

    transcript = _transcribe_normalized(
        audio_path,
        source_name=source_name or audio_path.name,
        root=audio_path.parent,
        config=config,
        asr_cfg=RuntimeProfile.from_config(config).to_asr_config(),
        engine=None,
        get_wav_duration_seconds=_get_wav_duration_seconds,
        maybe_run_diarization=_maybe_run_diarization,
        maybe_build_chunks=_maybe_build_chunks,
    )
    # Temporary server paths are not client-visible project roots.
    if transcript.meta is not None:
        transcript.meta.pop("root", None)
    return transcript


def _encode(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, allow_nan=False)}\n\n"


async def _generate_sse_transcription(
    audio_path: Path,
    config: TranscriptionConfig,
    include_words: bool,
    *,
    source_name: str | None = None,
) -> AsyncGenerator[str, None]:
    """Serialize an already complete batch at the HTTP consumer's pace.

    The legacy route allows independent model choices. It has no WebSocket
    controller or replay window. Keep its synchronous work in the shared
    thread pool and avoid a second, unbounded queue of serialized results.
    """
    from starlette.concurrency import run_in_threadpool

    session = SSEStreamingSession()
    if not audio_path.is_file():
        yield _encode(
            session.create_envelope(
                "ERROR",
                {
                    "code": "file_not_found",
                    "message": "Audio file not found",
                    "recoverable": False,
                },
            )
        )
        return
    try:
        transcript = await run_in_threadpool(_run_batch, audio_path, config, source_name)
        for segment in transcript.segments:
            payload = _segment_to_dict(segment, include_words=include_words)
            event = session.create_envelope(
                "FINALIZED",
                {"segment": payload},
                segment_id=session._next_segment_id(),
                ts_audio_start=segment.start,
                ts_audio_end=segment.end,
            )
            session._segments_finalized += 1
            yield _encode(event)

        yield _encode(
            session.create_envelope(
                "SESSION_ENDED",
                {
                    "stats": session.get_stats(),
                    "total_segments": len(transcript.segments),
                    "language": transcript.language,
                    "file_name": source_name or transcript.file_name,
                    "speakers": transcript.speakers,
                    "meta": transcript.meta,
                },
            )
        )
    except Exception:
        logger.exception("SSE batch transcription failed")
        session._errors += 1
        yield _encode(
            session.create_envelope(
                "ERROR",
                {
                    "code": "transcription_error",
                    "message": "Transcription failed",
                    "recoverable": False,
                },
            )
        )
