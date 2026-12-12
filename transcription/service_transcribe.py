"""Compose the runtime-backed batch endpoint and the deprecated SSE endpoint."""

from __future__ import annotations

import logging
import secrets
import tempfile
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from .api import transcribe_file as transcribe_file
from .config import TranscriptionConfig, WhisperTask, validate_compute_type
from .exceptions import ConfigurationError
from .service_runtime_transcribe import router as batch_router
from .service_runtime_transcribe import transcribe_audio as transcribe_audio
from .service_settings import MAX_AUDIO_SIZE_MB
from .service_sse import _generate_sse_transcription
from .service_validation import safe_audio_suffix, save_upload_file_streaming, validate_audio_format
from .source_identity import safe_source_name

logger = logging.getLogger(__name__)

sse_router = APIRouter()


@sse_router.post(
    "/transcribe/stream",
    summary="Return a completed batch transcription as SSE (deprecated)",
    deprecated=True,
    description=(
        "Experimental batch-result stream. The complete upload is transcribed and optional "
        "speaker assignment finishes before any segment is emitted. Results use FINALIZED, "
        "SESSION_ENDED or ERROR. No partial hypotheses, replay or resume. "
        "Use POST /transcribe for batch JSON or WebSocket /stream for live PCM."
    ),
    tags=["Transcription"],
    response_class=StreamingResponse,
    responses={
        200: {
            "description": "Completed batch results delivered as SSE",
            "headers": {"X-Transcription-Mode": {"schema": {"type": "string", "enum": ["batch"]}}},
            "content": {
                "text/event-stream": {
                    "example": (
                        'data: {"event_id": 1, "stream_id": "sse-abc123", "type": "FINALIZED", '
                        '"ts_server": 1705123456789, "segment_id": "seg-0", '
                        '"ts_audio_start": 0.0, "ts_audio_end": 2.5, '
                        '"payload": {"segment": {"id": 0, "start": 0.0, "end": 2.5, '
                        '"text": "Hello world"}}}\n\n'
                        'data: {"event_id": 2, "stream_id": "sse-abc123", "type": "FINALIZED", '
                        '"ts_server": 1705123456800, "segment_id": "seg-1", '
                        '"payload": {"segment": {"id": 1, "start": 2.5, "end": 5.0, '
                        '"text": "This is the final segment."}}}\n\n'
                        'data: {"event_id": 3, "stream_id": "sse-abc123", "type": "SESSION_ENDED", '
                        '"ts_server": 1705123456850, '
                        '"payload": {"stats": {"segments_finalized": 2}, "total_segments": 2}}\n\n'
                    )
                }
            },
        },
        400: {"description": "Invalid configuration or audio format"},
        413: {"description": "File too large"},
        500: {"description": "Internal server error"},
    },
)
async def transcribe_audio_streaming(
    audio: Annotated[UploadFile, File(description="Audio file to transcribe")],
    model: Annotated[
        str,
        Query(
            description="Whisper model to use (tiny, base, small, medium, large-v3)",
            examples=["large-v3"],
        ),
    ] = "large-v3",
    language: Annotated[
        str | None,
        Query(
            description="Language code (e.g., 'en', 'es', 'fr'). If null, auto-detect is used.",
            examples=["en", "es", "fr"],
        ),
    ] = None,
    device: Annotated[
        str,
        Query(
            description="Device to use for inference ('cuda' or 'cpu')",
            examples=["cuda", "cpu"],
        ),
    ] = "cpu",
    compute_type: Annotated[
        str | None,
        Query(
            description=(
                "Compute precision override (float16, float32, int8). "
                "Leave empty to auto-select based on device."
            ),
            examples=["float16", "float32"],
        ),
    ] = None,
    task: Annotated[
        str,
        Query(
            description="Task to perform ('transcribe' or 'translate' to English)",
            examples=["transcribe", "translate"],
        ),
    ] = "transcribe",
    enable_diarization: Annotated[
        bool,
        Query(
            description="Run speaker diarization (pyannote.audio)",
            examples=[False, True],
        ),
    ] = False,
    diarization_device: Annotated[
        str,
        Query(
            description="Device for diarization ('cuda', 'cpu', or 'auto')",
            examples=["auto"],
        ),
    ] = "auto",
    min_speakers: Annotated[
        int | None,
        Query(
            description="Minimum number of speakers expected (hint to diarization model)",
            ge=1,
            examples=[2],
        ),
    ] = None,
    max_speakers: Annotated[
        int | None,
        Query(
            description="Maximum number of speakers expected (hint to diarization model)",
            ge=1,
            examples=[4],
        ),
    ] = None,
    overlap_threshold: Annotated[
        float | None,
        Query(
            description="Minimum overlap ratio (0.0-1.0) required to assign a speaker to a segment",
            ge=0.0,
            le=1.0,
            examples=[0.3],
        ),
    ] = None,
    word_timestamps: Annotated[
        bool,
        Query(
            description="Enable word-level timestamps in the response",
            examples=[False, True],
        ),
    ] = False,
) -> StreamingResponse:
    """Return a deprecated SSE response for one complete, request-owned transcription."""

    from .audio_io import normalize_single

    # Validate task
    if task not in ("transcribe", "translate"):
        logger.warning("Invalid task parameter: %s", task)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid task '{task}'. Must be 'transcribe' or 'translate'.",
        )

    # Validate device
    if device not in ("cuda", "cpu"):
        logger.warning("Invalid device parameter: %s", device)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid device '{device}'. Must be 'cuda' or 'cpu'.",
        )

    # Validate diarization device
    if diarization_device not in ("cuda", "cpu", "auto"):
        logger.warning("Invalid diarization_device parameter: %s", diarization_device)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid diarization_device '{diarization_device}'. "
                "Must be 'cuda', 'cpu', or 'auto'."
            ),
        )

    try:
        normalized_compute_type = validate_compute_type(compute_type)
    except ConfigurationError as e:
        logger.warning("Invalid compute_type: %s", compute_type, exc_info=e)
        raise HTTPException(
            status_code=400,
            detail=f"Invalid compute_type '{compute_type}'. See logs for details.",
        ) from e

    task_value = cast(WhisperTask, task)

    # Reject invalid configuration before saving or normalizing uploaded audio.
    try:
        # Create transcription config
        extra_kwargs: dict[str, Any] = {}
        if overlap_threshold is not None:
            extra_kwargs["overlap_threshold"] = overlap_threshold

        config = TranscriptionConfig(
            model=model,
            language=language,
            device=device,
            compute_type=normalized_compute_type,
            task=task_value,
            skip_existing_json=False,
            enable_diarization=enable_diarization,
            diarization_device=diarization_device,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            word_timestamps=word_timestamps,
            **extra_kwargs,
        )
    except (ConfigurationError, TypeError, ValueError) as error:
        logger.warning("Invalid transcription configuration")
        raise HTTPException(
            status_code=400,
            detail="Invalid transcription configuration. Check parameter values.",
        ) from error

    source_name = safe_source_name(audio.filename)
    temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    tmpdir_path = Path(temporary.name)
    try:
        safe_suffix = safe_audio_suffix(audio.filename)
        random_id = secrets.token_hex(16)
        audio_path = tmpdir_path / f"audio_{random_id}{safe_suffix}"

        # Stream file to disk to prevent DoS (memory exhaustion)
        await save_upload_file_streaming(
            audio,
            audio_path,
            max_bytes=MAX_AUDIO_SIZE_MB * 1024 * 1024,
            file_type="audio",
        )

        # Validate audio format
        await run_in_threadpool(validate_audio_format, audio_path)

        # Normalize audio to 16kHz mono WAV
        norm_path = tmpdir_path / f"norm_{random_id}.wav"
        try:
            await run_in_threadpool(normalize_single, audio_path, norm_path)
        except Exception as e:
            logger.error("Failed to normalize audio", exc_info=e)
            raise HTTPException(
                status_code=400,
                detail="Failed to normalize audio. Ensure ffmpeg is installed.",
            ) from e

        if not norm_path.exists():
            raise HTTPException(
                status_code=500,
                detail="Audio normalization failed: output file not created.",
            )

        async def generate_with_cleanup() -> AsyncGenerator[str, None]:
            try:
                async for event in _generate_sse_transcription(
                    norm_path, config, word_timestamps, source_name=source_name
                ):
                    yield event
            finally:
                temporary.cleanup()

        return StreamingResponse(
            generate_with_cleanup(),
            background=BackgroundTask(temporary.cleanup),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Transcription-Mode": "batch",
            },
        )

    except HTTPException:
        temporary.cleanup()
        raise
    except Exception as e:
        temporary.cleanup()
        logger.exception("Unexpected error setting up SSE batch results")
        raise HTTPException(
            status_code=500,
            detail="Unexpected error setting up transcription stream",
        ) from e


# Preserve the combined router for callers that mount this module directly.
router = APIRouter()
router.include_router(batch_router)
router.include_router(sse_router)
