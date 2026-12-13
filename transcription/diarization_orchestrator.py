"""
Diarization orchestration extracted from transcription.api.

This is kept separate so diarization logic can evolve without ballooning the public API module.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Literal

from .config import TranscriptionConfig
from .diarization import configured_mode
from .exceptions import TranscriptionError
from .models import DiarizationMeta, Transcript

logger = logging.getLogger(__name__)


def resume_diarization(
    transcript: Transcript, wav_path: Path, config: TranscriptionConfig
) -> Transcript:
    """Update a saved transcript without publishing a failed replacement for a simulation."""
    prior = (transcript.meta or {}).get("diarization") or {}
    result = _maybe_run_diarization(transcript=transcript, wav_path=wav_path, config=config)
    if prior.get("backend") != "stub":
        return result

    current = (result.meta or {}).get("diarization") or {}
    if current.get("status") != "ok":
        raise TranscriptionError(
            "Could not replace simulated speaker labels. Original JSON unchanged."
        )
    # The same local speaker IDs can now refer to different voices.
    result.speaker_stats = None
    result.chunks = None
    if result.annotations:
        result.annotations.pop("speaker_identity", None)
    return result


def _maybe_run_diarization(
    transcript: Transcript,
    wav_path: Path,
    config: TranscriptionConfig,
) -> Transcript:
    """
    Run diarization and turn building if enabled.

    Workflow:
    1. Instantiate pyannote-based Diarizer with provided device/min/max hints.
    2. Run diarizer on the normalized WAV to get speaker turns.
    3. Map turns onto ASR segments via assign_speakers().
    4. Group contiguous segments into turns with build_turns().
    5. Record status and error details in transcript.meta["diarization"].
    """
    if not config.enable_diarization:
        if transcript.meta is None:
            transcript.meta = {}
        transcript.meta["diarization"] = DiarizationMeta(
            requested=False,
            status="disabled",
            backend=None,
            num_speakers=None,
            error=None,
            error_type=None,
        ).to_dict()
        return transcript

    # Keep a snapshot so failures can't leave partial speaker state behind
    original_segments = [(seg, copy.deepcopy(seg.speaker)) for seg in transcript.segments]
    original_speakers = copy.deepcopy(transcript.speakers)
    original_turns = copy.deepcopy(transcript.turns)
    mode = configured_mode()
    backend = "stub" if mode == "stub" else "pyannote.audio"

    try:
        from .diarization import Diarizer, assign_speakers
        from .turns import build_turns

        diarizer = Diarizer(
            device=config.diarization_device,
            min_speakers=config.min_speakers,
            max_speakers=config.max_speakers,
            mode=mode,
        )
        speaker_turns = diarizer.run(wav_path)

        if len(speaker_turns) == 0:
            logger.warning("Diarization produced no speaker turns for %s", wav_path.name)

        unique_speakers = len({t.speaker_id for t in speaker_turns})
        if unique_speakers > 10:
            logger.warning(
                "Diarization found %d speakers for %s; this may indicate "
                "noisy audio or misconfiguration.",
                unique_speakers,
                wav_path.name,
            )

        transcript = assign_speakers(
            transcript,
            speaker_turns,
            overlap_threshold=config.overlap_threshold,
        )
        transcript = build_turns(transcript)

        if transcript.meta is None:
            transcript.meta = {}
        diar_meta = DiarizationMeta(
            status="ok",
            requested=True,
            backend=backend,
            num_speakers=len(transcript.speakers) if transcript.speakers else 0,
            error=None,
            error_type=None,
        )
        transcript.meta["diarization"] = diar_meta.to_dict()
        return transcript

    except Exception as exc:
        # Restore by identity even if the failed operation changed segment order or count.
        transcript.segments[:] = [seg for seg, _ in original_segments]
        for seg, speaker in original_segments:
            seg.speaker = speaker

        transcript.speakers = original_speakers
        transcript.turns = original_turns

        logger.warning(
            "Diarization failed for %s: %s. Restored prior speaker labels.",
            wav_path.name,
            exc,
            exc_info=True,
        )
        if transcript.meta is None:
            transcript.meta = {}

        error_msg = str(exc)
        cause = exc.__cause__
        cause_msg = str(cause) if cause else ""
        full_msg = f"{error_msg} {cause_msg}".lower()
        error_type = "unknown"

        if "hf_token" in full_msg or "use_auth_token" in full_msg:
            error_type = "auth"
        elif (
            isinstance(exc, ImportError | ModuleNotFoundError)
            or isinstance(cause, ImportError | ModuleNotFoundError)
            or "pyannote.audio" in full_msg
            or "no module named" in full_msg
        ):
            error_type = "missing_dependency"
        elif (
            "not found" in full_msg
            or isinstance(exc, FileNotFoundError)
            or isinstance(cause, FileNotFoundError)
        ):
            error_type = "file_not_found"

        status: Literal["skipped", "error"] = (
            "skipped" if error_type in {"missing_dependency", "auth"} else "error"
        )

        diar_meta = DiarizationMeta(
            status=status,
            requested=True,
            backend=backend,
            num_speakers=None,
            error=error_msg,
            error_type=error_type,
        )
        transcript.meta["diarization"] = diar_meta.to_dict()
        return transcript
