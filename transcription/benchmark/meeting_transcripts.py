"""Local transcription and opt-in, content-bound reuse for meeting evaluation."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import __version__
from ..build_info import get_build_id
from ..config import TranscriptionConfig
from ..llm_utils import render_conversation_for_llm
from ..models import Transcript
from ..receipt import get_git_commit
from ..writers import transcript_from_dict, write_json
from .asr_session import ASREvaluationSession
from .diagnostics import asr_settings, observed_asr
from .inputs import file_digest
from .results import content_digest, write_document


@dataclass(frozen=True)
class MeetingContext:
    text: str
    cues: bool
    asr: dict[str, Any]
    diarization: dict[str, str]
    path: Path | None
    hit: bool


def _valid(transcript: Transcript) -> bool:
    meta = (transcript.meta or {}).get("diarization") or {}
    return meta.get("status") == "ok" and any(s.text.strip() for s in transcript.segments)


def _cached(path: Path, identity: str) -> Transcript | None:
    """Only use the bytes whose digest and source match the retained sidecar."""
    try:
        index = json.loads(path.with_suffix(".source.json").read_text(encoding="utf-8"))
        if not isinstance(index, dict) or index.get("source") != identity:
            return None
        raw = path.read_bytes()
        if index.get("sha256") != hashlib.sha256(raw).hexdigest():
            return None
        transcript = transcript_from_dict(json.loads(raw))
        return transcript if _valid(transcript) else None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None


def transcription_settings(config: TranscriptionConfig) -> dict[str, Any]:
    return {
        "transcription": asr_settings(config),
        "tool_version": __version__,
        "git_commit": get_git_commit(),
        "build_id": get_build_id(),
        "diarization_mode": os.getenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto").lower(),
        "diarization_model": os.getenv(
            "SLOWER_WHISPER_PYANNOTE_MODEL", "pyannote/speaker-diarization-3.1"
        ),
    }


def prepare_context(
    session: ASREvaluationSession,
    audio: Path,
    audio_digest: str,
    config: TranscriptionConfig,
    *,
    cache: Path | None,
    roles: dict[str, str] | None,
    include_audio_cues: bool,
) -> MeetingContext:
    """Use the returned Transcript directly. An unrelated project JSON is never a cache hit."""
    settings = transcription_settings(config)
    source = content_digest({"audio": audio_digest, "name": audio.name, "settings": settings})
    path = cache / f"{source}.json" if cache is not None else None
    transcript = _cached(path, source) if path is not None else None
    hit = transcript is not None
    if transcript is None:
        transcript = session.transcribe(audio, config)
        if not _valid(transcript):
            raise ValueError("No usable diarized speech")
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            write_json(transcript, path)
            write_document(
                path.with_suffix(".source.json"), {"source": source, "sha256": file_digest(path)}
            )

    # Keep the cache independent of the rendering policy. Recompute local prosody
    # only for the cue-enabled condition. No emotion model or network is needed.
    observed = observed_asr(transcript)
    if include_audio_cues:
        from ..api import enrich_transcript
        from ..config import EnrichmentConfig

        transcript = enrich_transcript(
            transcript,
            audio,
            EnrichmentConfig(
                device="cpu",
                enable_prosody=True,
                enable_emotion=False,
                enable_categorical_emotion=False,
                enable_speaker_stats=False,
                enable_turn_metadata=False,
            ),
        )
        for segment in transcript.segments:
            state = segment.audio_state or {}
            extraction = state.get("extraction_status", {})
            if extraction.get("prosody") != "success" or extraction.get("errors"):
                # The enrichment API returns a neutral placeholder after a failure.
                segment.audio_state = None

    def render(cues: bool) -> str:
        return render_conversation_for_llm(
            transcript,
            mode="turns",
            include_audio_cues=cues,
            include_timestamps=True,
            include_metadata=False,
            speaker_labels=roles,
        )

    text = render(include_audio_cues)
    if not text.strip():
        raise ValueError("No conversation content")
    cues = include_audio_cues and text != render(False)
    status = (transcript.meta or {})["diarization"]
    backend = "stub" if settings["diarization_mode"] == "stub" else status.get("backend")
    return MeetingContext(text, cues, observed, {"backend": backend} if backend else {}, path, hit)
