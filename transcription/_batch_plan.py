"""Read-only batch decisions shared by the CLI preview and execution paths."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

from .config import EnrichmentConfig, Paths, TranscriptionConfig
from .diarization import configured_mode
from .exceptions import EnrichmentError, TranscriptionError
from .models import Transcript
from .transcription_helpers import _turns_have_metadata

TurnsHaveMetadataFn = Callable[[Any], bool]


def raw_sources_by_stem(paths: Paths) -> dict[str, Path]:
    """Index raw files by normalized output stem and reject collisions early."""
    if not paths.raw_dir.exists():
        return {}
    grouped: dict[str, list[Path]] = {}
    for candidate in sorted(paths.raw_dir.iterdir()):
        if candidate.is_file():
            grouped.setdefault(candidate.stem.casefold(), []).append(candidate)

    collisions = {stem: candidates for stem, candidates in grouped.items() if len(candidates) > 1}
    if collisions:
        details = "; ".join(
            f"{stem}: {', '.join(candidate.name for candidate in candidates)}"
            for stem, candidates in sorted(collisions.items())
        )
        raise TranscriptionError(
            f"Raw audio files would overwrite the same normalized WAV: {details}"
        )

    return {stem: candidates[0] for stem, candidates in grouped.items()}


def normalized_inputs(paths: Paths, additional: Iterable[Path]) -> list[Path]:
    """Account for existing normalized audio and pending or failed conversions once each."""
    existing = (p for p in paths.norm_dir.glob("*.wav") if p.is_file())
    return sorted(set(existing).union(additional))


def resume_actions(transcript: Transcript, config: TranscriptionConfig | None) -> tuple[bool, bool]:
    """Return the diarization and chunking upgrades requested for existing output."""
    if config is None:
        return False, False
    diarize = False
    if config.enable_diarization:
        diar_meta = (transcript.meta or {}).get("diarization") or {}
        diarize = diar_meta.get("status") not in {"success", "ok"} or (
            diar_meta.get("backend") == "stub" and configured_mode() != "stub"
        )
    return diarize, config.enable_chunking


def enrichment_inputs(paths: Paths, selected: Path | None = None) -> list[Path]:
    """Select the same project transcripts for preview and in-place enrichment."""
    if selected is None:
        return sorted(paths.json_dir.glob("*.json"))

    directory = paths.json_dir
    path = directory / selected.name
    if (
        selected.suffix != ".json"
        or (
            selected.parent not in (Path("."), Path(directory.name))
            and selected.parent.absolute() != directory.absolute()
        )
        or path.is_symlink()
        or not path.is_file()
    ):
        raise EnrichmentError(f"--file must name a regular .json file in {directory}: {selected}")
    return [path]


def audio_requested(config: EnrichmentConfig) -> bool:
    """Only these three feature families require reading the waveform."""
    return config.enable_prosody or config.enable_emotion or config.enable_categorical_emotion


def _total_audio_failure(transcript: Transcript) -> str | None:
    """Return one diagnostic only when every segment explicitly failed.

    A partial measurement is useful. Older states without extraction status
    also retain their existing resume behavior.
    """
    reason = None
    for segment in transcript.segments:
        status = (segment.audio_state or {}).get("extraction_status")
        if not isinstance(status, dict):
            return None
        heads = (
            status.get("prosody"),
            status.get("emotion_dimensional"),
            status.get("emotion_categorical"),
        )
        if "success" in heads:
            return None
        errors = status.get("errors")
        if errors:
            reason = reason or str(errors[0] if isinstance(errors, list) else errors)
        elif "failed" in heads:
            reason = reason or "All requested audio features failed"
        else:
            return None
    return reason


def check_audio_result(transcript: Transcript) -> None:
    """Reject a wholly failed audio pass before writing a file or returning a result."""
    reason = _total_audio_failure(transcript)
    if reason is not None:
        raise EnrichmentError(f"No audio measurements succeeded. Original JSON unchanged. {reason}")


def enrichment_action(
    transcript: Transcript,
    config: EnrichmentConfig,
    turns_have_metadata: TurnsHaveMetadataFn = _turns_have_metadata,
) -> Literal["enrich", "metadata", "skip"]:
    """Choose one action for the CLI, read-only preview and both Python entry points."""
    refresh = not config.skip_existing
    if audio_requested(config) and (
        refresh
        or not transcript.segments
        or any(segment.audio_state is None for segment in transcript.segments)
        or _total_audio_failure(transcript) is not None
    ):
        return "enrich"
    if (
        (config.enable_turn_metadata and (refresh or not turns_have_metadata(transcript.turns)))
        or (config.enable_speaker_stats and (refresh or not transcript.speaker_stats))
        or (
            config.enable_semantic_annotator
            and (refresh or not (transcript.annotations or {}).get("semantic"))
        )
        or config.post_processing_enabled
    ):
        return "metadata"
    return "skip"
