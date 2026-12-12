"""Stage 1: ASR transcription pipeline.

This module implements the core transcription pipeline (run_pipeline) that:
1. Normalizes audio files to 16kHz mono WAV using ffmpeg
2. Transcribes audio using faster-whisper
3. Writes output to JSON, TXT, and SRT formats

The pipeline is the entry point for all transcription operations and is called
by both the CLI and public API. It handles batch processing, progress tracking,
and error recovery.
"""

import logging
import time
import wave
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import __version__ as PIPELINE_VERSION
from . import audio_io, writers
from .asr_engine import TranscriptionEngine
from .config import AppConfig, Paths, TranscriptionConfig
from .exceptions import TranscriptionError
from .meta_utils import build_generation_metadata
from .models import Transcript
from .source_identity import safe_source_name

logger = logging.getLogger(__name__)


@dataclass
class PipelineFileResult:
    """Result of processing a single audio file in the pipeline.

    Tracks the outcome of normalizing, transcribing, and optionally
    diarizing a single audio file through the run_pipeline() function.
    """

    file_name: str
    status: str  # "success", "skipped", "diarized_only", "error"
    error_message: str | None = None


@dataclass
class PipelineBatchResult:
    """Result of batch pipeline processing in run_pipeline().

    Tracks success/failure statistics, timing metrics, and per-file results.
    """

    total_files: int
    processed: int
    skipped: int
    diarized_only: int
    failed: int
    total_audio_seconds: float
    total_time_seconds: float
    file_results: list[PipelineFileResult] = field(default_factory=list)
    # Exclude older, unrelated or failed outputs from directory API results.
    transcript_paths: list[Path] = field(default_factory=list)

    @property
    def overall_rtf(self) -> float:
        """Real-time factor (processing time / audio duration)."""
        if self.total_audio_seconds > 0:
            return self.total_time_seconds / self.total_audio_seconds
        return 0.0


def _get_duration_seconds(path: Path) -> float:
    """Return the duration of a WAV file in seconds."""
    try:
        with wave.open(str(path), "rb") as wav_file:
            frames = wav_file.getnframes()
            rate = wav_file.getframerate()
        return frames / float(rate) if rate else 0.0
    except Exception as exc:
        logger.warning(
            "Could not read duration for %s: %s",
            path.name,
            exc,
            exc_info=True,
        )
        return 0.0


def _raw_sources_by_stem(paths: Paths) -> dict[str, Path]:
    """Index raw files by normalized output stem and reject collisions early."""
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


def _source_name_for_normalized(
    raw_sources: dict[str, Path],
    wav: Path,
) -> str:
    """Resolve one normalized WAV to its caller-facing source identity."""
    source = raw_sources.get(wav.stem.casefold())
    return safe_source_name(source.name if source is not None else wav.name)


def _build_meta(
    cfg: AppConfig,
    transcript: Transcript,
    audio_path: Path,
    duration_sec: float,
) -> dict[str, Any]:
    """Build a metadata dictionary describing this transcript generation run."""
    del audio_path
    return build_generation_metadata(
        transcript,
        duration_sec=duration_sec,
        model_name=cfg.asr.model_name,
        config_device=cfg.asr.device,
        config_compute_type=cfg.asr.compute_type,
        beam_size=cfg.asr.beam_size,
        vad_min_silence_ms=cfg.asr.vad_min_silence_ms,
        language_hint=cfg.asr.language,
        task=cfg.asr.task,
        pipeline_version=PIPELINE_VERSION,
        root=cfg.paths.root,
    )


def _close_operation_engine(engine: object) -> None:
    """Close one operation-owned engine without masking pipeline results."""
    close = getattr(engine, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception as exc:
        logger.warning(
            "Failed to close transcription engine: %s",
            exc,
            exc_info=True,
        )


def run_pipeline(
    cfg: AppConfig,
    diarization_config: TranscriptionConfig | None = None,
) -> PipelineBatchResult:
    """Normalize, transcribe, enrich, and write one project operation."""
    paths = cfg.paths

    audio_io.ensure_dirs(paths)
    raw_sources = _raw_sources_by_stem(paths)
    failures = audio_io.normalize_all(paths) or {}

    # Include failed destinations even when no WAV was created. A failed
    # refresh may have left an earlier WAV, which must not enter inference.
    norm_files = sorted(set(paths.norm_dir.glob("*.wav")).union(failures))
    if not norm_files:
        logger.warning("No .wav files found in input_audio/. Nothing to transcribe.")
    if diarization_config is not None:
        cfg.asr.word_timestamps = diarization_config.word_timestamps

    with ExitStack() as resources:
        return _run_normalized_files(
            cfg, diarization_config, norm_files, raw_sources, failures, resources
        )


def _write_outputs(transcript: Transcript, json_path: Path, txt_path: Path, srt_path: Path) -> None:
    """Commit JSON last because its presence controls batch resume."""
    writers.write_txt(transcript, txt_path)
    writers.write_srt(transcript, srt_path)
    writers.write_json(transcript, json_path)


def _resume_file(
    source_name: str,
    wav: Path,
    json_path: Path,
    txt_path: Path,
    srt_path: Path,
    config: TranscriptionConfig | None,
) -> PipelineFileResult:
    """Read once, preserve unreadable output and apply requested upgrades in order."""
    stage = "Load"
    try:
        transcript = writers.load_transcript_from_json(json_path)
        diarize = False
        if config is not None and config.enable_diarization:
            diar_meta = (transcript.meta or {}).get("diarization") or {}
            diarize = diar_meta.get("status") not in {"success", "ok"}
            if diarize:
                from .diarization_orchestrator import _maybe_run_diarization

                stage = "Diarization"
                transcript = _maybe_run_diarization(
                    transcript=transcript, wav_path=wav, config=config
                )
        chunk = config is not None and config.enable_chunking
        if config is not None and chunk:
            from .transcription_helpers import _maybe_build_chunks

            try:
                transcript = _maybe_build_chunks(transcript, config)
            except Exception:
                # Chunks are optional. Retain usable ASR and any speaker upgrade.
                logger.exception("Failed to update chunks for %s", json_path.name)
                chunk = False

        stage = "Write"
        if diarize:
            _write_outputs(transcript, json_path, txt_path, srt_path)
            return PipelineFileResult(source_name, "diarized_only")
        if chunk:
            writers.write_json(transcript, json_path)
        return PipelineFileResult(source_name, "skipped")
    except Exception as exc:
        logger.exception("%s failed for %s", stage, json_path.name)
        return PipelineFileResult(source_name, "error", f"{stage} failed: {exc}")


def _run_normalized_files(
    cfg: AppConfig,
    diarization_config: TranscriptionConfig | None,
    norm_files: list[Path],
    raw_sources: dict[str, Path],
    failures: dict[Path, str],
    resources: ExitStack,
) -> PipelineBatchResult:
    """Process already-normalized files through one operation-owned engine."""
    paths = cfg.paths

    logger.info("=== Step 3: Transcribing normalized audio ===")
    total = len(norm_files)
    processed = skipped = failed = 0
    diarized_only = 0
    total_audio = 0.0
    total_time = 0.0
    file_results: list[PipelineFileResult] = []
    transcript_paths: list[Path] = []
    engine: TranscriptionEngine | None = None

    for idx, wav in enumerate(norm_files, start=1):
        logger.info("[%d/%d] %s", idx, total, wav.name)
        stem = wav.stem
        source_name = _source_name_for_normalized(raw_sources, wav)
        if wav in failures:
            failed += 1
            file_results.append(
                PipelineFileResult(source_name, "error", f"Normalization failed: {failures[wav]}")
            )
            continue
        json_path = paths.json_dir / f"{stem}.json"
        txt_path = paths.transcripts_dir / f"{stem}.txt"
        srt_path = paths.transcripts_dir / f"{stem}.srt"

        if cfg.skip_existing_json and json_path.exists():
            result = _resume_file(
                source_name, wav, json_path, txt_path, srt_path, diarization_config
            )
            file_results.append(result)
            skipped += result.status == "skipped"
            diarized_only += result.status == "diarized_only"
            failed += result.status == "error"
            if result.status != "error":
                transcript_paths.append(json_path)
            continue

        if engine is None:
            engine = TranscriptionEngine(cfg.asr)
            resources.callback(_close_operation_engine, engine)

        duration = _get_duration_seconds(wav)
        total_audio += duration

        start = time.perf_counter()
        try:
            transcript = engine.transcribe_file(wav)
        except Exception as exc:
            logger.error(
                "Failed to transcribe %s: %s",
                wav.name,
                exc,
                exc_info=True,
            )
            failed += 1
            file_results.append(
                PipelineFileResult(
                    file_name=source_name,
                    status="error",
                    error_message=f"Transcription failed: {exc}",
                )
            )
            continue
        elapsed = time.perf_counter() - start
        total_time += elapsed

        rtf = elapsed / duration if duration > 0 else 0.0
        logger.info(
            "  [stats] audio=%.1f min, wall=%.1fs, RTF=%.2fx",
            duration / 60,
            elapsed,
            rtf,
        )

        transcript.file_name = source_name
        transcript.meta = _build_meta(cfg, transcript, wav, duration)

        if diarization_config:
            from .diarization_orchestrator import _maybe_run_diarization

            transcript = _maybe_run_diarization(
                transcript=transcript,
                wav_path=wav,
                config=diarization_config,
            )
            if getattr(diarization_config, "enable_chunking", False):
                from .transcription_helpers import _maybe_build_chunks

                transcript = _maybe_build_chunks(transcript, diarization_config)

        try:
            _write_outputs(transcript, json_path, txt_path, srt_path)
        except OSError as exc:
            logger.exception("Write failed for %s", source_name)
            failed += 1
            file_results.append(PipelineFileResult(source_name, "error", f"Write failed: {exc}"))
            continue

        logger.info("  → JSON: %s", json_path)
        logger.info("  → TXT:  %s", txt_path)
        logger.info("  → SRT:  %s", srt_path)

        processed += 1
        transcript_paths.append(json_path)
        file_results.append(
            PipelineFileResult(
                file_name=source_name,
                status="success",
            )
        )

    logger.info("=== Summary ===")
    logger.info(
        "  transcribed=%d, diarized_only=%d, skipped=%d, failed=%d, total=%d",
        processed,
        diarized_only,
        skipped,
        failed,
        total,
    )
    if total_audio > 0 and total_time > 0:
        overall_rtf = total_time / total_audio
        logger.info(
            "  audio=%.1f min, wall=%.1f min, RTF=%.2fx",
            total_audio / 60,
            total_time / 60,
            overall_rtf,
        )
    logger.info("All done.")

    return PipelineBatchResult(
        total_files=total,
        processed=processed,
        skipped=skipped,
        diarized_only=diarized_only,
        failed=failed,
        total_audio_seconds=total_audio,
        total_time_seconds=total_time,
        file_results=file_results,
        transcript_paths=transcript_paths,
    )
