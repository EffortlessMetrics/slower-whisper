"""
Transcription orchestration extracted from transcription.api.

These are the real implementations. ``transcription.api`` stays as a thin
facade so tests and downstream users can continue patching its helpers.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .config import AsrConfig, Paths, TranscriptionConfig, validate_diarization_settings
from .exceptions import TranscriptionError
from .meta_utils import build_generation_metadata
from .models import Transcript
from .writers import load_transcript_from_json

if TYPE_CHECKING:
    from .asr_engine import TranscriptionEngine

logger = logging.getLogger(__name__)

GetWavDurationFn = Callable[[Path], float]
MaybeRunDiarizationFn = Callable[[Transcript, Path, TranscriptionConfig], Transcript]
MaybeBuildChunksFn = Callable[[Transcript, TranscriptionConfig], Transcript]


def _asr_config(config: TranscriptionConfig) -> AsrConfig:
    """Use identical decoding controls for directory, file and byte inputs."""
    return AsrConfig(
        model_name=config.model,
        device=config.device,
        compute_type=config.compute_type,
        vad_min_silence_ms=config.vad_min_silence_ms,
        beam_size=config.beam_size,
        language=config.language,
        task=config.task,
        word_timestamps=config.word_timestamps,
    )


def _transcribe_directory_impl(
    root: str | Path,
    config: TranscriptionConfig,
) -> list[Transcript]:
    from .config import AppConfig
    from .pipeline import run_pipeline

    root = Path(root)
    validate_diarization_settings(
        config.min_speakers,
        config.max_speakers,
        config.overlap_threshold,
    )

    paths = Paths(root=root)
    asr_cfg = _asr_config(config)
    app_cfg = AppConfig(
        paths=paths,
        asr=asr_cfg,
        skip_existing_json=config.skip_existing_json,
    )

    result = run_pipeline(app_cfg, diarization_config=config)
    logger.info(
        "Pipeline completed: %d processed, %d skipped, %d failed",
        result.processed,
        result.skipped,
        result.failed,
    )

    json_dir = paths.json_dir
    json_files = getattr(result, "transcript_paths", None)
    if not isinstance(json_files, list):
        # Legacy runners did not report their committed outputs.
        json_files = sorted(json_dir.glob("*.json"))
    if not json_files:
        raise TranscriptionError(
            f"No transcripts found for this run in {json_dir}. "
            f"Ensure audio files exist in {paths.raw_dir} and transcription completed successfully."
        )

    transcripts: list[Transcript] = []
    for json_path in json_files:
        try:
            transcript = load_transcript_from_json(json_path)
            transcripts.append(transcript)
        except Exception as exc:
            raise TranscriptionError(
                f"Failed to load transcript from {json_path.name}: {exc}. "
                "The JSON file may be corrupted or have an invalid schema."
            ) from exc

    return transcripts


def _transcribe_file_impl(
    audio_path: str | Path,
    root: str | Path,
    config: TranscriptionConfig,
    *,
    get_wav_duration_seconds: GetWavDurationFn,
    maybe_run_diarization: MaybeRunDiarizationFn,
    maybe_build_chunks: MaybeBuildChunksFn,
    engine: TranscriptionEngine | None = None,
) -> Transcript:
    from .audio_io import ensure_dirs, ensure_within_dir, normalize_all, sanitize_filename

    audio_path = Path(audio_path)
    root = Path(root)

    validate_diarization_settings(
        config.min_speakers,
        config.max_speakers,
        config.overlap_threshold,
    )

    if not audio_path.exists():
        raise TranscriptionError(
            f"Audio file not found: {audio_path}. "
            "Please verify the file path and ensure the file exists."
        )
    if not audio_path.is_file():
        raise TranscriptionError(
            f"Audio path is not a file: {audio_path}. "
            "Provide a path to an audio file instead of a directory."
        )

    asr_cfg = _asr_config(config)

    paths = Paths(root=root)
    ensure_dirs(paths)

    safe_stem, safe_suffix = sanitize_filename(audio_path.stem, audio_path.suffix)
    raw_dest = paths.raw_dir / f"{safe_stem}{safe_suffix}"

    stem = raw_dest.stem
    norm_wav = paths.norm_dir / f"{stem}.wav"
    try:
        ensure_within_dir(raw_dest, paths.raw_dir)
        ensure_within_dir(norm_wav, paths.norm_dir)
    except ValueError as exc:
        raise TranscriptionError(str(exc)) from exc

    from . import writers
    from ._file_io import publish_staged

    # Normalize just this request. A different source can have the same name
    # and an older mtime, so a project-wide freshness check is insufficient.
    with tempfile.TemporaryDirectory(prefix=".normalize-", dir=root) as folder:
        stage = Paths(root=Path(folder))
        ensure_dirs(stage)
        staged_raw = stage.raw_dir / raw_dest.name
        staged_wav = stage.norm_dir / norm_wav.name
        shutil.copy2(audio_path, staged_raw)
        normalize_all(stage)
        if not staged_wav.is_file():
            raise TranscriptionError(
                f"Audio normalization failed: {norm_wav.name} not produced. "
                "Ensure ffmpeg is installed and the input audio format is supported."
            )
        transcript = _transcribe_normalized(
            staged_wav,
            source_name=raw_dest.name,
            root=root,
            config=config,
            asr_cfg=asr_cfg,
            engine=engine,
            get_wav_duration_seconds=get_wav_duration_seconds,
            maybe_run_diarization=maybe_run_diarization,
            maybe_build_chunks=maybe_build_chunks,
        )

        # Stage conversion, inference and serialization before replacing a user's
        # previous files. JSON goes last because its existence controls resume.
        txt = stage.transcripts_dir / f"{stem}.txt"
        srt = stage.transcripts_dir / f"{stem}.srt"
        data = stage.json_dir / f"{stem}.json"
        writers.write_txt(transcript, txt)
        writers.write_srt(transcript, srt)
        writers.write_json(transcript, data)
        if audio_path.resolve() != raw_dest.resolve():
            publish_staged(staged_raw, raw_dest)
        publish_staged(staged_wav, norm_wav)
        publish_staged(txt, paths.transcripts_dir / txt.name)
        publish_staged(srt, paths.transcripts_dir / srt.name)
        publish_staged(data, paths.json_dir / data.name)

    return transcript


def _transcribe_normalized(
    norm_wav: Path,
    *,
    source_name: str,
    root: str | Path,
    config: TranscriptionConfig,
    asr_cfg: AsrConfig,
    engine: TranscriptionEngine | None,
    get_wav_duration_seconds: GetWavDurationFn,
    maybe_run_diarization: MaybeRunDiarizationFn,
    maybe_build_chunks: MaybeBuildChunksFn,
) -> Transcript:
    """Run normalized file ASR and produce canonical metadata before any output is serialized."""
    duration_sec = get_wav_duration_seconds(norm_wav)

    owns_engine = engine is None
    if engine is None:
        from .asr_engine import TranscriptionEngine

        engine = TranscriptionEngine(asr_cfg)

    engine_cfg = getattr(engine, "cfg", None)
    engine_device = getattr(engine_cfg, "device", None) if engine_cfg else None
    engine_compute_type = getattr(engine_cfg, "compute_type", None) if engine_cfg else None

    try:
        transcript = engine.transcribe_file(norm_wav)
    finally:
        if owns_engine:
            close = getattr(engine, "close", None)
            if callable(close):
                try:
                    close()
                except Exception as cleanup_exc:
                    logger.debug(
                        "Failed to close file transcription engine: %s",
                        cleanup_exc,
                    )

    transcript.file_name = source_name
    transcript = maybe_run_diarization(
        transcript,
        norm_wav,
        config,
    )
    transcript = maybe_build_chunks(transcript, config)

    from . import __version__

    transcript.meta = build_generation_metadata(
        transcript,
        duration_sec=duration_sec,
        model_name=config.model,
        config_device=config.device,
        config_compute_type=config.compute_type,
        beam_size=config.beam_size,
        vad_min_silence_ms=config.vad_min_silence_ms,
        language_hint=config.language,
        task=config.task,
        pipeline_version=__version__,
        root=root,
        runtime_device_candidates=(engine_device,),
        runtime_compute_candidates=(engine_compute_type,),
    )

    return transcript


def _transcribe_bytes_impl(
    audio_data: bytes,
    config: TranscriptionConfig,
    format: str = "wav",
    *,
    get_wav_duration_seconds: GetWavDurationFn,
    maybe_run_diarization: MaybeRunDiarizationFn,
    maybe_build_chunks: MaybeBuildChunksFn,
) -> Transcript:
    import re

    from .audio_io import normalize_single

    if not audio_data:
        raise TranscriptionError(
            "Audio data is empty. Provide non-empty audio bytes for transcription."
        )

    format_lower = format.lower().lstrip(".")
    if not re.fullmatch(r"[a-z0-9][a-z0-9+.-]{0,15}", format_lower):
        raise TranscriptionError(
            f"Invalid audio format hint: '{format}'. "
            "Format must be a simple extension like 'wav', 'mp3', or 'flac'."
        )

    validate_diarization_settings(
        config.min_speakers,
        config.max_speakers,
        config.overlap_threshold,
    )

    asr_cfg = _asr_config(config)

    with tempfile.TemporaryDirectory(prefix="slower-whisper-") as folder:
        source = Path(folder) / f"source.{format_lower}"
        normalized = Path(folder) / "normalized.wav"
        source.write_bytes(audio_data)
        try:
            normalize_single(source, normalized)
        except Exception as exc:
            raise TranscriptionError(
                f"Failed to normalize audio: {exc}. "
                f"Ensure ffmpeg is installed and the audio data is valid {format_lower.upper()} format."
            ) from exc
        if not normalized.is_file():
            raise TranscriptionError(
                "Audio normalization failed: normalized file not created. "
                "Ensure ffmpeg is installed and the audio data is valid."
            )

        return _transcribe_normalized(
            normalized,
            source_name=f"<bytes:{format_lower}>",
            root="<in-memory>",
            config=config,
            asr_cfg=asr_cfg,
            engine=None,
            get_wav_duration_seconds=get_wav_duration_seconds,
            maybe_run_diarization=maybe_run_diarization,
            maybe_build_chunks=maybe_build_chunks,
        )
