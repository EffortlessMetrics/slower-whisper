"""Options and configuration for the transcribe command."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..config import TranscriptionConfig


def build_transcribe_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_trans = subparsers.add_parser(
        "transcribe",
        help="Transcribe audio under a project root (Stage 1).",
    )

    p_trans.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Project root (contains raw_audio/, input_audio/, whisper_json/, transcripts/).",
    )
    p_trans.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview input files, planned work and estimated audio duration without writing files or loading models.",
    )
    p_trans.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a JSON or YAML TranscriptionConfig file. CLI flags override file and environment.",
    )
    p_trans.add_argument(
        "--model",
        default=None,
        help="Whisper model name (default: large-v3).",
    )
    p_trans.add_argument(
        "--device",
        default=None,
        choices=["auto", "cuda", "cpu"],
        help="Device for ASR (Whisper) inference. 'auto' detects CUDA availability (default: auto).",
    )
    p_trans.add_argument(
        "--compute-type",
        default=None,
        help="faster-whisper compute type: float16, float32, int8, int8_float16, etc. "
        "(default: auto-selected based on device).",
    )
    p_trans.add_argument(
        "--language",
        default=None,
        help="Force language (e.g. en). Leave empty for auto-detect.",
    )
    p_trans.add_argument(
        "--task",
        default=None,
        choices=["transcribe", "translate"],
        help="Whisper task (default: transcribe).",
    )
    p_trans.add_argument(
        "--vad-min-silence-ms",
        type=int,
        default=None,
        help="Minimum silence duration in ms to split segments (default: 500).",
    )
    p_trans.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="Beam size for decoding (default: 5).",
    )
    p_trans.add_argument(
        "--word-timestamps",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Extract word-level timestamps (v1.8+, default: False).",
    )
    # Skip existing transcripts flag - aliased for consistency with enrich command
    skip_existing_group = p_trans.add_mutually_exclusive_group()
    skip_existing_group.add_argument(
        "--skip-existing-json",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="skip_existing_json",
        help="Skip files with existing JSON in whisper_json/ (default: True).",
    )
    skip_existing_group.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="skip_existing_json",
        help="Alias for --skip-existing-json (for consistency with enrich command).",
    )
    p_trans.add_argument(
        "--progress",
        action="store_true",
        default=False,
        help="Show progress indicator during transcription (file counter).",
    )
    p_trans.add_argument(
        "--enable-chunking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Emit turn-aware chunks for RAG/export (default: False).",
    )
    p_trans.add_argument(
        "--chunk-target-duration-s",
        type=float,
        default=None,
        help="Soft target chunk duration in seconds (default: 30).",
    )
    p_trans.add_argument(
        "--chunk-max-duration-s",
        type=float,
        default=None,
        help="Hard max chunk duration in seconds (default: 45).",
    )
    p_trans.add_argument(
        "--chunk-target-tokens",
        type=int,
        default=None,
        help="Approximate max tokens per chunk before splitting (default: 400).",
    )
    p_trans.add_argument(
        "--chunk-pause-split-threshold-s",
        type=float,
        default=None,
        help="Split on pauses >= this length when near target size (default: 1.5).",
    )
    p_trans.add_argument(
        "--enable-diarization",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable speaker diarization (experimental, default: False). See docs/SPEAKER_DIARIZATION.md for setup.",
    )
    p_trans.add_argument(
        "--diarization-device",
        choices=["auto", "cuda", "cpu"],
        default=None,
        help="Device for diarization. 'auto' selects cuda if available, else cpu (default: auto).",
    )
    p_trans.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum number of speakers expected (diarization hint, optional).",
    )
    p_trans.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum number of speakers expected (diarization hint, optional).",
    )
    p_trans.add_argument(
        "--overlap-threshold",
        type=float,
        default=None,
        help="Minimum overlap ratio (0.0-1.0) required to assign a speaker to a segment (default: 0.3).",
    )
    p_trans.add_argument(
        "--telemetry",
        action="store_true",
        default=False,
        help="Include timing telemetry in output summary.",
    )


def config_from_transcribe_args(args: argparse.Namespace) -> TranscriptionConfig:
    """Apply explicit flags over file settings, environment and defaults."""
    return TranscriptionConfig.from_sources(
        config_file=args.config,
        # Core ASR settings
        model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=args.language,
        task=args.task,
        vad_min_silence_ms=args.vad_min_silence_ms,
        beam_size=args.beam_size,
        skip_existing_json=args.skip_existing_json,
        # Word-level alignment (v1.8+)
        word_timestamps=getattr(args, "word_timestamps", None),
        # Chunking settings (with getattr for backward compatibility)
        enable_chunking=getattr(args, "enable_chunking", None),
        chunk_target_duration_s=getattr(args, "chunk_target_duration_s", None),
        chunk_max_duration_s=getattr(args, "chunk_max_duration_s", None),
        chunk_target_tokens=getattr(args, "chunk_target_tokens", None),
        chunk_pause_split_threshold_s=getattr(args, "chunk_pause_split_threshold_s", None),
        # Diarization settings (with getattr for backward compatibility)
        enable_diarization=getattr(args, "enable_diarization", None),
        diarization_device=getattr(args, "diarization_device", None),
        min_speakers=getattr(args, "min_speakers", None),
        max_speakers=getattr(args, "max_speakers", None),
        overlap_threshold=getattr(args, "overlap_threshold", None),
    )
