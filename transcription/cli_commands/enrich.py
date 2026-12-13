"""Options and configuration for the enrich command."""

from __future__ import annotations

import argparse
from pathlib import Path

from ..config import EnrichmentConfig


def build_enrich_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_enrich = subparsers.add_parser(
        "enrich",
        help="Enrich existing transcripts with audio-derived features (Stage 2).",
    )

    p_enrich.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="Project root.",
    )
    p_enrich.add_argument(
        "--file",
        dest="enrich_file",
        type=Path,
        metavar="JSON",
        help="Enrich one transcript in the project's whisper_json directory.",
    )
    p_enrich.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview input files, planned work and estimated audio duration without writing files or loading models.",
    )
    p_enrich.add_argument(
        "--config",
        type=Path,
        default=None,
        dest="enrich_config",
        help="Path to a JSON or YAML EnrichmentConfig file. CLI flags override file and environment.",
    )
    p_enrich.add_argument(
        "--cache",
        dest="use_cache",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Keep derived segment measurements on disk for reuse (default off). Use --no-skip-existing to revisit complete transcripts.",
    )
    p_enrich.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Concurrent audio reads and prosody calculations (1 to 32, default 1). Emotion inference stays serial.",
    )
    p_enrich.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse existing audio features and fill missing requested metadata (default: True).",
    )
    p_enrich.add_argument(
        "--progress",
        action="store_true",
        default=False,
        help="Show progress indicator during enrichment (file counter).",
    )
    p_enrich.add_argument(
        "--enable-prosody",
        dest="enable_prosody",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable prosody extraction (default: True).",
    )
    p_enrich.add_argument(
        "--enable-emotion",
        dest="enable_emotion",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable dimensional emotion extraction (default: True).",
    )
    p_enrich.add_argument(
        "--enable-categorical-emotion",
        dest="enable_categorical_emotion",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable categorical emotion (slower, default: False).",
    )
    p_enrich.add_argument(
        "--enable-turn-metadata",
        dest="enable_turn_metadata",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Populate turn metadata (questions, pauses, disfluency) (default: True).",
    )
    p_enrich.add_argument(
        "--enable-speaker-stats",
        dest="enable_speaker_stats",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compute per-speaker aggregates (default: True).",
    )
    p_enrich.add_argument(
        "--enable-semantics",
        dest="enable_semantic_annotator",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run keyword-based semantic annotation, writing to annotations.semantic (default: False).",
    )
    p_enrich.add_argument(
        "--enable-speaker-analytics",
        dest="enable_speaker_analytics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Convenience flag: overrides both --enable-turn-metadata and --enable-speaker-stats. "
        "Omit to control each feature individually.",
    )
    p_enrich.add_argument(
        "--device",
        default=None,
        choices=["auto", "cpu", "cuda"],
        help="Device for emotion model inference. 'auto' detects CUDA availability (default: cpu).",
    )
    p_enrich.add_argument(
        "--pause-threshold",
        type=float,
        default=None,
        help="Minimum pause duration (seconds) to split turns for same speaker. "
        "If not set, only speaker changes trigger turn splits. "
        "Example: --pause-threshold 2.0 splits turns on pauses >= 2 seconds.",
    )


def config_from_enrich_args(args: argparse.Namespace) -> EnrichmentConfig:
    """Apply explicit flags over file settings, environment and defaults."""
    # The combined flag takes precedence over either individual analytics setting.
    analytics = args.enable_speaker_analytics
    return EnrichmentConfig.from_sources(
        config_file=args.enrich_config,
        use_cache=args.use_cache,
        max_workers=args.max_workers,
        skip_existing=args.skip_existing,
        enable_prosody=args.enable_prosody,
        enable_emotion=args.enable_emotion,
        enable_categorical_emotion=args.enable_categorical_emotion,
        enable_semantic_annotator=args.enable_semantic_annotator,
        enable_turn_metadata=args.enable_turn_metadata if analytics is None else analytics,
        enable_speaker_stats=args.enable_speaker_stats if analytics is None else analytics,
        device=args.device,
        pause_threshold=getattr(args, "pause_threshold", None),
    )
