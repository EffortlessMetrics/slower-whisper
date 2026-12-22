"""
Unified CLI for slower-whisper.

File processing, transcript analysis, benchmarks and project maintenance.
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

from . import __version__
from . import api as api_module
from ._file_io import require_distinct_output
from .benchmark_cli import build_benchmark_parser, handle_benchmark_command
from .cli_commands.cache import CACHE_NAMES as CACHE_NAMES
from .cli_commands.cache import build_cache_parser, handle_cache_command
from .cli_commands.enrich import build_enrich_parser, config_from_enrich_args
from .cli_commands.outcomes import build_outcomes_parser, handle_outcomes_command
from .cli_commands.samples import build_samples_parser, handle_samples_command
from .cli_commands.shared import (
    CommandParser,
    default_export_path,
    format_size,
    get_cache_size,
    setup_progress_logging,
)
from .cli_commands.speakers import build_speakers_parser, handle_speakers_command
from .cli_commands.transcribe import build_transcribe_parser, config_from_transcribe_args
from .color_utils import Colors
from .config import (
    EnrichmentConfig,
    Paths,
    TranscriptionConfig,
)
from .device import DeviceChoice, format_preflight_banner, resolve_device
from .exceptions import (
    ConfigurationError,
    EnrichmentError,
    SlowerWhisperError,
)
from .exporters import SUPPORTED_EXPORT_FORMATS, export_transcript
from .integrations.cli import build_integrations_parser, handle_integrations_command
from .models import Transcript
from .privacy import build_privacy_parser, handle_privacy_command
from .store.cli import build_store_parser, handle_store_command
from .validation import DEFAULT_SCHEMA_PATH, validate_transcript_json

logger = logging.getLogger(__name__)


# Expose API functions for compatibility with tests/patching while delegating to api module
def transcribe_directory(*args, **kwargs) -> list[Transcript]:
    return api_module.transcribe_directory(*args, **kwargs)


def enrich_directory(*args, **kwargs) -> list[Transcript]:
    return api_module.enrich_directory(*args, **kwargs)


def _setup_progress_logging(show_progress: bool) -> None:
    """
    Configure logging to show/hide progress messages based on --progress flag.

    When show_progress=True, sets root logger to INFO to show file counters.
    When show_progress=False, sets to WARNING to hide progress messages.

    Args:
        show_progress: Whether to show progress indicators (file counters).
    """
    setup_progress_logging(show_progress)


def build_parser() -> CommandParser:
    """Build the argument parser with subcommands."""
    parser = CommandParser(
        prog="slower-whisper",
        description="Local transcription and audio enrichment pipeline.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True, parser_class=argparse.ArgumentParser
    )

    build_transcribe_parser(subparsers)
    build_enrich_parser(subparsers)
    build_cache_parser(subparsers)
    build_samples_parser(subparsers)
    _build_export_parser(subparsers)
    _build_validate_parser(subparsers)
    build_benchmark_parser(subparsers)
    build_store_parser(subparsers)
    build_outcomes_parser(subparsers)
    _build_doctor_parser(subparsers)
    build_privacy_parser(subparsers)
    build_speakers_parser(subparsers)
    build_integrations_parser(subparsers)
    parser.commands = tuple(subparsers.choices)
    return parser


def _build_export_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_export = subparsers.add_parser(
        "export",
        help="Export a transcript JSON into CSV/HTML/VTT/TextGrid.",
    )
    p_export.add_argument(
        "transcript",
        type=Path,
        help="Path to transcript JSON.",
    )
    p_export.add_argument(
        "--format",
        choices=sorted(SUPPORTED_EXPORT_FORMATS),
        required=True,
        help="Target export format.",
    )
    p_export.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output path (default: derive from transcript name).",
    )
    p_export.add_argument(
        "--unit",
        choices=["segments", "turns"],
        default="segments",
        help="Row unit to export (default: segments).",
    )


def _build_validate_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_validate = subparsers.add_parser(
        "validate",
        help="Validate transcript JSON against the v2 schema.",
    )
    p_validate.add_argument(
        "transcripts",
        nargs="+",
        type=Path,
        help="Transcript JSON files to validate.",
    )
    p_validate.add_argument(
        "--schema",
        type=Path,
        default=None,
        help=f"Override schema path (default: {DEFAULT_SCHEMA_PATH})",
    )


def _build_doctor_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_doctor = subparsers.add_parser(
        "doctor",
        help="Run system diagnostics and check environment.",
    )
    p_doctor.add_argument(
        "--json",
        action="store_true",
        help="Output diagnostics as JSON (machine-readable).",
    )


def _config_from_transcribe_args(args: argparse.Namespace) -> TranscriptionConfig:
    return config_from_transcribe_args(args)


def _config_from_enrich_args(args: argparse.Namespace) -> EnrichmentConfig:
    return config_from_enrich_args(args)


def _get_cache_size(path: Path) -> int:
    """Get total size of directory in bytes."""
    return get_cache_size(path)


def _format_size(bytes_size: int) -> str:
    """Format bytes as human-readable string."""
    return format_size(bytes_size)


def _handle_cache_command(args: argparse.Namespace) -> int:
    """Delegate to the cache command and retain the existing CLI entry point."""
    return handle_cache_command(args)


def _handle_samples_command(args: argparse.Namespace) -> int:
    """Dispatch to the sample commands while retaining the existing entry point."""
    return handle_samples_command(args)


def _default_export_path(input_path: Path, fmt: str) -> Path:
    """Derive default export path from input path and format."""
    return default_export_path(input_path, fmt)


def _handle_export_command(args: argparse.Namespace) -> int:
    output_path = args.output or _default_export_path(args.transcript, args.format)
    try:
        require_distinct_output(args.transcript, output_path)
        transcript = api_module.load_transcript(args.transcript)
        export_transcript(transcript, args.format, output_path, unit=args.unit)
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Could not export transcript: {exc}") from exc
    print(f"[done] Wrote {args.format} to {output_path}")
    return 0


def _handle_transcribe_command(args: argparse.Namespace) -> int:
    """Handle transcribe command and return exit code (0=success, 1=partial failure)."""
    try:
        cfg = _config_from_transcribe_args(args)
    except (OSError, ValueError) as e:
        raise ConfigurationError(f"Invalid transcription configuration: {e}") from e

    if args.dry_run:
        from .cli_commands.preview import preview

        return preview(Path(args.root), cfg)

    # Configure progress logging based on --progress flag
    _setup_progress_logging(args.progress)

    # Only an absent device selection defaults to CLI auto-detection.
    requested_device: DeviceChoice = "auto"
    if "device" in cfg._source_fields and cfg.device in ("cpu", "cuda"):
        requested_device = cast(DeviceChoice, cfg.device)
    resolved = resolve_device(requested_device, allow_fallback=True)

    precision = cfg.compute_type if "compute_type" in cfg._source_fields else None
    if (
        resolved.device == "cpu"
        and precision in ("float16", "int8_float16")
        and args.compute_type is None
    ):
        # Do not carry CUDA precision from a file or the environment onto
        # CPU. An explicit CLI precision remains the user's first attempt.
        print(f"[Device] Replacing configured {precision} with int8 on CPU", file=sys.stderr)
        precision = None
    if precision is not None:
        resolved.compute_type = precision
    cfg.device = resolved.device
    cfg.compute_type = resolved.compute_type

    # Print preflight banner to stderr (keeps stdout clean for structured output)
    banner = format_preflight_banner(resolved, cfg.model)
    print(f"\n{banner}\n", file=sys.stderr)

    # Warn before loading the optional diarization model
    if cfg.enable_diarization:
        print(
            "[INFO] Speaker diarization is EXPERIMENTAL and uses a gated model.\n"
            "Requires: uv sync --extra diarization\n"
            "Requires: HF_TOKEN environment variable (huggingface.co/settings/tokens)\n"
            "See docs/SPEAKER_DIARIZATION.md for details.\n",
            file=sys.stderr,
        )

    # Call internal pipeline to get result with failure count
    from .config import AppConfig, AsrConfig
    from .pipeline import run_pipeline

    root = Path(args.root)
    paths = Paths(root=root)
    asr_cfg = AsrConfig(
        model_name=cfg.model,
        device=cfg.device,
        compute_type=cfg.compute_type,
        vad_min_silence_ms=cfg.vad_min_silence_ms,
        beam_size=cfg.beam_size,
        language=cfg.language,
        task=cfg.task,
        word_timestamps=cfg.word_timestamps,
    )
    app_cfg = AppConfig(
        paths=paths,
        asr=asr_cfg,
        skip_existing_json=cfg.skip_existing_json,
    )

    result = run_pipeline(app_cfg, diarization_config=cfg)

    # Display structured results
    print(f"\n{Colors.bold('=== Transcription Summary ===')}")
    print(f"Total files:      {result.total_files}")
    print(f"Processed:        {Colors.green(str(result.processed))}")
    print(f"Skipped:          {Colors.yellow(str(result.skipped))}")
    if result.diarized_only > 0:
        print(f"Diarized only:    {Colors.cyan(str(result.diarized_only))}")

    failed_color = Colors.red if result.failed > 0 else str
    print(f"Failed:           {failed_color(str(result.failed))}")

    # Show RTF if available
    if result.total_audio_seconds > 0 and result.total_time_seconds > 0:
        rtf = result.overall_rtf
        print(f"\n{Colors.bold('Performance:')}")
        print(f"  Audio duration: {result.total_audio_seconds / 60:.1f} min")
        print(f"  Wall time:      {result.total_time_seconds / 60:.1f} min")
        print(f"  RTF:            {Colors.bold(f'{rtf:.2f}x')}")

    # Show first 5 failures with error messages
    failures = [r for r in result.file_results if r.status == "error"]
    if failures:
        print(f"\n{Colors.red(f'Failures ({len(failures)}):')}")
        for fail in failures[:5]:
            error_msg = fail.error_message or "Unknown error"
            print(f"  - {Colors.bold(fail.file_name)}: {error_msg}")
        if len(failures) > 5:
            print(f"  ... and {len(failures) - 5} more")

    # Suggest next steps if any files were successfully processed
    if result.processed > 0 or result.skipped > 0 or result.diarized_only > 0:
        print(f"\n{Colors.bold('Next steps:')}")
        command = ["slower-whisper", "enrich"]
        if root != Path("."):
            command.extend(("--root", str(root.resolve())))
        print(f"  Run stage 2 enrichment:  {Colors.cyan(shlex.join(command))}")

    if result.failed > 0:
        return 1
    return 0


def _handle_enrich_command(args: argparse.Namespace) -> int:
    """Handle enrich command and return exit code (0=success, 1=partial failure)."""
    try:
        enrich_cfg = _config_from_enrich_args(args)
    except (OSError, ValueError) as e:
        raise ConfigurationError(f"Invalid enrichment configuration: {e}") from e

    if args.dry_run:
        from .cli_commands.preview import preview

        return preview(Path(args.root), enrich_cfg, enrich_file=args.enrich_file)

    # Resolve the emotion device only if a file needs a new audio pass.
    def prepare_emotion_device() -> None:
        if not (enrich_cfg.enable_emotion or enrich_cfg.enable_categorical_emotion):
            return
        if enrich_cfg.device not in (None, "auto"):
            return
        resolved = resolve_device("auto", backend="torch")
        enrich_cfg.device = resolved.device
        if resolved.is_fallback:
            print(
                f"[Device] {resolved.device.upper()} for enrichment "
                f"(reason: {resolved.fallback_reason})",
                file=sys.stderr,
            )

    # Configure progress logging based on --progress flag
    _setup_progress_logging(args.progress)

    from ._batch_plan import check_audio_result, enrichment_action, enrichment_inputs
    from .writers import load_transcript_from_json, write_json

    root = Path(args.root)
    paths = Paths(root=root)
    json_dir = paths.json_dir
    audio_dir = paths.norm_dir

    if args.enrich_file is None and not json_dir.exists():
        raise EnrichmentError(
            f"JSON directory does not exist: {json_dir}. "
            f"Run transcription first using transcribe command."
        )

    json_files = enrichment_inputs(paths, args.enrich_file)
    if not json_files:
        raise EnrichmentError(
            f"No JSON transcript files found in {json_dir}. "
            f"Run transcription first to generate transcript files."
        )

    total_files = len(json_files)
    enriched_count = 0
    skipped_count = 0
    failed_count = 0
    failures = []  # Track failures with details
    example: Path | None = None

    for idx, json_path in enumerate(json_files, start=1):
        logger.info("[%d/%d] %s", idx, total_files, json_path.name)
        try:
            stem = json_path.stem
            wav_path = audio_dir / f"{stem}.wav"

            transcript = load_transcript_from_json(json_path)
            action = enrichment_action(transcript, enrich_cfg)
            if action == "skip":
                skipped_count += 1
                if example is None:
                    example = json_path
                continue
            if action == "enrich":
                if not wav_path.is_file():
                    raise EnrichmentError(f"Audio file not found: {wav_path}")
                prepare_emotion_device()

            enriched = api_module.enrich_transcript(transcript, wav_path, enrich_cfg)
            if action == "enrich":
                check_audio_result(enriched)
            write_json(enriched, json_path)
            enriched_count += 1
            if example is None:
                example = json_path

        except Exception as e:
            error_msg = str(e)
            logger.warning(f"Enrichment failed for {json_path.name}: {e}", exc_info=True)
            failed_count += 1
            failures.append((json_path.name, error_msg))

    # Display structured results
    print(f"\n{Colors.bold('=== Enrichment Summary ===')}")
    print(f"Total files:      {total_files}")
    print(f"Enriched:         {Colors.green(str(enriched_count))}")
    if skipped_count > 0:
        print(f"Skipped:          {Colors.yellow(str(skipped_count))} (already enriched)")

    failed_color = Colors.red if failed_count > 0 else str
    print(f"Failed:           {failed_color(str(failed_count))}")

    # Show first 5 failures with error messages
    if failures:
        print(f"\n{Colors.red(f'Failures ({len(failures)}):')}")
        for file_name, error_msg in failures[:5]:
            print(f"  - {Colors.bold(file_name)}: {error_msg}")
        if len(failures) > 5:
            print(f"  ... and {len(failures) - 5} more")

    if example is not None:
        print(f"\n{Colors.bold('Next steps:')}")
        command = ["slower-whisper", "export", str(example.resolve()), "--format", "csv"]
        print(f"  Export transcripts:      {Colors.cyan(shlex.join(command))}")

    if failed_count > 0:
        return 1
    return 0


def _handle_validate_command(args: argparse.Namespace) -> int:
    schema_path = args.schema or DEFAULT_SCHEMA_PATH

    print(f"\n{Colors.bold('=== Transcript Validation ===')}")
    print(f"Schema: {schema_path}\n")

    passed_count = 0
    failed_count = 0

    for path in args.transcripts:
        try:
            is_valid, errors = validate_transcript_json(path, schema_path=schema_path)

            if is_valid:
                print(f"{Colors.green('[PASS]')} {path.name}")
                passed_count += 1
            else:
                print(f"{Colors.red('[FAIL]')} {path.name}")
                failed_count += 1
                for err in errors:
                    print(f"  - {err}")
        except Exception as e:
            print(f"{Colors.red('[ERR ]')} {path.name}: {e}")
            failed_count += 1

    print(f"\n{Colors.bold('Summary:')}")
    print(f"  Total:    {len(args.transcripts)}")
    print(f"  Passed:   {Colors.green(str(passed_count))}")

    failed_color = Colors.red if failed_count > 0 else str
    print(f"  Failed:   {failed_color(str(failed_count))}")

    if failed_count > 0:
        return 1
    return 0


def _handle_doctor_command(args: argparse.Namespace) -> int:
    """Handle doctor command: run system diagnostics."""
    import json

    from .telemetry import CheckStatus, format_doctor_report, run_doctor

    report = run_doctor()

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_doctor_report(report))

    # Exit code: 0 if all pass, 1 if any fail
    if report.overall_status == CheckStatus.FAIL:
        return 1
    return 0


def _command_handlers() -> dict[str, Callable[[argparse.Namespace], int]]:
    return {
        "transcribe": _handle_transcribe_command,
        "enrich": _handle_enrich_command,
        "cache": _handle_cache_command,
        "samples": _handle_samples_command,
        "export": _handle_export_command,
        "validate": _handle_validate_command,
        "benchmark": handle_benchmark_command,
        "store": handle_store_command,
        "outcomes": handle_outcomes_command,
        "doctor": _handle_doctor_command,
        "privacy": handle_privacy_command,
        "speakers": handle_speakers_command,
        "rag": handle_integrations_command,
        "webhook": handle_integrations_command,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """
    Main CLI entry point.

    Returns:
        0 on success, 1 on SlowerWhisperError or partial failures, 2 on unexpected error.
    """
    try:
        parser = build_parser()
        arguments = list(argv if argv is not None else sys.argv[1:])
        # Earlier benchmark examples put run options directly after the command.
        if (
            arguments[:1] == ["benchmark"]
            and len(arguments) > 1
            and (arguments[1].startswith("-") and arguments[1] not in {"--help", "-h"})
        ):
            arguments.insert(1, "run")
        args = parser.parse_command(arguments)

        handler = _command_handlers().get(args.command)
        if handler is None:
            parser.error(f"Unknown command: {args.command}")
        return handler(args)

    except SlowerWhisperError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    except Exception as e:
        print(f"Unexpected error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
