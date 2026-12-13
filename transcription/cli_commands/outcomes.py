"""CLI for local or explicitly requested model-based outcome extraction."""

from __future__ import annotations

import argparse
from pathlib import Path

from .._file_io import atomic_text, require_distinct_output
from ..exceptions import ConfigurationError
from ..outcomes import OutcomeProcessor, format_outcomes_json, format_outcomes_pretty


def build_outcomes_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    p_outcomes = subparsers.add_parser(
        "outcomes",
        help="Extract decisions, action items, risks from transcripts.",
    )

    outcomes_subparsers = p_outcomes.add_subparsers(dest="outcomes_action", required=True)

    # outcomes extract
    p_outcomes_extract = outcomes_subparsers.add_parser(
        "extract",
        help="Extract outcomes from a transcript JSON file.",
    )
    p_outcomes_extract.add_argument(
        "transcript",
        type=Path,
        help="Path to transcript JSON file.",
    )
    p_outcomes_extract.add_argument(
        "--backend",
        choices=["baseline", "llm"],
        default="baseline",
        help="Extraction backend (default: baseline).",
    )
    p_outcomes_extract.add_argument(
        "--provider",
        choices=["openai", "anthropic", "local-llm"],
        default=None,
        help="LLM for extraction. Cloud providers receive transcript text (default: openai).",
    )
    p_outcomes_extract.add_argument(
        "--model",
        default=None,
        help="Model to use for LLM backend (e.g., gpt-4o, claude-sonnet-4-20250514).",
    )
    p_outcomes_extract.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Disable deduplication of similar outcomes.",
    )
    p_outcomes_extract.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output JSON file path (default: print to stdout).",
    )
    p_outcomes_extract.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON (default if --output specified).",
    )

    # outcomes list
    p_outcomes_list = outcomes_subparsers.add_parser(
        "list",
        help="Pretty print outcomes from a transcript JSON file.",
    )
    p_outcomes_list.add_argument(
        "transcript",
        type=Path,
        help="Path to transcript JSON file.",
    )
    p_outcomes_list.add_argument(
        "--type",
        choices=["decision", "action_item", "risk", "commitment", "question", "all"],
        default="all",
        help="Filter by outcome type (default: all).",
    )
    p_outcomes_list.add_argument(
        "--backend",
        choices=["baseline"],
        default="baseline",
        help="List uses local rules. Use extract for an LLM request.",
    )


def _processor(args: argparse.Namespace) -> OutcomeProcessor:
    if args.backend == "baseline":
        if args.provider is not None or args.model is not None:
            raise ConfigurationError("Use --backend llm with --model or --provider.")
        return OutcomeProcessor(deduplicate=not args.no_dedupe)

    from ..semantic_adapter import create_adapter

    provider = args.provider or "openai"
    options = {"model": args.model} if args.model else {}
    try:
        adapter = create_adapter(provider, **options)
    except Exception as exc:
        extra = "semantic-local" if provider == "local-llm" else f"semantic-{provider}"
        raise ConfigurationError(
            f"Could not initialize {provider}. Check [{extra}] and the provider settings."
        ) from exc
    return OutcomeProcessor(backend="llm", adapter=adapter, deduplicate=not args.no_dedupe)


def handle_outcomes_command(args: argparse.Namespace) -> int:
    """Load the transcript once and publish only a complete extraction."""
    from ..writers import load_transcript_from_json

    try:
        output = getattr(args, "output", None)
        if output is not None:
            require_distinct_output(args.transcript, output)
            if output.is_dir():
                raise ConfigurationError("Choose a file for the outcome report.")
        transcript = load_transcript_from_json(args.transcript)
        if args.outcomes_action == "list":
            result = OutcomeProcessor().extract(transcript)
            if args.type != "all":
                result.outcomes = [o for o in result.outcomes if o.outcome_type == args.type]
            print(format_outcomes_pretty(result))
            return 0

        result = _processor(args).extract(transcript)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            with atomic_text(output) as stream:
                stream.write(format_outcomes_json(result))
            print(f"[done] Wrote {len(result.outcomes)} outcomes to {output}")
        elif args.json:
            print(format_outcomes_json(result))
        else:
            print(format_outcomes_pretty(result))
        return 0
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Could not process outcomes: {exc}") from exc
