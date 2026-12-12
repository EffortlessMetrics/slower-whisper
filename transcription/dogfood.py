"""Exercise one recording through the installed transcription and reporting APIs."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from .api import transcribe_file
from .audio_io import sanitize_filename
from .config import TranscriptionConfig
from .device import format_preflight_banner, resolve_device
from .dogfood_utils import (
    compute_diarization_stats,
    get_model_cache_status,
    print_cache_status,
    print_diarization_stats,
    save_dogfood_results,
)
from .exceptions import SlowerWhisperError
from .samples import SAMPLE_DATASETS, copy_sample_to_project, generate_synthetic_tones


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="slower-whisper-dogfood",
        description="Exercise one recording and report the observed speaker labels.",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample", choices=["synthetic", "mini-diarization"])
    mode.add_argument("--file", type=Path, help="Use one local file, including outside the project")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root")
    parser.add_argument("--model", default="tiny", help="Whisper model (default: tiny)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--diarization",
        action=argparse.BooleanOptionalAction,
        help="Request speaker labels (on for recordings, off for synthetic tones)",
    )
    parser.add_argument(
        "--skip-transcribe",
        action="store_true",
        help="Read the existing project JSON without preparing or transcribing audio",
    )
    provider = parser.add_mutually_exclusive_group()
    provider.add_argument(
        "--with-llm",
        action="store_true",
        help="Send transcript text to Anthropic for optional analysis. Charges may apply.",
    )
    provider.add_argument("--skip-llm", action="store_true", help="Keep analysis local (default)")
    parser.add_argument("--save-results", type=Path, help="Write a separate JSON report")
    return parser


def _source_path(args: argparse.Namespace) -> Path:
    if args.file is not None:
        return Path(args.file)
    raw = args.root / "raw_audio"
    if args.sample == "synthetic":
        print("Synthetic checks use alternating test tones with no speech.")
        return Path(raw / "synthetic_2speaker.wav")
    dataset = SAMPLE_DATASETS["mini_diarization"]
    return Path(raw / f"{dataset.name}_{Path(dataset.test_files[0]).name}")


def _prepare(args: argparse.Namespace, source: Path) -> Path:
    if not source.exists():
        if args.sample == "synthetic":
            generate_synthetic_tones(source, 2)
        elif args.sample == "mini-diarization":
            source = copy_sample_to_project("mini_diarization", source.parent, overwrite=False)[0]
    if not source.is_file():
        raise FileNotFoundError(f"Expected an audio file at {source}")
    return source


def _same_recording(source: Path, destination: Path) -> bool:
    if source.samefile(destination):
        return True
    if source.stat().st_size != destination.stat().st_size:
        return False
    # Compare bytes even when both copies have identical modification times.
    with source.open("rb") as incoming, destination.open("rb") as prior:
        while block := incoming.read(1024 * 1024):
            if block != prior.read(len(block)):
                return False
        return not prior.read(1)


def _targets(root: Path, source: Path, reuse: bool, report: Path | None) -> Path:
    stem, suffix = sanitize_filename(source.stem, source.suffix)
    target = root / "whisper_json" / f"{stem}.json"
    original = root / "whisper_json" / f"{source.stem}.json"
    destination = root / "raw_audio" / f"{stem}{suffix}"
    if not reuse and source.is_file() and destination.exists():
        if not _same_recording(source, destination):
            raise ValueError(f"Different recording at {destination}. Choose another --root.")
    if report is not None:
        protected = (
            source,
            destination,
            root / "input_audio" / f"{stem}.wav",
            root / "transcripts" / f"{stem}.txt",
            root / "transcripts" / f"{stem}.srt",
            target,
            original,
        )
        if report.resolve() in {path.resolve() for path in protected}:
            raise ValueError("Choose a separate report path outside the input and transcript files")
    # Older batches may only have a JSON file with the original stem.
    if reuse and not target.is_file() and original.exists():
        return original
    return target


def _transcribe(args: argparse.Namespace, source: Path) -> bool:
    speakers = args.diarization
    if speakers is None:
        speakers = args.sample != "synthetic"
    resolved = resolve_device(args.device)
    print(format_preflight_banner(resolved, args.model), file=sys.stderr)
    count = 2 if speakers and args.sample == "mini-diarization" else None
    config = TranscriptionConfig(
        model=args.model,
        device=resolved.device,
        compute_type=resolved.compute_type,
        enable_diarization=speakers,
        min_speakers=count,
        max_speakers=count,
    )
    transcribe_file(source, root=args.root, config=config)
    return bool(speakers)


def _summarize(target: Path) -> str:
    helper = Path(__file__).with_name("cli_commands") / "summarize_with_diarization.py"
    result = subprocess.run(
        [sys.executable, str(helper), "--", str(target)],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    return result.stdout


def _run(args: argparse.Namespace) -> int:
    source = _source_path(args)
    target = _targets(args.root, source, args.skip_transcribe, args.save_results)
    if args.with_llm and not os.getenv("ANTHROPIC_API_KEY"):
        raise ValueError("--with-llm requires ANTHROPIC_API_KEY")
    requested = False
    if args.skip_transcribe:
        print(f"Reading existing transcript {target}")
    else:
        source = _prepare(args, source)
        print(f"Transcribing {source}")
        requested = _transcribe(args, source)

    stats = compute_diarization_stats(target)
    print_diarization_stats(stats)
    cache = get_model_cache_status()
    print_cache_status(cache)
    complete = not requested or stats["diarization_status"] == "ok"
    if not complete:
        print(
            "Requested speaker labeling did not complete. Check the diarization extra, "
            "model access and HF_TOKEN. Use --no-diarization for a transcription check.",
            file=sys.stderr,
        )

    summary = None
    if args.with_llm:
        print("Sending the rendered transcript to Anthropic for analysis.")
        summary = _summarize(target)
        print(summary)

    if args.save_results:
        save_dogfood_results(args.save_results, args.sample or "custom", stats, cache, summary)
    print(f"Transcript: {target}")
    return 0 if complete else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested check. Only an explicit --with-llm permits a provider call."""
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip() or "provider unavailable"
        print(f"Analysis failed: {detail}", file=sys.stderr)
    except subprocess.TimeoutExpired:
        print("Analysis timed out", file=sys.stderr)
    except (OSError, ValueError, RuntimeError, SlowerWhisperError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
    return 1
