"""Run each selected benchmark once, retaining the same evidence for review and gating."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.benchmark_report import (
    candidate_for,
    comparison_for,
    failure_lines,
    report_files,
    selected_tracks,
    summary_header,
    summary_lines,
)
from scripts.verify_benchmark_report import verify_report
from transcription._file_io import atomic_text
from transcription.benchmark.results import BenchmarkResult, write_document
from transcription.benchmark_cli import (
    BENCHMARK_TRACKS,
    get_baselines_dir,
    get_benchmark_runner,
    load_baseline,
)


def _positive(value: str) -> int:
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("The sample limit must be positive")
    return count


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--track",
        choices=["all", *BENCHMARK_TRACKS],
        default="all",
        help="all runs ASR and incremental streaming on the same inputs",
    )
    parser.add_argument("--dataset", help="Default to the track's smoke or local dataset")
    parser.add_argument("--split", help="LibriSpeech defaults to test-clean")
    parser.add_argument("--limit", type=_positive, default=os.getenv("BENCHMARK_LIMIT") or None)
    parser.add_argument(
        "--output", type=Path, default=os.getenv("RESULTS_DIR") or "benchmark-results"
    )
    parser.add_argument("--verbose", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--gate",
        action="store_true",
        help="Require a comparable accuracy reference. With all, only ASR quality is gated.",
    )
    mode.add_argument(
        "--save", action="store_true", help="Promote this run to the baseline directory"
    )
    mode.add_argument(
        "--export", action="store_true", help="Stage candidate baselines in the report"
    )
    args = parser.parse_args(argv)
    if args.gate and args.track == "streaming":
        parser.error("Streaming latency is report-only. Use --gate --track all for the ASR gate.")
    return args


def _publish(stage: Path, output: Path, *, promote: bool) -> None:
    """Install complete files only. Restore the old set if a later replacement fails."""
    refs = get_baselines_dir()
    if (output / "baselines").resolve() == refs.resolve():
        raise ValueError("Choose a report directory separate from the reference directory")
    current = report_files(stage)
    previous = report_files(output)
    if previous and (
        Path("SUMMARY.md") not in previous
        or not (output / "SUMMARY.md")
        .read_text(encoding="utf-8")
        .startswith("## Benchmark Results\n")
    ):
        raise ValueError("Choose a separate directory for the benchmark report")
    for name in previous | current:
        if not (output / name).resolve().is_relative_to(output.resolve()):
            raise ValueError("Report files must stay in the output directory")
    changes: dict[Path, Path | None] = {output / name: None for name in previous - current}
    changes.update({output / name: stage / name for name in current})
    if promote:
        for name in current:
            if name.parts[0] == "baselines":
                changes[refs / name.relative_to("baselines")] = stage / name
    # Keep unrelated contents (notes, nested runs) intact. Avoid moving a directory
    # or following a link in place of a report file.
    for path in changes:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError("Expected a regular report file")
        path.parent.mkdir(parents=True, exist_ok=True)
    before = {path: path.read_text(encoding="utf-8") if path.exists() else None for path in changes}

    def replace(path: Path, contents: str | None) -> None:
        if contents is None:
            path.unlink()
        else:
            with atomic_text(path) as stream:
                stream.write(contents)

    applied: list[Path] = []
    try:
        for path, source in sorted(
            changes.items(), key=lambda item: (item[0].name == "SUMMARY.md", item[0])
        ):
            replace(path, source.read_text(encoding="utf-8") if source else None)
            applied.append(path)
    except BaseException:
        for path in reversed(applied):
            replace(path, before[path])
        raise


def _measure(args: argparse.Namespace, stage: Path) -> tuple[str, bool]:
    results: list[BenchmarkResult] = []
    summary = summary_header()
    failed = False
    for track in selected_tracks(args.track):
        dataset = args.dataset or BENCHMARK_TRACKS[track].default_dataset
        split = args.split or ("test-clean" if dataset == "librispeech" else "test")
        gate = args.gate and track != "streaming"
        try:
            if dataset not in BENCHMARK_TRACKS[track].supported_datasets:
                raise ValueError("Unsupported dataset")
            runner = get_benchmark_runner(track, dataset, split)
            result = runner.run(limit=args.limit, verbose=args.verbose)
        except Exception as exc:
            print(f"{track} evaluation failed ({type(exc).__name__}).", file=sys.stderr)
            summary.extend(failure_lines(track))
            if not args.gate or gate:
                failed = True
            continue

        # Report I/O is required even for tracks whose performance is informational.
        if (result.track, result.dataset) != (track, dataset):
            raise ValueError("Unexpected measurement selection")
        results.append(result)
        result.write(stage / f"{track}-results.json")
        baseline = load_baseline(track, dataset)
        write_document(
            stage / f"{track}-reference.json",
            {"baseline": baseline.to_dict() if baseline else None},
        )
        comparison = comparison_for(result, baseline, gate)
        if comparison is not None:
            write_document(stage / f"{track}-comparison.json", comparison.to_dict())
        summary.extend(summary_lines(result, comparison, gate))
        if gate and (not comparison or not comparison.overall_passed):
            failed = True
        if not args.gate and (not result.samples_evaluated or result.samples_failed):
            failed = True

    report = "\n".join(summary)
    (stage / "SUMMARY.md").write_text(report, encoding="utf-8")
    if not failed and (args.save or args.export):
        candidates = [candidate_for(result) for result in results]
        for candidate in candidates:
            write_document(
                stage / "baselines" / candidate.track / f"{candidate.dataset}.json",
                candidate.to_dict(),
            )
    return report, failed


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    try:
        args.output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output, prefix=".benchmark-") as directory:
            stage = Path(directory)
            report, failed = _measure(args, stage)
            if not failed:
                verify_report(
                    stage,
                    args.track,
                    gate=args.gate,
                    candidates=args.save or args.export,
                    quiet=True,
                )
            _publish(stage, args.output, promote=args.save and not failed)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Could not publish the benchmark report ({type(exc).__name__}).", file=sys.stderr)
        return 1
    print(report)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
