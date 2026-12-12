"""Run each selected benchmark once, retaining the same evidence for review and gating."""

from __future__ import annotations

import argparse
import logging
import math
import os
from pathlib import Path

from transcription.benchmark.results import write_document
from transcription.benchmark_cli import (
    BENCHMARK_TRACKS,
    BaselineComparison,
    BenchmarkResult,
    compare_with_baseline,
    create_baseline_from_result,
    get_benchmark_runner,
    load_baseline,
    save_baseline,
)

ACCURACY_LIMITS = {"wer": 0.10, "cer": 0.05}
PERFORMANCE_TRACKS = ("asr", "streaming")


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
    parser.add_argument("--limit", type=_positive, default=os.getenv("BENCHMARK_LIMIT"))
    parser.add_argument(
        "--output", type=Path, default=os.getenv("RESULTS_DIR", "benchmark-results")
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


def comparison_for(result: BenchmarkResult, gate: bool) -> BaselineComparison | None:
    baseline = load_baseline(result.track, result.dataset)
    if baseline is None:
        return None
    required = None
    if result.track == "asr" and result.dataset == "smoke":
        # CI thresholds apply to quality only, even if a baseline includes timing.
        required = frozenset(ACCURACY_LIMITS)
        for name, limit in ACCURACY_LIMITS.items():
            if name in baseline.metrics:
                baseline.metrics[name].threshold = limit
    return compare_with_baseline(
        result, baseline, mode="gate" if gate else "report", metric_names=required
    )


def summary_lines(
    result: BenchmarkResult, comparison: BaselineComparison | None, gate: bool
) -> list[str]:
    receipt = result.receipt
    assert receipt is not None
    lines = [
        f"### {result.track} / {result.dataset}",
        "",
        f"{result.samples_evaluated} evaluated, {result.samples_failed} failed. "
        f"Evidence `{receipt.evidence}`, measurement `{receipt.measurement}`.",
        f"Run `{receipt.run_id}`, config `{receipt.config_hash}`.",
    ]
    if receipt.model:
        lines.append(
            f"Model `{receipt.model}` on `{receipt.device}` with `{receipt.compute_type}`."
        )
    lines.extend(
        [
            "",
            "| Metric | Value | Unit | Baseline | Regression | Limit |",
            "| --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    refs = {row.metric_name: row for row in comparison.results} if comparison else {}
    for metric in result.metrics:
        ref = refs.get(metric.name)
        value = (
            f"{metric.value:.4f}" if metric.value is not None else f"Unavailable ({metric.reason})"
        )
        if metric.value is not None and metric.total_count is not None:
            value += f" ({metric.measured_count}/{metric.total_count})"
        baseline = change = threshold = "—"
        if ref:
            baseline = f"{ref.baseline_value:.4f}"
            change = f"{ref.regression:+.2%}" if math.isfinite(ref.regression) else "undefined"
            threshold = f"{ref.threshold:.0%}"
        lines.append(
            f"| {metric.name} | {value} | {metric.unit} | {baseline} | {change} | {threshold} |"
        )
    lines.append("")
    if comparison is None:
        status = "No valid baseline."
    elif comparison.reasons:
        status = "Incomparable. " + ", ".join(comparison.reasons) + "."
    elif comparison.overall_passed:
        status = "Within tolerance."
    else:
        status = "Outside tolerance."
    if gate:
        status = (
            "Gate passed. " if comparison and comparison.overall_passed else "Gate failed. "
        ) + status
    else:
        status = "Report only. " + status
    lines.extend([status, ""])
    return lines


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    tracks = PERFORMANCE_TRACKS if args.track == "all" else (args.track,)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    summary = [
        "## Benchmark Results",
        "",
        "Positive regression means worse. Timings are informational.",
        "",
    ]
    failed = False
    for track in tracks:
        dataset = args.dataset or BENCHMARK_TRACKS[track].default_dataset
        split = args.split or ("test-clean" if dataset == "librispeech" else "test")
        gate = args.gate and track != "streaming"
        try:
            if dataset not in BENCHMARK_TRACKS[track].supported_datasets:
                raise ValueError("Unsupported dataset")
            runner = get_benchmark_runner(track, dataset, split)
            result = runner.run(limit=args.limit, verbose=args.verbose)
            result.write(output / f"{track}-results.json")
            comparison = comparison_for(result, gate)
            if comparison is not None:
                write_document(output / f"{track}-comparison.json", comparison.to_dict())
            summary.extend(summary_lines(result, comparison, gate))
            if gate and (not comparison or not comparison.overall_passed):
                failed = True
            if not args.gate and (not result.samples_evaluated or result.samples_failed):
                failed = True
            if args.save or args.export:
                limits = ACCURACY_LIMITS if (track, dataset) == ("asr", "smoke") else None
                candidate = create_baseline_from_result(result, thresholds=limits)
                if args.save:
                    save_baseline(candidate)
                else:
                    write_document(
                        output / "baselines" / track / f"{dataset}.json", candidate.to_dict()
                    )
        except Exception as exc:
            summary.extend([f"### {track}", "", f"Evaluation failed (`{type(exc).__name__}`).", ""])
            if not args.gate or gate:
                failed = True

    report = "\n".join(summary)
    (output / "SUMMARY.md").write_text(report, encoding="utf-8")
    print(report)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
