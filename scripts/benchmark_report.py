"""Shared rules for rendering and independently replaying a benchmark report."""

from __future__ import annotations

import math
from copy import deepcopy
from pathlib import Path

from transcription.benchmark.baselines import (
    BaselineComparison,
    BaselineFile,
    compare_with_baseline,
    create_baseline_from_result,
)
from transcription.benchmark.results import BenchmarkResult
from transcription.benchmark_cli import BENCHMARK_TRACKS

ACCURACY_LIMITS = {"wer": 0.10, "cer": 0.05}
PERFORMANCE_TRACKS = ("asr", "streaming")


def selected_tracks(track: str) -> tuple[str, ...]:
    if track == "all":
        return PERFORMANCE_TRACKS
    if track not in BENCHMARK_TRACKS:
        raise ValueError("Unknown benchmark track")
    return (track,)


def report_files(root: Path) -> set[Path]:
    """Only known generated filenames belong to the report, never arbitrary user files."""
    names = {Path("SUMMARY.md")}
    for track, spec in BENCHMARK_TRACKS.items():
        names.update(
            Path(f"{track}-{kind}.json") for kind in ("results", "reference", "comparison")
        )
        names.update(
            Path("baselines", track, f"{dataset}.json") for dataset in spec.supported_datasets
        )
    return {name for name in names if (root / name).exists()}


def summary_header() -> list[str]:
    return [
        "## Benchmark Results",
        "",
        "Positive regression means worse. Timings are informational.",
        "",
    ]


def failure_lines(track: str) -> list[str]:
    return [f"### {track}", "", "Evaluation failed.", ""]


def candidate_for(result: BenchmarkResult) -> BaselineFile:
    limits = ACCURACY_LIMITS if (result.track, result.dataset) == ("asr", "smoke") else None
    return create_baseline_from_result(result, thresholds=limits)


def comparison_for(
    result: BenchmarkResult, baseline: BaselineFile | None, gate: bool
) -> BaselineComparison | None:
    if baseline is None:
        return None
    required = frozenset(ACCURACY_LIMITS) if result.track == "asr" else None
    if (result.track, result.dataset) == ("asr", "smoke"):
        # Keep the saved reference intact when applying CI's smoke thresholds.
        baseline = deepcopy(baseline)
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
