#!/usr/bin/env python3
"""Compare retained measurements without promoting a baseline or running inference."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transcription.benchmark.baselines import BaselineFile, metric_change
from transcription.benchmark.results import BenchmarkMetric, BenchmarkResult

Document = dict[str, Any]


def load_results(path: Path) -> Document:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def _single(data: Document) -> BenchmarkResult:
    if "source_result" in data:
        baseline = BaselineFile.from_dict(data)
        baseline.verify()
        assert baseline.source_result is not None
        return BenchmarkResult.from_dict(baseline.source_result)
    raw = data.get("benchmark_result", data.get("current_result", data))
    if not isinstance(raw, dict):
        raise ValueError("Missing retained result")
    result = BenchmarkResult.from_dict(raw)
    if result.track == "speaker_identity" and "benchmark_result" in data:
        from transcription.benchmark.voice_report import verify_evaluation

        verify_evaluation(data)
    if "aggregate_scores" in data:
        # Retain the detailed summary format without trusting two different scores.
        expected = {f"avg_{m.name}": m.value for m in result.metrics}
        scores = data["aggregate_scores"]
        if (
            not isinstance(scores, dict)
            or scores != expected
            or any(isinstance(value, bool) for value in scores.values())
        ):
            raise ValueError("Summary averages disagree with the retained result")
    return result


def _groups(data: Document) -> dict[tuple[Any, ...], list[BenchmarkResult]]:
    if "benchmark_info" not in data:
        return {(): [_single(data)]}
    from benchmarks.results_reporter import validated_rows

    groups: dict[tuple[Any, ...], list[BenchmarkResult]] = defaultdict(list)
    for row in validated_rows(data):
        if "benchmark_result" not in row:
            raise ValueError("Legacy enrichment tables have no retained selection")
        result = _single(row)
        config = row["config"]
        key = (config["config_mode"], config["duration_seconds"], config["device"])
        groups[key].append(result)
    return groups


def _unavailable(metric: BenchmarkMetric | None, count: int) -> str | None:
    if metric is None:
        return "missing metric"
    if metric.value is None:
        return metric.reason or "unavailable"
    if metric.measured_count not in (None, count) or metric.total_count not in (None, count):
        return "incomplete coverage"
    return None


def _compare(first: BenchmarkResult, second: BenchmarkResult) -> list[str]:
    left, right = first.receipt, second.receipt
    assert left is not None and right is not None
    if not left.dataset_digest or first.samples_evaluated != second.samples_evaluated:
        raise ValueError("Missing input identity or different sample counts")
    for key in (
        "track",
        "dataset",
        "split",
        "dataset_digest",
        "manifest_digest",
        "evidence",
        "mode",
    ):
        if getattr(left, key) != getattr(right, key):
            raise ValueError(f"Incompatible {key}")
    if first.config.get("evaluator") != second.config.get("evaluator"):
        raise ValueError("Different evaluation procedures")
    for receipt in (left, right):
        if receipt.measurement not in {"measured", "partial"}:
            raise ValueError(f"Cannot compare a {receipt.measurement} result")

    lines = [
        f"{left.track} / {left.dataset} / {left.split}    {left.evidence}    {first.samples_evaluated} samples",
        f"Before {left.run_id}    {left.measurement}    {left.config_hash}",
        f"After  {right.run_id}    {right.measurement}    {right.config_hash}",
    ]
    same = left.config_hash == right.config_hash
    if first.track == "speaker_identity":
        lines.append(
            f"Development threshold {first.config.get('development_threshold')} → "
            f"{second.config.get('development_threshold')}"
        )
    if not same:
        lines.append("Configuration differs. Showing raw changes only.")
    before = {m.name: m for m in first.metrics}
    after = {m.name: m for m in second.metrics}
    compared = 0
    for name in sorted(before.keys() | after.keys()):
        a, b = before.get(name), after.get(name)
        missing = _unavailable(a, first.samples_evaluated) or _unavailable(
            b, second.samples_evaluated
        )
        if missing:
            # Preserve the reason on a present but unmeasured counterpart.
            reason = (a and a.reason) or (b and b.reason) or missing
            lines.append(f"  {name}    unavailable ({reason})")
            continue
        assert a is not None and b is not None and a.value is not None and b.value is not None
        if a.unit != b.unit:
            raise ValueError(f"Incompatible units for {name}")
        change = metric_change(name, a.value, b.value)
        direction = "worse" if change > 0 else "better" if change < 0 else "unchanged"
        label = f"    {direction}" if same else ""
        lines.append(
            f"  {name} [{a.unit}]    {a.value:.6g} → {b.value:.6g}    {b.value - a.value:+.6g}{label}"
        )
        compared += 1
    if not compared:
        raise ValueError("No shared, fully measured metrics")
    return lines


def _historical(data: Document) -> bool:
    return "aggregate_scores" in data and not any(
        key in data
        for key in (
            "schema_version",
            "receipt",
            "benchmark_result",
            "current_result",
            "source_result",
            "benchmark_info",
        )
    )


def _legacy_scores(before: Document, after: Document) -> list[str]:
    old, new = before["aggregate_scores"], after["aggregate_scores"]
    for scores in (old, new):
        if not isinstance(scores, dict) or any(
            v is not None and (type(v) not in (int, float) or not math.isfinite(v))
            for v in scores.values()
        ):
            raise ValueError("Invalid historical scores")
    names = sorted(old.keys() | new.keys())
    if not any(old.get(k) is not None and new.get(k) is not None for k in names):
        raise ValueError("No shared historical scores")

    def display(value: float | None) -> str:
        return "unavailable" if value is None else f"{value:.6g}"

    return ["Unverified historical scores. Inputs and units are unknown."] + [
        f"  {key}    {display(old.get(key))} → {display(new.get(key))}" for key in names
    ]


def compare_scores(before: Document, after: Document) -> None:
    if _historical(before) and _historical(after):
        lines = _legacy_scores(before, after)
    else:
        old, new = _groups(before), _groups(after)
        if old.keys() != new.keys():
            raise ValueError("Different sets of evaluation cases")
        lines = []
        for key, runs in old.items():
            if len(runs) != len(new[key]):
                raise ValueError("Different repetition counts")
            if key:
                lines.append(" / ".join(map(str, key)))
            for a, b in zip(runs, new[key], strict=True):
                lines.extend(_compare(a, b))
    print("\n".join(lines))


def compare_failures(before: Document, after: Document) -> None:
    """Only display counts. An absent analysis is not a clean run."""
    analyses = [report.get("failure_analysis") for report in (before, after)]
    if not all(
        isinstance(info, dict)
        and isinstance(info.get("bad_cases"), list)
        and isinstance(info.get("categories"), dict)
        for info in analyses
    ):
        print("Failure analysis unavailable")
        return
    first, second = analyses
    assert first is not None and second is not None
    print(f"Flagged examples    {len(first['bad_cases'])} → {len(second['bad_cases'])}")
    left, right = first["categories"], second["categories"]
    for category in sorted(left.keys() | right.keys()):
        counts = [mapping.get(category) for mapping in (left, right)]
        shown = [str(n) if type(n) is int and n >= 0 else "unavailable" for n in counts]
        print(f"  {category}    {shown[0]} → {shown[1]}")


def compare_metadata(before: Document, after: Document) -> None:
    """Keep the historical helper, restricting output to non-content fields."""
    for key in ("dataset", "split", "n_meetings", "n_samples", "model"):
        left, right = (report.get("metadata", {}).get(key) for report in (before, after))
        if left != right:
            print(f"  {key}    {left} → {right}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument(
        "--show-failures", action="store_true", help="Include counts from summary failure analyses"
    )
    args = parser.parse_args(argv)
    try:
        before, after = load_results(args.before), load_results(args.after)
        compare_scores(before, after)
        compare_metadata(before, after)
        if args.show_failures:
            compare_failures(before, after)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
        print(f"Cannot compare these reports. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
