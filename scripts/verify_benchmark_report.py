"""Read a downloaded benchmark report and reproduce its comparisons without inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.benchmark_report import (
    candidate_for,
    comparison_for,
    failure_lines,
    report_files,
    selected_tracks,
    summary_header,
    summary_lines,
)
from transcription.benchmark.baselines import BaselineFile
from transcription.benchmark.results import BenchmarkResult
from transcription.benchmark_cli import BENCHMARK_TRACKS, load_baseline


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path.name}")
    return value


def _check_candidate(path: Path, result: BenchmarkResult) -> None:
    candidate = BaselineFile.from_dict(_read(path))
    candidate.verify()
    expected = candidate_for(result)
    if candidate.source_result != expected.source_result or candidate.metrics != expected.metrics:
        raise ValueError(f"{result.track} candidate did not come from this run")


def verify_report(
    root: Path,
    track: str,
    *,
    gate: bool = False,
    candidates: bool = False,
    expect_failed_gate: bool = False,
    check_reference: bool = False,
    quiet: bool = False,
) -> None:
    """Rebuild the complete visible report, even for a documented quality regression."""
    if (expect_failed_gate and not gate) or (gate and track == "streaming"):
        raise ValueError("No accuracy gate was selected")
    summary = summary_header()
    required = {Path("SUMMARY.md")}
    selection = None
    failed_gate = False
    messages = []
    for name in selected_tracks(track):
        source = Path(f"{name}-results.json")
        enforce = gate and name != "streaming"
        if gate and not enforce and not (root / source).exists():
            summary.extend(failure_lines(name))
            messages.append("No streaming measurement. The report records the failure.")
            continue

        required.add(source)
        result = BenchmarkResult.from_dict(_read(root / source))
        if (
            not result.receipt
            or result.track != name
            or result.dataset not in BENCHMARK_TRACKS[name].supported_datasets
        ):
            raise ValueError(f"Unexpected result for {name}")
        identity = (result.dataset, result.split, result.receipt.dataset_digest)
        if selection is not None and selection != identity and result.samples_evaluated:
            raise ValueError("The measured tracks used different inputs")
        selection = identity

        snapshot = Path(f"{name}-reference.json")
        required.add(snapshot)
        raw = _read(root / snapshot)["baseline"]
        if check_reference:
            current = load_baseline(name, result.dataset)
            if raw != (current.to_dict() if current else None):
                raise ValueError(f"Saved {name} reference differs from the configured baseline")
        reference = BaselineFile.from_dict(raw) if raw is not None else None
        if reference and (reference.track, reference.dataset) != (name, result.dataset):
            raise ValueError(f"Wrong {name} reference")
        comparison = comparison_for(result, reference, enforce)
        if comparison:
            saved = Path(f"{name}-comparison.json")
            required.add(saved)
            actual = _read(root / saved)
            expected = comparison.to_dict()
            expected["comparison_timestamp"] = actual.get("comparison_timestamp")
            if not expected["comparison_timestamp"] or actual != expected:
                raise ValueError(f"Cannot reproduce {name} comparison")
        if enforce and (not comparison or not comparison.overall_passed):
            failed_gate = True
        summary.extend(summary_lines(result, comparison, enforce))

        candidate = Path("baselines", name, f"{result.dataset}.json")
        if candidates or (root / candidate).exists():
            required.add(candidate)
            _check_candidate(root / candidate, result)
        messages.append(
            f"Verified {name} report for {result.receipt.run_id} ({result.samples_evaluated} evaluated)"
        )

    if report_files(root) != required:
        raise ValueError("Report contains inconsistent files")
    if (root / "SUMMARY.md").read_text(encoding="utf-8") != "\n".join(summary):
        raise ValueError("Summary disagrees with the retained results")
    if failed_gate != expect_failed_gate:
        raise ValueError("The downloaded measurement disagrees with the expected gate outcome")
    if not quiet:
        for message in messages:
            print(message)
        if failed_gate:
            print("Reproduced the failed accuracy gate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--track", default="all")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument(
        "--expect-failed-gate",
        action="store_true",
        help="Require and reproduce a recorded gate failure",
    )
    parser.add_argument("--candidates", action="store_true")
    parser.add_argument(
        "--check-reference",
        action="store_true",
        help="Require this checkout's baseline, including its absence, as CI does",
    )
    args = parser.parse_args()
    verify_report(
        args.root,
        args.track,
        gate=args.gate,
        candidates=args.candidates,
        expect_failed_gate=args.expect_failed_gate,
        check_reference=args.check_reference,
    )
