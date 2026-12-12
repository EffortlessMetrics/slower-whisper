"""Read a downloaded benchmark report and reproduce its comparisons without inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.ci_benchmarks import PERFORMANCE_TRACKS, comparison_for, summary_lines
from transcription.benchmark.baselines import BaselineFile
from transcription.benchmark.results import BenchmarkResult


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path.name}")
    return value


def verify_report(root: Path, track: str, *, gate: bool = False, candidates: bool = False) -> None:
    """Cross-check retained JSON, thresholds, exported references and the visible summary."""
    report = (root / "SUMMARY.md").read_text(encoding="utf-8")
    tracks = PERFORMANCE_TRACKS if track == "all" else (track,)
    selection = None
    for name in tracks:
        source = root / f"{name}-results.json"
        enforce = gate and name != "streaming"
        if (
            gate
            and not enforce
            and not source.exists()
            and "### streaming\n\nEvaluation failed" in report
        ):
            print("No streaming measurement. The report records the failure.")
            continue

        raw = _read(source)
        result = BenchmarkResult.from_dict(raw)
        if not result.receipt or result.track != name:
            raise ValueError(f"Unexpected result for {name}")
        identity = (result.dataset, result.split, result.receipt.dataset_digest)
        if selection is not None and selection != identity and result.samples_evaluated:
            raise ValueError("The measured tracks used different inputs")
        selection = identity

        comparison = comparison_for(result, enforce)
        saved = root / f"{name}-comparison.json"
        if comparison:
            actual = _read(saved)
            expected = comparison.to_dict()
            expected["comparison_timestamp"] = actual.get("comparison_timestamp")
            if not expected["comparison_timestamp"] or actual != expected:
                raise ValueError(f"Cannot reproduce {name} comparison")
        elif saved.exists():
            raise ValueError(f"Missing baseline for saved {name} comparison")
        if enforce and (not comparison or not comparison.overall_passed):
            raise ValueError("The downloaded measurement does not pass its gate")
        if "\n".join(summary_lines(result, comparison, enforce)) not in report:
            raise ValueError(f"Summary disagrees with {name} results")
        if candidates:
            reference = root / "baselines" / name / f"{result.dataset}.json"
            if BaselineFile.from_dict(_read(reference)).source_result != raw:
                raise ValueError(f"{name} candidate did not come from this run")
        print(
            f"Verified {name} report for {result.receipt.run_id} ({result.samples_evaluated} samples)"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--track", default="all")
    parser.add_argument("--gate", action="store_true")
    parser.add_argument("--candidates", action="store_true")
    args = parser.parse_args()
    verify_report(args.root, args.track, gate=args.gate, candidates=args.candidates)
