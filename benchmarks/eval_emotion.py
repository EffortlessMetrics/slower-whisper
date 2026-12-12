"""Evaluate local IEMOCAP clips and retain both observations and a benchmark receipt.

See docs/IEMOCAP_SETUP.md for staging and label conventions.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from transcription.benchmark.diagnostics import DiagnosticInputs, common_runtime, metric
from transcription.benchmark.emotion import EmotionSession, classification, regression
from transcription.benchmark.inputs import identify_inputs
from transcription.benchmark.recordings import DIMENSIONS, parse_iemocap_dimensional
from transcription.benchmark.results import write_document
from transcription.benchmarks import iter_iemocap_clips

__all__ = ["evaluate", "evaluate_categorical", "evaluate_dimensional", "parse_iemocap_dimensional"]

logger = logging.getLogger(__name__)
SESSIONS = tuple(f"Session{i}" for i in range(1, 6))
MODES = ("categorical", "dimensional", "both")


def evaluate(
    session: str | None = None,
    limit: int | None = None,
    *,
    mode: str = "categorical",
    device: str | None = None,
    group_related: bool = False,
) -> dict[str, Any]:
    """Measure each selected clip once. A failed clip invalidates the joint run."""
    if session is not None and session not in SESSIONS:
        raise ValueError("Unknown IEMOCAP session")
    if limit is not None and limit < 1:
        raise ValueError("Sample limit must be positive")
    if mode not in MODES or (mode == "dimensional" and group_related):
        raise ValueError("Select a valid mode and label policy")

    heads = EmotionSession(
        categorical=mode != "dimensional",
        dimensional=mode != "categorical",
        device=device,
        group_related=group_related,
    )
    samples = list(iter_iemocap_clips(session=session, limit=limit))
    split = session or "test"
    inputs = DiagnosticInputs(
        "iemocap",
        split,
        len(samples),
        *identify_inputs(
            "emotion", "iemocap", samples, split=split, include_ratings=heads.dimensional
        ),
    )
    errors = []
    rows = []
    for sample in samples:
        try:
            rows.append(heads.predict(sample))
            logger.debug("Evaluated %s", sample.id)
        except Exception as exc:
            errors.append(f"{sample.id}: {type(exc).__name__}")
            logger.warning("Evaluation failed for %s (%s)", sample.id, type(exc).__name__)

    metadata = {"dataset": "iemocap", "session": session, "mode": mode, "limit": limit}
    payload: dict[str, Any] = {"metadata": metadata}
    metrics = []
    if heads.categorical:
        scores = classification([row["categorical"] for row in rows])
        payload["categorical"] = scores
        for name in ("accuracy", "f1_weighted", "f1_macro"):
            metrics.append(
                metric(name, scores[name], "fraction", len(rows), len(samples), "no_predictions")
            )
    if heads.dimensional:
        dimensions = regression([row["dimensional"] for row in rows])
        payload["dimensional"] = dimensions
        for dimension in DIMENSIONS:
            for stat in ("mae", "rmse", "correlation"):
                correlation = stat == "correlation"
                metrics.append(
                    metric(
                        f"{dimension}_{stat}",
                        dimensions[dimension][stat],
                        "coefficient" if correlation else "fraction",
                        len(rows),
                        len(samples),
                        "insufficient_variation" if rows and correlation else "no_predictions",
                    )
                )
    runtime = common_runtime(list(heads.components.values()))
    if len(heads.components) > 1:
        # Two local snapshots may share the display name "local-checkpoint".
        runtime.pop("model", None)
        runtime.pop("model_revision", None)
    result = inputs.result(
        "emotion",
        "eval_emotion",
        settings={**metadata, **heads.settings()},
        metrics=metrics,
        errors=errors,
        runtime=runtime,
        components=heads.components,
    )
    metadata["timestamp"] = result.timestamp
    payload["benchmark_result"] = result.to_dict()
    return payload


def evaluate_categorical(session: str | None = None, limit: int | None = None) -> dict[str, Any]:
    return dict(evaluate(session, limit, mode="categorical")["categorical"])


def evaluate_dimensional(session: str | None = None, limit: int | None = None) -> dict[str, Any]:
    return dict(evaluate(session, limit, mode="dimensional")["dimensional"])


def print_categorical_report(results: dict[str, Any]) -> None:
    print(f"Classification across {results['n_samples']} clips")
    print(
        f"Accuracy {results['accuracy']:.2%}, weighted F1 {results['f1_weighted']:.3f}, macro F1 {results['f1_macro']:.3f}"
    )
    print(f"{'Class':<18} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>8}")
    for name, stats in results["per_class_scores"].items():
        print(
            f"{name:<18} {stats['precision']:>10.3f} {stats['recall']:>10.3f} {stats['f1']:>10.3f} {stats['support']:>8}"
        )


def print_dimensional_report(results: dict[str, Any]) -> None:
    print(f"Dimensional ratings across {results['n_samples']} clips")
    print(f"{'Dimension':<18} {'MAE':>10} {'RMSE':>10} {'Correlation':>14}")
    for name in DIMENSIONS:
        stats = results[name]
        r = stats["correlation"]
        display = f"{r:.3f}" if r is not None else "unavailable"
        print(f"{name:<18} {stats['mae']:>10.3f} {stats['rmse']:>10.3f} {display:>14}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", choices=SESSIONS, help="Evaluate one session (default all)")
    parser.add_argument("--mode", choices=MODES, default="categorical")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="Select an inference device")
    parser.add_argument(
        "--group-related",
        action="store_true",
        help="Group excited with happy and frustrated with angry for classification",
    )
    parser.add_argument("--limit", type=int, help="Maximum eligible clips")
    parser.add_argument(
        "--output", type=Path, help="JSON destination under benchmarks/results by default"
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.mode == "dimensional" and args.group_related:
        parser.error("--group-related requires classification")
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S_%f")
    destination = args.output or Path(f"benchmarks/results/iemocap_emotion_{stamp}.json")
    try:
        report = evaluate(
            session=args.session,
            limit=args.limit,
            mode=args.mode,
            device=args.device,
            group_related=args.group_related,
        )
        write_document(destination, report)
    except (ValueError, OSError) as exc:
        print(f"Could not evaluate IEMOCAP. {exc}", file=sys.stderr)
        return 1

    result = report["benchmark_result"]
    if result["samples_evaluated"]:
        if "categorical" in report:
            print_categorical_report(report["categorical"])
        if "dimensional" in report:
            print_dimensional_report(report["dimensional"])
    print(
        f"{result['receipt']['measurement']}, {result['samples_failed']} failed. Wrote {destination}"
    )
    return int(not result["samples_evaluated"] or bool(result["samples_failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
