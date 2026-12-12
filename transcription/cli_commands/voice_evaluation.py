"""Explicit local evaluation without opening a speaker registry."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from ..benchmark.results import write_document
from ..benchmark.voice_manifest import VoiceEvaluationError, read_json
from ..benchmark.voice_report import verify_evaluation
from ..benchmark.voice_scores import validate_target


def _save(report: dict[str, Any], target: Path) -> None:
    """Link an already verified private file into place without replacing any user data."""
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / "report.json"
        write_document(staged, report)
        verify_evaluation(read_json(staged.read_bytes()))
        os.link(staged, target)


def handle_evaluation(args: Any) -> int:
    try:
        if args.speakers_action == "verify-evaluation":
            try:
                report = read_json(args.report.read_bytes())
            except OSError as exc:
                raise VoiceEvaluationError("Check the supplied evaluation report path.") from exc
            except ValueError as exc:
                raise VoiceEvaluationError("Invalid evaluation JSON.") from exc
            verify_evaluation(report)
            print("Receipt, threshold and held-out scores are internally consistent.")
            return 0

        from ..benchmark.voice import SpeakerIdentityBenchmarkRunner

        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError
        try:
            validate_target(args.max_unknown_far)
        except ValueError as exc:
            raise VoiceEvaluationError("Use a finite --max-unknown-far in [0, 1).") from exc

        runner = SpeakerIdentityBenchmarkRunner(
            args.manifest,
            backend=args.backend,
            device=args.device,
            max_unknown_far=args.max_unknown_far,
        )
        runner.run(verbose=True)
        report = runner.report()
        _save(report, args.output)
        if runner.dataset == "synthetic_voices":
            print("Synthetic smoke test only. Do not apply its threshold to people.")
        summary = report["summary"]
        if summary["threshold"] is None:
            print(
                "Saved the evaluation. No development threshold meets the target while accepting a correct match.",
                file=sys.stderr,
            )
            return 1
        print(f"Experimental threshold {summary['threshold']:.3f}. No registry settings changed.")
        print(
            f"Held-out unknown false acceptance rate {summary['test']['at_threshold']['unknown_false_accept_rate']:.4f}."
        )
        if not summary["held_out_target_met"]:
            print("The held-out error rate exceeds the development target.", file=sys.stderr)
            return 1
        return 0
    except VoiceEvaluationError as exc:
        print(str(exc), file=sys.stderr)
    except FileExistsError:
        print("Choose a new report path. Existing files are never replaced.", file=sys.stderr)
    return 1
