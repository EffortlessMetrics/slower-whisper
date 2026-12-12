#!/usr/bin/env python3
"""Tiny diarization evaluation harness.

Loads a manifest of audio files + reference RTTM, runs the slower-whisper
diarization pipeline, and computes basic DER/speaker-count metrics. Results can
be emitted as JSON and Markdown for quick sharing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

try:
    from transcription.diarization import Diarizer, SpeakerTurn
except ModuleNotFoundError:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from transcription.diarization import Diarizer, SpeakerTurn

from transcription.benchmark.diagnostics import DiagnosticInputs, metric, write_markdown
from transcription.benchmark.recordings import diarization_runtime, read_rttm
from transcription.benchmark.results import BenchmarkResult, write_document
from transcription.benchmark.timing import duration_seconds

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class DiarizationSample:
    """Single evaluation item sourced from the manifest."""

    id: str
    audio_path: Path
    reference_rttm: Path
    expected_speaker_count: int | None = None
    notes: str | None = None


@dataclass
class DerMetrics:
    """DER and (optional) breakdown components."""

    value: float | None
    missed: float | None = None
    false_alarm: float | None = None
    confusion: float | None = None
    detail: str | None = None


@dataclass
class SampleResult:
    """Result for one evaluated sample."""

    id: str
    der: DerMetrics
    speaker_count: int | None
    expected_speaker_count: int | None
    speaker_count_delta: int | None
    runtime_seconds: float | None
    error: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["der"] = asdict(self.der)
        return data


def _maybe_float(value: Any) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except Exception:
        return None


def read_manifest(manifest_path: Path) -> list[DiarizationSample]:
    """Parse a JSONL manifest into strongly typed samples."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    samples: list[DiarizationSample] = []
    base = manifest_path.parent
    with manifest_path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            try:
                sample_id = row["id"]
                audio_path = Path(row["audio_path"])
                reference_rttm = Path(row["reference_rttm"])
            except KeyError as exc:
                raise ValueError(
                    f"Missing required field in manifest line {lineno}: {exc}"
                ) from exc

            if not audio_path.is_absolute():
                audio_path = (base / audio_path).resolve()
            if not reference_rttm.is_absolute():
                reference_rttm = (base / reference_rttm).resolve()

            count = row.get("expected_speaker_count")
            if count is not None and (type(count) is not int or count < 1):
                raise ValueError(f"Invalid expected speaker count in manifest line {lineno}")
            samples.append(
                DiarizationSample(
                    id=str(sample_id),
                    audio_path=audio_path,
                    reference_rttm=reference_rttm,
                    expected_speaker_count=count,
                    notes=row.get("notes"),
                )
            )
    return samples


def load_rttm_turns(path: Path, recording: str | None = None) -> list[SpeakerTurn]:
    """Validate recording identity and every turn before scoring."""
    return [SpeakerTurn(**row) for row in read_rttm(path, recording or path.stem)]


def _turns_to_annotation(turns: Iterable[SpeakerTurn]):
    """Convert turns into pyannote Annotation; returns None when dependency is missing."""
    try:
        from pyannote.core import Annotation, Segment
    except Exception:
        return None

    annotation = Annotation()
    for track, turn in enumerate(turns):
        annotation[Segment(turn.start, turn.end), track] = turn.speaker_id
    return annotation


def _component(values: dict[str, Any], *names: str) -> float | None:
    """pyannote versions use several spellings. Zero is a valid measurement."""
    for name in names:
        if values.get(name) is not None:
            return _maybe_float(values[name])
    return None


def compute_der(
    reference: list[SpeakerTurn], hypothesis: list[SpeakerTurn], duration: float | None = None
) -> DerMetrics:
    """Compute DER using pyannote when available; otherwise return a stub result."""
    try:
        from pyannote.metrics.diarization import DiarizationErrorRate
    except Exception as exc:
        return DerMetrics(value=None, detail=f"pyannote.metrics not available ({exc})")

    ref_ann = _turns_to_annotation(reference)
    hyp_ann = _turns_to_annotation(hypothesis)
    if ref_ann is None or hyp_ann is None:
        return DerMetrics(value=None, detail="pyannote.core dependency is missing")

    region = {}
    if duration is not None:
        from pyannote.core import Segment, Timeline

        region["uem"] = Timeline([Segment(0, duration)])
    metric = DiarizationErrorRate()
    try:
        der_output = metric(ref_ann, hyp_ann, detailed=True, **region)
    except TypeError:
        # Older pyannote versions may not support detailed=True
        try:
            legacy_der = float(metric(ref_ann, hyp_ann, **region))
        except Exception as exc:  # noqa: BLE001
            return DerMetrics(value=None, detail=f"DER computation failed ({exc})")
        return DerMetrics(value=_maybe_float(legacy_der))
    except Exception as exc:  # noqa: BLE001
        return DerMetrics(value=None, detail=f"DER computation failed ({exc})")

    if isinstance(der_output, tuple) and len(der_output) == 2:
        der_value, components = der_output
        if isinstance(components, dict):
            return DerMetrics(
                value=_maybe_float(der_value),
                missed=_component(components, "missed detection", "missed_detection"),
                false_alarm=_component(components, "false alarm", "false_alarm"),
                confusion=_component(components, "confusion"),
            )
        return DerMetrics(
            value=_maybe_float(der_value),
            missed=_maybe_float(getattr(components, "missed_detection", None)),
            false_alarm=_maybe_float(getattr(components, "false_alarm", None)),
            confusion=_maybe_float(getattr(components, "confusion", None)),
        )

    if isinstance(der_output, dict):
        der_value = _component(
            der_output, "diarization error rate", "diarization_error_rate", "der"
        )
        missed = _component(der_output, "missed detection", "missed_detection")
        false_alarm = _component(der_output, "false alarm", "false_alarm")
        confusion = _component(der_output, "confusion")
        detail = None if der_value is not None else "DER dict missing diarization error rate"
        return DerMetrics(
            value=der_value,
            missed=missed,
            false_alarm=false_alarm,
            confusion=confusion,
            detail=detail,
        )

    return DerMetrics(value=_maybe_float(der_output))


def evaluate_sample(sample: DiarizationSample, diarizer: Diarizer) -> SampleResult:
    """Run diarization on one sample and compute metrics."""
    started = perf_counter()
    try:
        reference_turns = load_rttm_turns(sample.reference_rttm, sample.id)
        duration = duration_seconds(sample.audio_path)
        if duration <= 0:
            raise ValueError("Empty recording")
    except Exception as exc:  # noqa: BLE001
        return SampleResult(
            id=sample.id,
            der=DerMetrics(value=None, detail="input validation failed"),
            speaker_count=None,
            expected_speaker_count=sample.expected_speaker_count,
            speaker_count_delta=None,
            runtime_seconds=None,
            error=type(exc).__name__,
            notes=sample.notes,
        )

    try:
        hypothesis_turns = diarizer.run(sample.audio_path)
    except Exception as exc:  # noqa: BLE001
        return SampleResult(
            id=sample.id,
            der=DerMetrics(value=None, detail="diarization failed"),
            speaker_count=None,
            expected_speaker_count=sample.expected_speaker_count,
            speaker_count_delta=None,
            runtime_seconds=perf_counter() - started,
            error=type(exc).__name__,
            notes=sample.notes,
        )

    der = compute_der(reference_turns, hypothesis_turns, duration)
    runtime = perf_counter() - started
    if der.value is None or not math.isfinite(der.value) or der.value < 0:
        return SampleResult(
            id=sample.id,
            der=DerMetrics(value=None, detail="missing or invalid DER"),
            speaker_count=None,
            expected_speaker_count=sample.expected_speaker_count,
            speaker_count_delta=None,
            runtime_seconds=runtime,
            error="scoring_failed",
            notes=sample.notes,
        )

    speaker_count = len({turn.speaker_id for turn in hypothesis_turns})
    speaker_count_delta = (
        None
        if sample.expected_speaker_count is None
        else speaker_count - sample.expected_speaker_count
    )

    return SampleResult(
        id=sample.id,
        der=der,
        speaker_count=speaker_count,
        expected_speaker_count=sample.expected_speaker_count,
        speaker_count_delta=speaker_count_delta,
        runtime_seconds=runtime,
        notes=sample.notes,
    )


def aggregate_results(results: list[SampleResult]) -> dict[str, Any]:
    ders = [r.der.value for r in results if not r.error and r.der.value is not None]
    speaker_acc = []
    for r in results:
        if r.error or r.expected_speaker_count is None or r.speaker_count is None:
            continue
        speaker_acc.append(1.0 if r.expected_speaker_count == r.speaker_count else 0.0)

    return {
        "num_samples": len(results),
        "num_with_der": len(ders),
        "avg_der": sum(ders) / len(ders) if ders else None,
        "min_der": min(ders) if ders else None,
        "max_der": max(ders) if ders else None,
        "speaker_count_accuracy": sum(speaker_acc) / len(speaker_acc) if speaker_acc else None,
        "total_runtime": sum(r.runtime_seconds for r in results if r.runtime_seconds is not None),
    }


def gate_errors(results: list[SampleResult]) -> list[str]:
    """Check every result before using averages, which omit missing values."""
    if not results:
        return ["No diarization samples evaluated"]
    errors = []
    for result in results:
        der = result.der.value
        if result.error:
            errors.append(f"{result.id}: evaluation failed")
        elif der is None or not math.isfinite(der) or der < 0:
            errors.append(f"{result.id}: missing or invalid DER")
        if result.speaker_count is None or result.expected_speaker_count is None:
            errors.append(f"{result.id}: missing speaker counts")
    if errors:
        return errors

    aggregate = aggregate_results(results)
    if aggregate["avg_der"] > 1.0:
        errors.append(f"Mean DER too high ({aggregate['avg_der']:.4f} > 1.0)")
    if aggregate["speaker_count_accuracy"] < 0.5:
        errors.append(
            f"Speaker count accuracy too low ({aggregate['speaker_count_accuracy']:.3f} < 0.5)"
        )
    return errors


def render_markdown(
    output: Path,
    results: list[SampleResult],
    aggregate: dict[str, Any],
    args: argparse.Namespace,
    manifest_path: Path,
    manifest_hash: str,
    measured: BenchmarkResult,
) -> None:
    lines: list[str] = []
    lines.append("# Diarization Benchmark")
    lines.append("")
    lines.append("## Run config")
    lines.append(f"- dataset: `{args.dataset}`")
    lines.append(f"- manifest: `{manifest_path}` (sha256: {manifest_hash})")
    lines.append(f"- diarizer device: `{args.device}`")
    lines.append(f"- min/max speakers: {args.min_speakers}/{args.max_speakers}")
    mode = os.getenv("SLOWER_WHISPER_PYANNOTE_MODE")
    if mode:
        lines.append(f"- SLOWER_WHISPER_PYANNOTE_MODE: `{mode}`")
    lines.append("")

    lines.append("## Aggregate")
    lines.append(f"- samples: {aggregate['num_samples']}")
    lines.append(
        f"- avg DER: {aggregate['avg_der'] if aggregate['avg_der'] is not None else 'n/a'}"
    )
    lines.append(
        f"- speaker count accuracy: "
        f"{aggregate['speaker_count_accuracy'] if aggregate['speaker_count_accuracy'] is not None else 'n/a'}"
    )
    lines.append(f"- total runtime (s): {aggregate['total_runtime']:.2f}")
    lines.append("")

    lines.append("## Per-sample")
    lines.append(
        "| sample | DER | hyp speakers | exp speakers | runtime (s) | notes | error/detail |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for r in results:
        der_str = "n/a" if r.der.value is None else f"{r.der.value:.4f}"
        hyp = r.speaker_count if r.speaker_count is not None else "n/a"
        exp = r.expected_speaker_count if r.expected_speaker_count is not None else "n/a"
        runtime = f"{r.runtime_seconds:.2f}" if r.runtime_seconds is not None else "n/a"
        detail = r.error or r.der.detail or ""
        lines.append(
            f"| {r.id} | {der_str} | {hyp} | {exp} | {runtime} | {r.notes or ''} | {detail} |"
        )

    write_markdown(output, "\n".join(lines), measured)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_dataset = ROOT / "benchmarks" / "data" / "diarization"
    parser = argparse.ArgumentParser(
        description="Evaluate diarization quality on a small manifest-driven dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=default_dataset,
        help="Directory containing manifest + audio/RTTM files.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Path to manifest.jsonl (defaults to <dataset>/manifest.jsonl).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit of samples to evaluate.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "diarization_eval.json",
        help="Where to write structured results.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=ROOT / "benchmarks" / "results" / "diarization_eval.md",
        help="Where to write Markdown summary.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Diarization device hint (auto/cuda/cpu).",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum number of speakers (hint to diarizer).",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum number of speakers (hint to diarizer).",
    )
    parser.add_argument(
        "--pyannote-mode",
        choices=["auto", "stub", "missing"],
        default=None,
        help="Force pyannote mode (sets SLOWER_WHISPER_PYANNOTE_MODE).",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Require a real backend, complete results and passing nightly thresholds.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing outputs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    key = "SLOWER_WHISPER_PYANNOTE_MODE"
    previous = os.environ.get(key)
    try:
        return _run(args)
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _run(args: argparse.Namespace) -> int:
    if args.pyannote_mode:
        os.environ["SLOWER_WHISPER_PYANNOTE_MODE"] = args.pyannote_mode

    if args.gate:
        if os.getenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto").lower() != "auto":
            print("The gate requires real pyannote in auto mode", file=sys.stderr)
            return 2
        if not os.getenv("HF_TOKEN", "").strip():
            print("The real diarization gate requires HF_TOKEN", file=sys.stderr)
            return 2

    if args.output_json.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output_json} exists. Pass --overwrite to replace.")
    if args.output_md.exists() and not args.overwrite:
        raise FileExistsError(f"{args.output_md} exists. Pass --overwrite to replace.")

    if args.output_json.resolve() == args.output_md.resolve():
        raise ValueError("JSON and Markdown require different paths")
    if args.limit is not None and args.limit < 1:
        raise ValueError("The sample limit must be positive")

    manifest_path = args.manifest or (args.dataset / "manifest.jsonl")
    samples = read_manifest(manifest_path)
    if args.limit is not None:
        samples = samples[: args.limit]

    inputs = DiagnosticInputs.manifest(
        manifest_path,
        ROOT / "benchmarks/data/diarization/manifest.jsonl",
        ((s.id, (s.audio_path, s.reference_rttm)) for s in samples),
    )
    manifest_hash = inputs.manifest_digest
    assert manifest_hash is not None
    diarizer = Diarizer(
        device=args.device,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    results = [evaluate_sample(sample, diarizer) for sample in samples]
    aggregate = aggregate_results(results)

    errors = [f"{r.id}: evaluation failed" for r in results if r.error]
    speaker_count = sum(
        not r.error and r.expected_speaker_count is not None and r.speaker_count is not None
        for r in results
    )
    measured = inputs.result(
        "diarization",
        "eval_diarization",
        settings={
            "limit": args.limit,
            "device": args.device,
            "min_speakers": args.min_speakers,
            "max_speakers": args.max_speakers,
            "pyannote_mode": os.getenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto"),
            "region": "recording",
        },
        runtime=diarization_runtime(diarizer),
        errors=errors,
        metrics=[
            metric(
                "der",
                aggregate["avg_der"],
                "fraction",
                aggregate["num_with_der"],
                inputs.count,
                "missing_der",
            ),
            metric(
                "speaker_count_accuracy",
                aggregate["speaker_count_accuracy"],
                "fraction",
                speaker_count,
                inputs.count,
                "missing_speaker_counts",
            ),
        ],
    )
    payload = {
        "benchmark_result": measured.to_dict(),
        "config": {
            "dataset": str(args.dataset),
            "manifest": str(manifest_path),
            "device": args.device,
            "min_speakers": args.min_speakers,
            "max_speakers": args.max_speakers,
            "pyannote_mode": os.getenv("SLOWER_WHISPER_PYANNOTE_MODE"),
        },
        "manifest_hash": manifest_hash,
        "aggregate": aggregate,
        "results": [r.to_dict() for r in results],
    }

    write_document(args.output_json, payload)
    render_markdown(
        args.output_md, results, aggregate, args, manifest_path, manifest_hash, measured
    )

    print(f"Wrote JSON to {args.output_json}")
    print(f"Wrote Markdown to {args.output_md}")
    if args.gate:
        errors = gate_errors(results)
        if not errors and (not measured.receipt or measured.receipt.backend != "pyannote.audio"):
            errors.append("Missing observed real diarization backend")
        if errors:
            for message in errors:
                print(f"FAIL: {message}", file=sys.stderr)
            return 1
        print(
            f"Mean DER {aggregate['avg_der']:.4f}, "
            f"speaker count accuracy {aggregate['speaker_count_accuracy']:.3f}, "
            f"samples {len(results)}"
        )
    elif aggregate["avg_der"] is None:
        print("DER could not be computed (check the inputs and pyannote.metrics)")
        return 1
    return int(bool(errors) or aggregate["num_with_der"] != inputs.count)


if __name__ == "__main__":
    raise SystemExit(main())
