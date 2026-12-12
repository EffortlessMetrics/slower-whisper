#!/usr/bin/env python3
"""Evaluate ASR and diarization quality using local reference annotations.

This script evaluates slower-whisper's transcription and speaker diarization
against reference annotations from benchmark datasets. It computes:
- WER (Word Error Rate): Accuracy of transcribed text vs reference
- DER (Diarization Error Rate): Accuracy of speaker assignments vs reference

This is a PURE LOCAL evaluation - no LLM APIs involved.

Supported Datasets:
- AMI Meeting Corpus: Multi-speaker meetings with diarization ground truth
- LibriSpeech: Clean single-speaker read speech for WER-only evaluation

Workflow:
1. Load dataset samples with reference transcripts (and speaker segments for AMI)
2. Run slower-whisper transcription (with diarization for AMI)
3. Compute WER using jiwer (local)
4. Compute DER using pyannote.metrics (local, AMI only)
5. Save metrics JSON for later analysis

Usage:
    # Evaluate AMI dataset (WER + DER)
    uv run python benchmarks/eval_asr_diarization.py --dataset ami --n 2

    # Evaluate LibriSpeech dev-clean (WER only, no diarization)
    uv run python benchmarks/eval_asr_diarization.py --dataset librispeech --n 10

    # Evaluate LibriSpeech test-clean split
    uv run python benchmarks/eval_asr_diarization.py --dataset librispeech \\
        --split test-clean --n 50

    # Use specific model and device
    uv run python benchmarks/eval_asr_diarization.py --dataset librispeech \\
        --model base --device cpu --n 5

Requirements:
    - Base: uv sync --extra full
    - For AMI diarization: uv sync --extra diarization
    - HF_TOKEN environment variable (for pyannote.audio models, AMI only)
    - jiwer package: uv pip install jiwer
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import closing
from pathlib import Path
from typing import Any

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from benchmarks.eval_asr import compute_wer
from transcription import TranscriptionConfig
from transcription.benchmark.asr_session import ASREvaluationSession
from transcription.benchmark.diagnostics import (
    DiagnosticInputs,
    asr_settings,
    common_runtime,
    distinct_settings,
    metric,
    observed_asr,
)
from transcription.benchmark.inputs import identify_inputs
from transcription.benchmark.manifests import LIBRISPEECH_SPLITS
from transcription.benchmark.recordings import MEETING_SPLITS, speaker_annotation, validate_turns
from transcription.benchmark.results import write_document
from transcription.benchmark.timing import duration_seconds
from transcription.benchmarks import EvalSample, iter_ami_meetings, iter_librispeech
from transcription.device import resolve_device

DATASET_SPLITS = {"ami": MEETING_SPLITS, "librispeech": LIBRISPEECH_SPLITS}


def check_dependencies(diarization: bool = True) -> None:
    """Only meeting diarization requires pyannote scoring."""
    try:
        import jiwer  # noqa: F401

        if diarization:
            import pyannote.metrics.diarization  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"Missing {exc.name}. Run uv sync --locked --extra dev.") from exc


def build_reference_annotation(speakers: list[dict[str, Any]]) -> Any:
    """Accept both flat turns and the legacy speaker-grouped form."""
    turns = validate_turns(speakers, "reference")
    return speaker_annotation((s["start"], s["end"], s["speaker_id"]) for s in turns)


def build_hypothesis_annotation(transcript: Any) -> Any:
    """Score the ASR-aligned speaker labels. Unassigned speech has no hypothesis."""
    return speaker_annotation(
        (seg.start, seg.end, seg.speaker["id"])
        for seg in transcript.segments
        if seg.speaker and seg.speaker.get("id")
    )


def compute_der(
    reference_annotation: Any, hypothesis_annotation: Any, duration: float | None = None
) -> float:
    """Use the full audio as the scoring region, including silence."""
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate

    region = Timeline([Segment(0, duration)]) if duration is not None else None
    return float(DiarizationErrorRate()(reference_annotation, hypothesis_annotation, uem=region))


def run_transcription_on_sample(sample: EvalSample, config: TranscriptionConfig) -> Any:
    with closing(ASREvaluationSession()) as session:
        return session.transcribe(sample.audio_path, config)


def evaluate_sample(
    sample: EvalSample, config: TranscriptionConfig, *, session: ASREvaluationSession | None = None
) -> dict[str, Any]:
    """Retain observed execution details and distinguish absent labels from failures."""
    print(f"  Evaluating {sample.id}...")
    row: dict[str, Any] = {"id": sample.id, "WER": None, "DER": None}
    try:
        transcript = (
            session.transcribe(sample.audio_path, config)
            if session
            else run_transcription_on_sample(sample, config)
        )
        row["asr"] = observed_asr(transcript)
        row["num_segments"] = len(transcript.segments)
        row["num_speakers_detected"] = None
        if config.enable_diarization:
            status = (transcript.meta or {}).get("diarization") or {}
            if status.get("status") != "ok":
                raise ValueError("Diarization was not measured")
            row["num_speakers_detected"] = len(
                {s.speaker["id"] for s in transcript.segments if s.speaker and s.speaker.get("id")}
            )
            if os.getenv("SLOWER_WHISPER_PYANNOTE_MODE", "auto").lower() == "stub":
                row["diarization"] = {"backend": "stub"}
            elif status.get("backend"):
                row["diarization"] = {"backend": status["backend"]}
        if sample.reference_transcript:
            hypothesis = " ".join(s.text for s in transcript.segments)
            row["WER"] = compute_wer(sample.reference_transcript, hypothesis)
        if sample.reference_speakers and config.enable_diarization:
            row["DER"] = compute_der(
                build_reference_annotation(sample.reference_speakers),
                build_hypothesis_annotation(transcript),
                duration_seconds(sample.audio_path),
            )
    except Exception as exc:
        row.update(error=type(exc).__name__, WER=None, DER=None)
        print(f"    Could not evaluate {sample.id} ({type(exc).__name__})")
    return row


def evaluate_dataset(
    dataset: str,
    n: int | None,
    config: TranscriptionConfig,
    split: str | None = None,
    *,
    requested_device: str | None = None,
) -> dict[str, Any]:
    """Evaluate one ordered selection. Reuse the requested ASR profile across files."""
    if n is not None and n < 1:
        raise ValueError("The sample count must be positive")
    if split is not None and split not in DATASET_SPLITS.get(dataset, ()):
        raise ValueError(f"Unknown {dataset} split {split!r}")
    if dataset == "ami":
        split = split or "test"
        samples = list(iter_ami_meetings(split=split, limit=n))
    elif dataset == "librispeech":
        split = split or "dev-clean"
        samples = list(iter_librispeech(split=split, limit=n))
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    inputs = DiagnosticInputs(
        dataset,
        split,
        len(samples),
        *identify_inputs(
            "diarization" if dataset == "ami" else "asr", dataset, samples, split=split
        ),
    )
    print(f"Evaluating {len(samples)} samples...")
    with closing(ASREvaluationSession()) as session:
        rows = [evaluate_sample(sample, config, session=session) for sample in samples]

    aggregate: dict[str, Any] = {"num_samples": len(rows)}
    metrics = []
    for key in ("WER", "DER"):
        scores = [row[key] for row in rows if row[key] is not None]
        avg = sum(scores) / len(scores) if scores else None
        aggregate.update(
            {
                f"num_valid_{key.lower()}": len(scores),
                f"avg_{key}": avg,
                f"min_{key}": min(scores, default=None),
                f"max_{key}": max(scores, default=None),
            }
        )
        if key == "WER" or config.enable_diarization:
            metrics.append(
                metric(
                    key.lower(), avg, "fraction", len(scores), len(samples), "no_scored_references"
                )
            )

    observed = [r["asr"] for r in rows if "asr" in r]
    components = {}
    if config.enable_diarization:
        components["diarization"] = common_runtime(
            [r["diarization"] for r in rows if "diarization" in r]
        )
    result = inputs.result(
        "asr_diarization" if config.enable_diarization else "asr",
        "eval_asr_diarization",
        settings={
            "limit": n,
            "requested_device": requested_device or config.device,
            "requested": asr_settings(config),
            "observed": distinct_settings(observed),
            "speaker_alignment": "segments" if config.enable_diarization else None,
        },
        runtime=common_runtime(observed),
        components=components,
        metrics=metrics,
        errors=[f"{row['id']}: {row['error']}" for row in rows if row.get("error")],
    )
    return {
        "dataset": dataset,
        "split": split,
        "config": asr_settings(config),
        "timestamp": result.timestamp,
        "samples": rows,
        "aggregate": aggregate,
        "benchmark_result": result.to_dict(),
    }


def main(argv: list[str] | None = None) -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate ASR and diarization quality (local-only, no LLM)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        default="ami",
        choices=["ami", "librispeech"],
        help="Dataset to evaluate (default: ami)",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="AMI: test, dev, train, all. LibriSpeech: dev-clean, test-clean, dev-other, test-other.",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Number of samples to evaluate (default: all)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON file path (default: benchmarks/results/asr_diar_{dataset}.json)",
    )
    parser.add_argument(
        "--model",
        default="large-v3",
        help="Whisper model to use (default: large-v3)",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device to use (auto, cuda, cpu)",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum number of speakers (diarization hint)",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum number of speakers (diarization hint)",
    )

    args = parser.parse_args(argv)
    if args.split is not None and args.split not in DATASET_SPLITS[args.dataset]:
        parser.error(
            f"--split for {args.dataset} must be one of {', '.join(DATASET_SPLITS[args.dataset])}"
        )

    # Set default output path based on dataset
    if args.output is None:
        if args.dataset == "librispeech":
            split_suffix = f"_{args.split}" if args.split else "_dev-clean"
            args.output = Path(f"benchmarks/results/asr_librispeech{split_suffix}.json")
        else:
            args.output = Path(f"benchmarks/results/asr_diar_{args.dataset}.json")

    # Check dependencies
    if args.n is not None and args.n < 1:
        parser.error("--n must be positive")
    resolved = resolve_device(args.device)
    # Enable diarization only if dataset requires it (AMI) or explicitly requested
    enable_diarization = (
        args.dataset == "ami" or args.min_speakers is not None or args.max_speakers is not None
    )

    check_dependencies(enable_diarization)
    config = TranscriptionConfig(
        model=args.model,
        device=resolved.device,
        compute_type=resolved.compute_type,
        enable_diarization=enable_diarization,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )

    print("Configuration:")
    print(f"  Model: {config.model}")
    print(f"  Device: {config.device}")
    print(f"  Compute type: {config.compute_type}")
    print(f"  Diarization: {config.enable_diarization}")
    if config.min_speakers:
        print(f"  Min speakers: {config.min_speakers}")
    if config.max_speakers:
        print(f"  Max speakers: {config.max_speakers}")
    print()

    # Run evaluation
    results = evaluate_dataset(
        dataset=args.dataset,
        n=args.n,
        config=config,
        split=args.split,
        requested_device=args.device,
    )

    # Save results
    write_document(args.output, results)

    print(f"\n{'=' * 60}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 60}")
    print(f"Dataset: {results['dataset']}")
    print(f"Samples evaluated: {results['aggregate']['num_samples']}")
    if results["aggregate"].get("avg_WER") is not None:
        print(f"Average WER: {results['aggregate']['avg_WER']:.3f}")
        print(
            f"WER range: [{results['aggregate']['min_WER']:.3f}, {results['aggregate']['max_WER']:.3f}]"
        )
    if results["aggregate"].get("avg_DER") is not None:
        print(f"Average DER: {results['aggregate']['avg_DER']:.3f}")
        print(
            f"DER range: [{results['aggregate']['min_DER']:.3f}, {results['aggregate']['max_DER']:.3f}]"
        )
    print(f"\nResults written to: {args.output}")
    print(f"{'=' * 60}")

    measured = results["benchmark_result"]
    return int(
        bool(measured["samples_failed"]) or measured["receipt"]["measurement"] == "unavailable"
    )


if __name__ == "__main__":
    raise SystemExit(main())
