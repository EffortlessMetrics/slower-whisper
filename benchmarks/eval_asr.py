"""Lightweight ASR WER harness.

Runs a small manifest of audio files through slower-whisper and computes WER
against provided reference transcripts.
"""

from __future__ import annotations

import argparse
import json
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transcription import TranscriptionConfig
from transcription.benchmark.asr_session import ASREvaluationSession
from transcription.benchmark.diagnostics import (
    DiagnosticInputs,
    asr_settings,
    common_runtime,
    distinct_settings,
    metric,
    observed_asr,
    write_markdown,
)
from transcription.benchmark.results import write_document
from transcription.benchmark.timing import duration_seconds

DEFAULT_MANIFEST = Path(__file__).parent / "data" / "asr" / "manifest.jsonl"

PROFILES: dict[str, dict[str, Any]] = {
    "call_center": {
        "model": "small",
        "device": "cpu",
        "compute_type": "int8",
        "language": "en",
        "vad_min_silence_ms": 400,
        "beam_size": 5,
    },
    "meeting": {
        "model": "medium",
        "device": "cpu",
        "compute_type": "int8",
        "language": "en",
        "vad_min_silence_ms": 600,
        "beam_size": 5,
    },
    "podcast": {
        "model": "large-v3",
        "language": None,
        "vad_min_silence_ms": 800,
        "beam_size": 5,
    },
}


@dataclass
class Sample:
    id: str
    audio_path: Path
    reference_text: str
    profile: str | None = None


def _normalize_text(text: str) -> str:
    import jiwer

    transform = jiwer.Compose(
        [
            jiwer.ToLowerCase(),
            jiwer.RemovePunctuation(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
        ]
    )
    return str(transform(text))


def compute_wer(reference: str, hypothesis: str) -> float:
    try:
        import jiwer
    except ImportError as exc:
        raise RuntimeError("WER requires jiwer. Install the dev extra.") from exc
    ref = _normalize_text(reference)
    hyp = _normalize_text(hypothesis)
    if not ref:
        raise ValueError("A reference must contain words")
    return float(jiwer.wer(ref, hyp))


def load_manifest(path: Path) -> list[Sample]:
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    samples: list[Sample] = []
    base = path.parent
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        audio_path = Path(row["audio_path"])
        if not audio_path.is_absolute():
            audio_path = (base / audio_path).resolve()
        samples.append(
            Sample(
                id=row.get("id") or audio_path.stem,
                audio_path=audio_path,
                reference_text=row.get("reference_text", ""),
                profile=row.get("profile"),
            )
        )
    return samples


def _transcript_text(transcript) -> str:
    return " ".join(seg.text for seg in transcript.segments)


def _config_for_profile(
    name: str | None,
    model: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
) -> TranscriptionConfig:
    if name and name != "default" and name not in PROFILES:
        raise ValueError("Unknown ASR profile")
    options = dict(PROFILES.get(name or "", {}))
    if model:
        options["model"] = model
    if device:
        options.update(device=device, compute_type=None)
    if compute_type:
        options["compute_type"] = compute_type
    return TranscriptionConfig(**options)


def run_eval(
    manifest_path: Path,
    profile: str | None = None,
    output_md: Path | None = None,
    output_json: Path | None = None,
    limit: int | None = None,
    *,
    model: str | None = None,
    device: str | None = None,
    compute_type: str | None = None,
) -> int:
    if limit is not None and limit < 1:
        raise ValueError("The sample limit must be positive")
    if output_md and output_json and output_md.resolve() == output_json.resolve():
        raise ValueError("JSON and Markdown require different paths")
    samples = load_manifest(manifest_path)[:limit]
    inputs = DiagnosticInputs.manifest(
        manifest_path, DEFAULT_MANIFEST, ((s.id, (s.audio_path,)) for s in samples)
    )
    rows: list[dict[str, Any]] = []
    errors = []
    observed = []
    settings = []
    with closing(ASREvaluationSession()) as session:
        for sample in samples:
            name = profile or sample.profile or "default"
            cfg = _config_for_profile(name, model, device, compute_type)
            settings.append({"profile": name, "requested": asr_settings(cfg)})
            try:
                if not sample.audio_path.is_file():
                    raise FileNotFoundError
                if not _normalize_text(sample.reference_text):
                    raise ValueError("Missing reference text")
                duration = duration_seconds(sample.audio_path)
                if duration <= 0:
                    raise ValueError("Missing audio")
                start = time.perf_counter()
                transcript = session.transcribe(sample.audio_path, cfg)
                elapsed = time.perf_counter() - start
                hyp_text = _transcript_text(transcript)
                wer = compute_wer(sample.reference_text, hyp_text)
                observed.append(observed_asr(transcript))
                settings[-1]["observed"] = observed[-1]
            except Exception as exc:
                errors.append(f"{sample.id}: {type(exc).__name__}")
                print(f"Could not evaluate {sample.id} ({type(exc).__name__})")
                continue
            rows.append(
                {
                    "id": sample.id,
                    "audio_path": str(sample.audio_path),
                    "profile": name,
                    "asr": observed[-1],
                    "reference_text": sample.reference_text,
                    "hypothesis_text": hyp_text,
                    "wer": wer,
                    "duration_sec": duration,
                    "runtime_sec": elapsed,
                }
            )

    counted = len(rows)
    avg_wer = sum(row["wer"] for row in rows) / counted if rows else None
    formatted = f"{avg_wer:.3f}" if avg_wer is not None else "unavailable"
    result = inputs.result(
        "asr",
        "eval_asr",
        settings={"limit": limit, "profiles": distinct_settings(settings)},
        errors=errors,
        runtime=common_runtime(observed),
        metrics=[metric("wer", avg_wer, "fraction", counted, inputs.count)],
    )
    print(f"Samples: {counted} | Avg WER: {formatted}")
    if output_json:
        payload = {"average_wer": avg_wer, "samples": rows, "benchmark_result": result.to_dict()}
        write_document(output_json, payload)

    if output_md:
        lines = [
            "# ASR Benchmark",
            "",
            f"- manifest: `{manifest_path}`",
            f"- samples: {counted}",
            f"- avg WER: {formatted}",
            "",
            "| id | WER | profile |",
            "| --- | --- | --- |",
        ]
        for row in rows:
            lines.append(f"| {row['id']} | {row['wer']:.3f} | {row['profile']} |")
        write_markdown(output_md, "\n".join(lines), result)
    return int(not counted or bool(errors))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ASR WER on a tiny manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to manifest JSONL (default: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--profile",
        choices=list(PROFILES.keys()) + ["default"],
        default="default",
        help="Named profile to use for decoding (default: default).",
    )
    parser.add_argument("--output-md", type=Path, default=None, help="Markdown report path.")
    parser.add_argument("--output-json", type=Path, default=None, help="JSON results path.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples.")
    parser.add_argument("--model", help="Override the ASR model across profiles")
    parser.add_argument(
        "--device", choices=["cpu", "cuda"], help="Override the device across profiles"
    )
    parser.add_argument("--compute-type", help="Override the compute type across profiles")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    profile_arg = None if args.profile == "default" else args.profile
    raise SystemExit(
        run_eval(
            manifest_path=args.manifest,
            profile=profile_arg,
            output_md=args.output_md,
            output_json=args.output_json,
            limit=args.limit,
            model=args.model,
            device=args.device,
            compute_type=args.compute_type,
        )
    )
