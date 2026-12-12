"""Compare speaker-aware summaries. Provider calls require an explicit model option."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transcription.benchmark.diagnostics import DiagnosticInputs, metric, write_markdown
from transcription.benchmark.results import BenchmarkResult, content_digest, write_document
from transcription.benchmark.speaker_utility import (
    SUMMARY_INSTRUCTIONS,
    MissingProviderKey,
    Sample,
    SpeakerComparison,
    judge_pair,
    summarize_baseline,
    summarize_enriched,
)
from transcription.writers import transcript_from_dict

__all__ = [
    "SUMMARY_INSTRUCTIONS",
    "Sample",
    "load_samples",
    "summarize_baseline",
    "summarize_enriched",
    "judge_pair",
    "run_eval",
    "main",
]

DEFAULT_SAMPLES = Path(__file__).resolve().parent / "data" / "speaker_analytics_samples.jsonl"


def _read_samples(path: Path, limit: int | None) -> tuple[list[Sample], str]:
    """Hash the complete manifest, but only parse rows in the selected prefix."""
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    digest = hashlib.sha256()
    samples: list[Sample] = []
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            if (limit is not None and len(samples) >= limit) or not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get("transcript_path"), str):
                raise ValueError("Expected a transcript_path")
            samples.append(
                Sample(
                    str((path.parent / row["transcript_path"]).resolve()),
                    row["reference_summary"],
                    row.get("speaker_labels"),
                )
            )
    return samples, digest.hexdigest()


def load_samples(path: Path) -> list[Sample]:
    """Resolve paths against the JSONL file, independently of the current directory."""
    return _read_samples(path, None)[0]


def _judge_name(result: BenchmarkResult) -> str:
    judge = result.config.get("components", {}).get("judge", {})
    return str(judge.get("model") or judge.get("backend") or judge.get("provider") or "unavailable")


def _write_report(
    path: Path, result: BenchmarkResult, rows: list[dict[str, Any]], count: int
) -> None:
    rate = result.metrics[0].value
    lines = [
        "# Speaker analytics evaluation",
        "",
        f"Scored {len(rows)} of {count} selected conversations.",
        f"Judge `{_judge_name(result)}`.",
        f"Enriched win rate {rate:.1%}." if rate is not None else "No measured win rate.",
        "",
        "| Transcript | Winner |",
        "| --- | --- |",
    ]
    for row in rows:
        name = row["transcript"].replace("|", r"\|").replace("\n", " ")
        lines.append(f"| {name} | {row['winner']} |")
    write_markdown(path, "\n".join(lines), result)


def run_eval(
    samples: Iterable[Sample],
    llm_model: str | None = None,
    judge_model: str | None = None,
    limit: int | None = None,
    output_json: Path | None = None,
    output_md: Path | None = None,
    *,
    _manifest: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    """Compare only the requested inputs. Ad hoc iterables have no trusted manifest."""
    if limit is not None and limit < 0:
        raise ValueError("Sample limit cannot be negative")
    if output_json and output_md and output_json.resolve() == output_md.resolve():
        raise ValueError("Report paths must differ")
    outputs = {path.resolve() for path in (output_json, output_md) if path}
    if _manifest and _manifest[0].resolve() in outputs:
        raise ValueError("A report would overwrite the selection")
    policy = SpeakerComparison(llm_model, judge_model)
    selected = []
    rows = []
    errors = []
    for index, sample in enumerate(islice(samples, limit)):
        path = Path(sample.transcript_path)
        if outputs and path.resolve() in outputs:
            raise ValueError("A report would overwrite a transcript")
        digest = None
        try:
            source = path.read_bytes()
            digest = hashlib.sha256(source).hexdigest()
            transcript = transcript_from_dict(json.loads(source))
            comparison = policy.compare(sample, transcript, index)
            rows.append({"transcript": path.name, **comparison})
        except MissingProviderKey:
            errors.append(f"Sample {index + 1}: missing OPENAI_API_KEY")
        except Exception as exc:
            # Request errors may contain private transcript or reference text.
            errors.append(f"Sample {index + 1}: {type(exc).__name__}")
        selected.append(content_digest([digest, sample.reference_summary, sample.speaker_labels]))

    smoke = _manifest is not None and _manifest[0].resolve() == DEFAULT_SAMPLES.resolve()
    inputs = DiagnosticInputs(
        "smoke" if smoke else ("local_manifest" if _manifest else "local_transcripts"),
        "smoke" if smoke else "local",
        len(selected),
        content_digest(selected) if selected else None,
        _manifest[1] if _manifest else None,
    )
    wins = Counter(row["winner"] for row in rows)
    total = len(rows)
    runtime, components = policy.runtime()
    result = inputs.result(
        "semantic",
        "speaker_utility",
        settings=policy.settings(limit),
        metrics=[
            metric(
                "enriched_win_rate",
                wins["enriched"] / total if total else None,
                "fraction",
                total,
                inputs.count,
                "no_comparisons",
            )
        ],
        errors=errors,
        runtime=runtime,
        components=components,
    )
    data = {
        "wins": dict(wins),
        "total": total,
        "selected": inputs.count,
        "results": rows,
        "benchmark_result": result.to_dict(),
    }
    if output_json:
        write_document(output_json, data)
    if output_md:
        _write_report(output_md, result, rows, inputs.count)
    print(f"Scored {total}/{inputs.count}. Judge {_judge_name(result)}")
    if total:
        for name in ("enriched", "baseline", "tie"):
            print(f"- {name}: {wins[name]} ({100 * wins[name] / total:.1f}%)")
    for error in errors[:5]:
        print(error, file=sys.stderr)
    return data


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES, help="JSONL input file")
    parser.add_argument("--llm-model", help="Send summary prompts to this OpenAI model")
    parser.add_argument(
        "--judge-model",
        help="Send both candidates and reference to OpenAI (defaults to --llm-model)",
    )
    parser.add_argument("--limit", type=int, help="Maximum conversations to score")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        samples, digest = _read_samples(args.samples, args.limit)
        report = run_eval(
            samples,
            llm_model=args.llm_model,
            judge_model=args.judge_model,
            limit=args.limit,
            output_json=args.output_json,
            output_md=args.output_md,
            _manifest=(args.samples, digest),
        )
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(
            f"Speaker evaluation failed ({type(exc).__name__}). Check inputs and report paths.",
            file=sys.stderr,
        )
        return 1
    return 0 if report["total"] and report["total"] == report["selected"] else 1


if __name__ == "__main__":
    sys.exit(main())
