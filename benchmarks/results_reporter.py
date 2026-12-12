"""Render retained enrichment measurements. Never infer attribution for legacy rows."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.benchmark_audio_enrich import BenchmarkResult as EnrichmentRow
from transcription._file_io import atomic_text
from transcription.benchmark.results import BenchmarkResult

COLUMNS = (
    "timestamp",
    "duration_seconds",
    "config_mode",
    "device",
    "execution_time_seconds",
    "peak_memory_mb",
    "avg_memory_mb",
    "segments_processed",
    "segments_per_second",
    "time_per_segment_ms",
    "prosody_time_ms",
    "emotion_time_ms",
    "success_count",
    "failure_count",
    "success_rate",
    "measurement",
    "evidence",
    "run_id",
    "throughput",
    "rtf",
    "benchmark_result",
)


def _read(row: dict[str, Any], *, legacy: bool) -> dict[str, Any]:
    if legacy:
        if "benchmark_result" in row:
            raise ValueError("Cannot mix legacy rows and retained measurements")
        return {**row, "measurement": "unverified", "evidence": "unverified"}
    if not isinstance(row.get("benchmark_result"), dict):
        raise ValueError("Missing enrichment measurement")
    result = BenchmarkResult.from_dict(row["benchmark_result"])
    if EnrichmentRow.from_result(result).to_dict() != row:
        raise ValueError("Enrichment row disagrees with retained measurement")
    receipt = result.receipt
    assert receipt is not None
    metrics = {m.name: m.value for m in result.metrics}
    return {
        **row,
        "measurement": receipt.measurement,
        "evidence": receipt.evidence,
        "run_id": receipt.run_id,
        "throughput": metrics["throughput"],
        "rtf": metrics["rtf"],
    }


def _display(value: float | None) -> str:
    return f"{value:.4g}" if value is not None else "—"


def validated_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Check every saved row before reporting or comparing a suite."""
    info = data["benchmark_info"]
    version = info.get("format_version", 1)
    if version not in (1, 2):
        raise ValueError("Unknown enrichment report version")
    if not data["results"] or info["total_runs"] != len(data["results"]):
        raise ValueError("Missing or incomplete enrichment selection")
    rows = [_read(row, legacy=version == 1) for row in data["results"]]
    if version == 2 and len({row["run_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate enrichment run")
    return rows


class BenchmarkReporter:
    def __init__(self, results_file: Path):
        self.results_file = Path(results_file)
        self.output_dir = self.results_file.parent
        data = json.loads(self.results_file.read_text(encoding="utf-8"))
        self.benchmark_info = data["benchmark_info"]
        self.system_info = self.benchmark_info.get("system_info", {})
        self.results = data["results"]
        self.legacy = self.benchmark_info.get("format_version", 1) == 1
        self._rows = validated_rows(data)

    def _output(self, requested: Path | None, suffix: str) -> Path:
        path = requested or self.results_file.with_suffix(suffix)
        if path.resolve() == self.results_file.resolve():
            raise ValueError("Reports cannot replace their source")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def generate_csv_report(self, output_path: Path | None = None) -> Path:
        path = self._output(output_path, ".csv")
        with atomic_text(path) as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in self._rows:
                values = {key: row.get(key) for key in COLUMNS}
                for name in ("device", "duration_seconds", "config_mode"):
                    values[name] = row["config"][name]
                if row["segments_processed"]:
                    values["success_rate"] = (
                        f"{row['success_count'] / row['segments_processed']:.1%}"
                    )
                if not self.legacy:
                    values["benchmark_result"] = json.dumps(
                        row["benchmark_result"], allow_nan=False, separators=(",", ":")
                    )
                writer.writerow(values)
        return path

    def generate_markdown_report(self, output_path: Path | None = None) -> Path:
        path = self._output(output_path, ".md")
        lines = ["# Audio enrichment performance", ""]
        if self.legacy:
            lines.append(
                "Historical measurements are unverified. This source has no retained run identity."
            )
        else:
            lines += [
                "Synthetic audio. Timing covers one whole transcript pass including lazy model loading. "
                "The requested device applies to emotion. Prosody uses CPU.",
                "",
                "RTF is wall time divided by audio duration. Lower is faster. Speed is its reciprocal. "
                "Peak RSS means the largest sampled increase in resident process memory. "
                "A dash means no measurement.",
            ]
        lines.extend(
            [
                "",
                "| Audio (s) | Features | Requested | Complete | Wall (s) | RTF | Speed (×) | Peak RSS (MiB) | Status |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
            ]
        )
        for row in self._rows:
            cfg = row["config"]
            lines.append(
                f"| {cfg['duration_seconds']} | {cfg['config_mode']} | {cfg['device']} | "
                f"{row['success_count']}/{row['segments_processed']} | "
                f"{_display(row.get('execution_time_seconds'))} | {_display(row.get('rtf'))} | "
                f"{_display(row.get('throughput'))} | {_display(row.get('peak_memory_mb'))} | "
                f"{row['measurement']} |"
            )
        if not self.legacy:
            for row in self._rows:
                source = json.dumps(
                    row["benchmark_result"], allow_nan=False, ensure_ascii=False, indent=2
                )
                lines.extend(
                    [
                        "",
                        f"<details><summary>{row['run_id']} ({row['measurement']})</summary>",
                        "",
                        "```json",
                        source,
                        "```",
                        "",
                        "</details>",
                    ]
                )
        with atomic_text(path) as stream:
            stream.write("\n".join(lines) + "\n")
        return path

    def generate_all_reports(self) -> dict[str, Path]:
        return {"csv": self.generate_csv_report(), "markdown": self.generate_markdown_report()}


def generate_reports(results_file: Path) -> dict[str, Path]:
    return BenchmarkReporter(results_file).generate_all_reports()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_file", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--csv-only", action="store_true")
    mode.add_argument("--markdown-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        reporter = BenchmarkReporter(args.results_file)
        if not args.markdown_only:
            print(reporter.generate_csv_report())
        if not args.csv_only:
            print(reporter.generate_markdown_report())
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"Invalid enrichment report. {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
