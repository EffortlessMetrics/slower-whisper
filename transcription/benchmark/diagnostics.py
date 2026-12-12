"""Preserve detailed evaluator output alongside a single canonical benchmark result."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .._file_io import atomic_text
from ..receipt import validate_receipt
from .inputs import file_digest, identify_inputs
from .manifests import load_manifest, manifest_location
from .results import BenchmarkMetric, BenchmarkResult, content_digest

if TYPE_CHECKING:
    from ..benchmarks import EvalSample
    from ..config import TranscriptionConfig
    from ..models import Transcript


@dataclass(frozen=True)
class DiagnosticInputs:
    """The selected bytes, in evaluation order, recorded before loading a model."""

    dataset: str
    split: str
    count: int
    dataset_digest: str | None
    manifest_digest: str | None = None

    @classmethod
    def selection(
        cls,
        track: str,
        dataset: str,
        split: str,
        samples: list[EvalSample],
        *,
        include_ratings: bool = False,
    ) -> DiagnosticInputs:
        """Keep standalone staged evaluations subject to the catalog's manifest contract."""
        manifest = manifest_location(track, dataset, split)
        if manifest and manifest.is_file():
            load_manifest(manifest)
        return cls(
            dataset,
            split,
            len(samples),
            *identify_inputs(track, dataset, samples, split=split, include_ratings=include_ratings),
        )

    @classmethod
    def manifest(
        cls, path: Path, bundled: Path, files: Iterable[tuple[str, tuple[Path, ...]]]
    ) -> DiagnosticInputs:
        manifest = file_digest(path)
        if not manifest:
            raise FileNotFoundError(path)
        identifiers = set()
        selected = []
        for name, paths in files:
            if not isinstance(name, str) or not name.strip() or name in identifiers:
                raise ValueError("Expected unique, nonempty sample identifiers")
            identifiers.add(name)
            selected.append((name, [file_digest(p) for p in paths]))
        # A custom manifest can describe either speech or generated fixtures.
        # Identical JSONL in another folder may resolve to completely different audio.
        smoke = path.resolve() == bundled.resolve()
        return cls(
            "smoke" if smoke else "local_manifest",
            "smoke" if smoke else "local",
            len(selected),
            content_digest(selected) if selected else None,
            manifest,
        )

    def result(
        self,
        track: str,
        evaluator: str,
        *,
        settings: dict[str, Any],
        metrics: list[BenchmarkMetric],
        errors: list[str],
        runtime: dict[str, str],
        components: dict[str, dict[str, str]] | None = None,
    ) -> BenchmarkResult:
        config: dict[str, Any] = {"evaluator": evaluator, "settings": settings, "runtime": runtime}
        if track == "semantic" and settings.get("mode") is not None:
            config["mode"] = settings["mode"]
        if components:
            config["components"] = components
        return BenchmarkResult(
            track=track,
            dataset=self.dataset,
            split=self.split,
            samples_evaluated=self.count - len(errors),
            samples_failed=len(errors),
            metrics=metrics,
            errors=errors,
            config=config,
            dataset_digest=self.dataset_digest,
            manifest_digest=self.manifest_digest,
        )


def metric(
    name: str,
    value: float | None,
    unit: str,
    measured: int,
    total: int,
    reason: str = "not_measured",
) -> BenchmarkMetric:
    """Distinguish a measured zero from missing or partially covered observations."""
    return BenchmarkMetric(
        name,
        value,
        unit,
        measured_count=measured if value is not None else 0,
        total_count=total,
        reason=reason if value is None else None,
    )


def asr_settings(config: TranscriptionConfig) -> dict[str, Any]:
    """Retain model settings, excluding the configuration loader's bookkeeping."""
    return {key: value for key, value in asdict(config).items() if not key.startswith("_")}


def observed_asr(transcript: Transcript) -> dict[str, Any]:
    """Project the selected runtime without using machine capability or requested settings."""
    receipt = (transcript.meta or {}).get("receipt")
    if not isinstance(receipt, dict) or validate_receipt(receipt):
        return {}
    fields = ("model", "backend", "model_revision", "device", "compute_type", "model_load_attempts")
    return {key: receipt[key] for key in fields if receipt.get(key)}


def distinct_settings(observed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Retain configurations in first-seen order, including distinct fallback paths."""
    unique: dict[str, dict[str, Any]] = {}
    for item in observed:
        unique.setdefault(json.dumps(item, sort_keys=True, allow_nan=False), item)
    return list(unique.values())


def common_runtime(observed: list[dict[str, Any]]) -> dict[str, str]:
    """Keep only facts shared by every observation. Per-profile details stay in config."""
    if not observed:
        return {}
    return {
        key: value
        for key, value in observed[0].items()
        if key in {"backend", "provider", "model", "model_revision", "device", "compute_type"}
        and isinstance(value, str)
        and value
        and all(item.get(key) == value for item in observed)
    }


def write_markdown(path: Path, body: str, result: BenchmarkResult) -> None:
    """Make a Markdown-only report independently readable, using the JSON run's identity."""
    source = json.dumps(result.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
    assert result.receipt is not None
    receipt = result.receipt
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(path) as stream:
        stream.write(body.rstrip() + "\n\n")
        stream.write(
            f"Run `{receipt.run_id}`. Evidence `{receipt.evidence}`, measurement `{receipt.measurement}`.\n\n"
        )
        stream.write("<details><summary>Benchmark result</summary>\n\n")
        stream.write(f"```json\n{source}\n```\n\n</details>\n")


def read_diarization_report(path: Path, *, backend: str) -> BenchmarkResult:
    """Accept a complete smoke report only when the claimed aggregate matches the receipt."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = BenchmarkResult.from_dict(payload["benchmark_result"])
    receipt = result.receipt
    expected = "simulated" if backend == "stub" else "measured"
    if (
        result.track != "diarization"
        or not receipt
        or receipt.backend != backend
        or receipt.measurement != expected
        or receipt.evidence != "synthetic_smoke"
        or not receipt.dataset_digest
        or not receipt.manifest_digest
        or receipt.manifest_digest != payload["manifest_hash"]
        or not result.samples_evaluated
        or result.samples_failed
    ):
        raise ValueError("Incomplete or mismatched diarization evidence")
    scores = {item.name: item.value for item in result.metrics}
    aggregate = payload["aggregate"]
    rows = payload["results"]
    if len(rows) != result.samples_evaluated or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Diarization rows do not match the selected sample count")
    values = []
    correct = 0
    for row in rows:
        value = row["der"]["value"]
        count = row["speaker_count"]
        reference = row["expected_speaker_count"]
        if (
            row.get("error")
            or type(value) not in (int, float)
            or not math.isfinite(value)
            or value < 0
            or type(count) is not int
            or count < 0
            or type(reference) is not int
            or reference < 1
            or row["speaker_count_delta"] != count - reference
        ):
            raise ValueError("Missing or invalid measurement in diarization rows")
        values.append(value)
        correct += count == reference
    if (
        aggregate["num_samples"] != result.samples_evaluated
        or aggregate["num_with_der"] != result.samples_evaluated
        or aggregate["avg_der"] != sum(values) / len(rows)
        or aggregate["speaker_count_accuracy"] != correct / len(rows)
        or aggregate["avg_der"] != scores["der"]
        or aggregate["speaker_count_accuracy"] != scores["speaker_count_accuracy"]
        or any(
            item.value is None
            or item.measured_count != result.samples_evaluated
            or item.total_count != result.samples_evaluated
            or item.unit != "fraction"
            for item in result.metrics
        )
    ):
        raise ValueError("Diarization aggregate differs from the measured results")
    return result
