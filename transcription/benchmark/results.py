"""One persistence contract for benchmark results. Never use the caller's checkout for identity."""

from __future__ import annotations

import hashlib
import json
from dataclasses import InitVar, asdict, dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from .._file_io import atomic_text
from ..build_info import get_build_id
from ..ids import is_valid_run_id
from ..receipt import (
    compute_config_hash,
    generate_run_id,
    get_git_commit,
    get_tool_version,
    normalize_config,
)

RESULT_SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds").replace("+00:00", "Z")


def content_digest(value: Any) -> str:
    """Full SHA-256 for retained result documents and input selection."""
    data = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(data.encode()).hexdigest()


def write_document(path: Path, document: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(path) as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


@dataclass
class BenchmarkMetric:
    """None indicates an unavailable measurement. A real zero is a measurement."""

    name: str
    value: float | None
    unit: str = ""
    description: str = ""
    measured_count: int | None = None
    total_count: int | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.value is None and not self.reason:
            self.reason = "not_measured"


@dataclass(frozen=True)
class BenchmarkReceipt:
    """One run, including evidence type and only the runtime facts actually observed."""

    tool_version: str
    config_hash: str = ""
    git_commit: str | None = None
    mode: str | None = None
    schema_version: int = RESULT_SCHEMA_VERSION
    run_id: str = field(default_factory=generate_run_id)
    created_at: str = field(default_factory=utc_now)
    build_id: str | None = None
    track: str = ""
    dataset: str = ""
    split: str = ""
    dataset_digest: str | None = None
    manifest_digest: str | None = None
    evidence: str = "unverified"
    measurement: str = "unavailable"
    backend: str | None = None
    provider: str | None = None
    model: str | None = None
    model_revision: str | None = None
    device: str | None = None
    compute_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}

    def stable_projection(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.to_dict().items()
            if key not in {"run_id", "created_at"}
        }


def evidence_type(dataset: str, digest: str | None) -> str:
    if dataset in {"local_manifest", "local_audio", "local_transcripts"}:
        # A file digest identifies bytes. It cannot establish their origin.
        return "unverified"
    if dataset in {"smoke", "smoke_tones", "synthetic_voices"}:
        return "synthetic_smoke"
    if dataset.endswith("_smoke"):
        return "smoke"
    return "dataset" if digest else "unverified"


def _status(
    metrics: list[BenchmarkMetric], evaluated: int, failed: int, config: dict[str, Any]
) -> str:
    if failed:
        return "invalidated"
    if not evaluated or not any(m.value is not None for m in metrics):
        return "unavailable"
    components = config.get("components", {})
    if config.get("runtime", {}).get("backend") == "stub" or (
        isinstance(components, dict)
        and any(
            isinstance(component, dict) and component.get("backend") == "stub"
            for component in components.values()
        )
    ):
        return "simulated"
    if any(
        m.value is None
        or (
            m.measured_count is not None
            and m.total_count is not None
            and m.measured_count < m.total_count
        )
        for m in metrics
    ):
        return "partial"
    return "measured"


def build_benchmark_receipt(
    track: str,
    dataset: str,
    split: str,
    config: dict[str, Any],
    *,
    metrics: list[BenchmarkMetric],
    evaluated: int,
    failed: int,
    dataset_digest: str | None = None,
    manifest_digest: str | None = None,
) -> BenchmarkReceipt:
    return BenchmarkReceipt(
        tool_version=get_tool_version(),
        git_commit=get_git_commit(),
        build_id=get_build_id(),
        track=track,
        dataset=dataset,
        split=split,
        config_hash=compute_config_hash(config),
        dataset_digest=dataset_digest,
        manifest_digest=manifest_digest,
        evidence=evidence_type(dataset, dataset_digest),
        measurement=_status(metrics, evaluated, failed, config),
        mode=config.get("mode") if track == "semantic" else None,
        **config.get("runtime", {}),
    )


@lru_cache(maxsize=1)
def _validator() -> Any:
    from jsonschema import Draft7Validator, FormatChecker

    path = Path(__file__).resolve().parents[1] / "schemas" / "benchmark-result-v1.schema.json"
    return Draft7Validator(
        json.loads(path.read_text(encoding="utf-8")), format_checker=FormatChecker()
    )


@dataclass
class BenchmarkResult:
    """New in-memory results obtain one run ID. Reading never mints missing provenance."""

    track: str
    dataset: str
    split: str
    samples_evaluated: int
    samples_failed: int
    metrics: list[BenchmarkMetric]
    timestamp: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    system_info: dict[str, Any] = field(default_factory=dict)
    receipt: BenchmarkReceipt | None = None
    dataset_digest: InitVar[str | None] = None
    manifest_digest: InitVar[str | None] = None

    def __post_init__(self, dataset_digest: str | None, manifest_digest: str | None) -> None:
        self.config = normalize_config(self.config)
        if self.receipt is None:
            self.receipt = build_benchmark_receipt(
                self.track,
                self.dataset,
                self.split,
                self.config,
                metrics=self.metrics,
                evaluated=self.samples_evaluated,
                failed=self.samples_failed,
                dataset_digest=dataset_digest,
                manifest_digest=manifest_digest,
            )
        elif dataset_digest is not None or manifest_digest is not None:
            raise ValueError("Cannot replace the inputs of an existing receipt")
        if not self.timestamp:
            self.timestamp = self.receipt.created_at

    def _check(self) -> None:
        receipt = self.receipt
        if receipt is None or not is_valid_run_id(receipt.run_id):
            raise ValueError("Missing or invalid benchmark receipt")
        if (self.track, self.dataset, self.split) != (
            receipt.track,
            receipt.dataset,
            receipt.split,
        ):
            raise ValueError("Receipt does not describe these benchmark inputs")
        if compute_config_hash(self.config) != receipt.config_hash:
            raise ValueError("Benchmark configuration hash mismatch")
        if evidence_type(self.dataset, receipt.dataset_digest) != receipt.evidence:
            raise ValueError("Incorrect benchmark evidence type")
        if (
            _status(self.metrics, self.samples_evaluated, self.samples_failed, self.config)
            != receipt.measurement
        ):
            raise ValueError("Measurement status disagrees with benchmark results")
        if receipt.mode != (self.config.get("mode") if self.track == "semantic" else None):
            raise ValueError("Unexpected benchmark mode")
        runtime = self.config.get("runtime", {})
        for key in ("model", "model_revision", "device", "compute_type", "provider", "backend"):
            if runtime.get(key) != getattr(receipt, key):
                raise ValueError("Receipt disagrees with resolved runtime")
        if len({m.name for m in self.metrics}) != len(self.metrics):
            raise ValueError("Duplicate metric name")
        for metric in self.metrics:
            count = metric.measured_count
            total = metric.total_count
            if (
                (metric.value is None and (not metric.reason or count))
                or (metric.value is not None and (count == 0 or not self.samples_evaluated))
                or (count is not None and total is not None and count > total)
            ):
                raise ValueError("Inconsistent benchmark metric coverage")

    def to_dict(self) -> dict[str, Any]:
        self._check()
        assert self.receipt is not None
        data = asdict(self)
        data["schema_version"] = RESULT_SCHEMA_VERSION
        data["receipt"] = self.receipt.to_dict()
        _validate(data)
        return data

    def write(self, path: Path) -> None:
        write_document(path, self.to_dict())

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BenchmarkResult:
        _validate(data)
        args = dict(data)
        args.pop("schema_version")
        args["receipt"] = BenchmarkReceipt(**data["receipt"])
        args["metrics"] = [BenchmarkMetric(**item) for item in data["metrics"]]
        result = cls(**args)
        result._check()
        return result


def _validate(data: dict[str, Any]) -> None:
    # JSON Schema treats NaN and infinities as numbers. Strict JSON forbids both.
    json.dumps(data, allow_nan=False)
    error = next(_validator().iter_errors(data), None)
    if error:
        raise ValueError(f"Invalid benchmark result at {error.json_path}: {error.message}")
