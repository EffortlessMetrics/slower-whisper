"""Retained benchmark evidence and comparisons. Version 1 remains readable for reports."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from .results import BenchmarkReceipt, BenchmarkResult, content_digest, utc_now

BASELINE_SCHEMA_VERSION = 2
DEFAULT_REGRESSION_THRESHOLD = 0.10


@dataclass
class BaselineMetric:
    value: float
    unit: str = ""
    threshold: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.value):
            raise ValueError("A baseline requires a finite measurement")
        if self.threshold is not None:
            check_threshold(self.threshold)


def check_threshold(value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError("Regression thresholds must be finite nonnegative fractions")


@dataclass
class BaselineReceipt:
    """Legacy schema 1. Kept for readers, never minted during promotion."""

    tool_version: str
    model: str = ""
    device: str = ""
    compute_type: str = ""
    git_commit: str | None = None


def _promotable(result: BenchmarkResult) -> dict[str, BaselineMetric]:
    receipt = result.receipt
    if (
        not receipt
        or not receipt.dataset_digest
        or receipt.evidence == "unverified"
        or not result.samples_evaluated
        or result.samples_failed
    ):
        raise ValueError("Baseline requires an identified input selection and a successful run")
    if receipt.measurement == "simulated":
        raise ValueError("Simulated measurements cannot be promoted to a quality baseline")
    metrics = {
        item.name: BaselineMetric(item.value, item.unit)
        for item in result.metrics
        if item.value is not None
        and (item.measured_count is None or item.measured_count == result.samples_evaluated)
        and (item.total_count is None or item.total_count == result.samples_evaluated)
    }
    if not metrics:
        raise ValueError("No fully measured metric to promote")
    return metrics


@dataclass
class BaselineFile:
    """Schema 2 retains the complete result so its identity survives file moves."""

    schema_version: int
    track: str
    dataset: str
    created_at: str
    metrics: dict[str, BaselineMetric]
    receipt: BaselineReceipt | BenchmarkReceipt
    source_result: dict[str, Any] | None = None
    source_sha256: str | None = None

    def verify(self) -> None:
        if self.schema_version != BASELINE_SCHEMA_VERSION or not self.source_result:
            raise ValueError(
                "A legacy baseline has no retained source result. Re-run before promotion."
            )
        if content_digest(self.source_result) != self.source_sha256:
            raise ValueError("Baseline source digest mismatch")
        result = BenchmarkResult.from_dict(self.source_result)
        if (self.track, self.dataset, self.receipt) != (
            result.track,
            result.dataset,
            result.receipt,
        ):
            raise ValueError("Baseline receipt differs from the retained result")
        expected = _promotable(result)
        if self.metrics.keys() != expected.keys():
            raise ValueError("Baseline metric set differs from the retained result")
        for name, metric in self.metrics.items():
            if (metric.value, metric.unit) != (expected[name].value, expected[name].unit):
                raise ValueError("Baseline measurement differs from the retained result")
            if metric.threshold is not None:
                check_threshold(metric.threshold)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "schema_version": self.schema_version,
            "track": self.track,
            "dataset": self.dataset,
            "created_at": self.created_at,
            "metrics": {
                name: {k: v for k, v in asdict(m).items() if v is not None}
                for name, m in self.metrics.items()
            },
        }
        if self.schema_version == 1:
            data["receipt"] = asdict(self.receipt)
        else:
            self.verify()
            assert isinstance(self.receipt, BenchmarkReceipt)
            data.update(
                receipt=self.receipt.to_dict(),
                source_result=self.source_result,
                source_sha256=self.source_sha256,
            )
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BaselineFile:
        version = data.get("schema_version", 1)
        raw = data.get("receipt", {})
        receipt: BaselineReceipt | BenchmarkReceipt
        if version == 1:
            receipt = BaselineReceipt(
                tool_version=raw.get("tool_version", ""),
                model=raw.get("model", ""),
                device=raw.get("device", ""),
                compute_type=raw.get("compute_type", ""),
                git_commit=raw.get("git_commit"),
            )
        elif version == BASELINE_SCHEMA_VERSION:
            receipt = BenchmarkReceipt(**raw)
        else:
            raise ValueError("Unsupported baseline schema")
        baseline = cls(
            schema_version=version,
            track=data["track"],
            dataset=data["dataset"],
            created_at=data.get("created_at", ""),
            metrics={
                name: BaselineMetric(m["value"], m.get("unit", ""), m.get("threshold"))
                for name, m in data["metrics"].items()
            },
            receipt=receipt,
            source_result=data.get("source_result"),
            source_sha256=data.get("source_sha256"),
        )
        if version != 1:
            baseline.verify()
        return baseline


def create_baseline_from_result(
    result: BenchmarkResult, thresholds: dict[str, float] | None = None
) -> BaselineFile:
    """Promote a retained result. No system, version or git queries happen here."""
    document = result.to_dict()
    metrics = _promotable(result)
    for name, value in (thresholds or {}).items():
        if name not in metrics:
            raise ValueError(f"No fully measured metric named {name}")
        check_threshold(value)
        metrics[name].threshold = value
    assert result.receipt is not None
    return BaselineFile(
        BASELINE_SCHEMA_VERSION,
        result.track,
        result.dataset,
        utc_now(),
        metrics,
        result.receipt,
        document,
        content_digest(document),
    )


@dataclass
class ComparisonResult:
    metric_name: str
    current_value: float
    baseline_value: float
    regression: float
    threshold: float | None
    passed: bool
    unit: str = ""


@dataclass
class BaselineComparison:
    track: str
    dataset: str
    baseline_created_at: str
    comparison_timestamp: str
    results: list[ComparisonResult]
    overall_passed: bool
    mode: Literal["report", "gate"]
    reasons: list[str] = field(default_factory=list)
    current_result: dict[str, Any] | None = None
    baseline_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["results"] = [
            {
                "metric": r.metric_name,
                "current": r.current_value,
                "baseline": r.baseline_value,
                "regression": r.regression if math.isfinite(r.regression) else None,
                "threshold": r.threshold,
                "passed": r.passed,
                "unit": r.unit,
            }
            for r in self.results
        ]
        return data


def _higher_is_better(name: str) -> bool:
    return name in {
        "throughput",
        "segments_per_second",
        "accuracy",
        "speaker_count_accuracy",
        "closed_set_top1",
        "known_correct_accept_rate",
        "enriched_win_rate",
        "f1_weighted",
        "f1_macro",
        "faithfulness",
        "coverage",
        "clarity",
    } or name.endswith(("_f1", "_accuracy", "_precision", "_recall", "_correlation"))


def metric_change(name: str, before: float, after: float) -> float:
    """Orient the difference so that a positive change represents regression."""
    return (after - before) * (-1 if _higher_is_better(name) else 1)


def compare_with_baseline(
    result: BenchmarkResult,
    baseline: BaselineFile,
    mode: Literal["report", "gate"] = "report",
    default_threshold: float = DEFAULT_REGRESSION_THRESHOLD,
    *,
    metric_names: frozenset[str] | None = None,
) -> BaselineComparison:
    """Compare all reference metrics by default. An explicit subset is always required in full."""
    document = result.to_dict()
    check_threshold(default_threshold)
    reasons = []
    if (result.track, result.dataset) != (baseline.track, baseline.dataset):
        reasons.append("track or dataset mismatch")
    if not result.samples_evaluated or result.samples_failed:
        reasons.append("empty or failed run")
    if baseline.schema_version == 1:
        reasons.append("unverified legacy baseline")
    else:
        baseline.verify()
        assert isinstance(baseline.receipt, BenchmarkReceipt) and result.receipt is not None
        assert baseline.source_result is not None
        if baseline.source_result["samples_evaluated"] != result.samples_evaluated:
            reasons.append("evaluated sample count mismatch")
        for key in ("split", "dataset_digest", "manifest_digest", "evidence", "config_hash"):
            if getattr(baseline.receipt, key) != getattr(result.receipt, key):
                reasons.append(f"{key} mismatch")
    required = baseline.metrics.keys() if metric_names is None else metric_names
    comparisons = []
    for metric in result.metrics:
        if metric.name not in required:
            continue
        ref = baseline.metrics.get(metric.name)
        if not ref or metric.value is None:
            continue
        if ref.unit != metric.unit:
            reasons.append(f"{metric.name} unit mismatch")
            continue
        if (
            metric.measured_count is not None and metric.measured_count != result.samples_evaluated
        ) or (metric.total_count is not None and metric.total_count != result.samples_evaluated):
            reasons.append(f"{metric.name} coverage incomplete")
            continue
        change = metric_change(metric.name, ref.value, metric.value)
        if ref.value:
            regression = change / abs(ref.value)
        else:
            regression = math.copysign(math.inf, change) if change else 0.0
        threshold = default_threshold if ref.threshold is None else ref.threshold
        check_threshold(threshold)
        comparisons.append(
            ComparisonResult(
                metric.name,
                metric.value,
                ref.value,
                regression,
                threshold,
                regression <= threshold,
                metric.unit,
            )
        )
    missing = required - {r.metric_name for r in comparisons}
    if missing:
        reasons.append("missing measurements for " + ", ".join(sorted(missing)))
    if not comparisons:
        reasons.append("no comparable metrics")
    return BaselineComparison(
        result.track,
        result.dataset,
        baseline.created_at,
        utc_now(),
        comparisons,
        not reasons and all(r.passed for r in comparisons),
        mode,
        reasons,
        document,
        baseline.source_sha256,
    )
