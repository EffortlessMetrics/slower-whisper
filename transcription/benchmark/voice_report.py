"""Replayable threshold selection and held-out results for opt-in speaker evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .._speaker_vectors import EmbeddingSpace
from .results import BenchmarkMetric, BenchmarkResult, content_digest
from .voice_manifest import CONDITIONS, VoiceEvaluationError
from .voice_scores import VoiceScores

PROTOCOL = "speaker-open-set-v1"
AGGREGATION = "equal-weight-unit-centroid-v1"
_DATASETS = {"synthetic": "synthetic_voices", "consented": "local_audio"}
_AT_THRESHOLD = (
    "verification_far",
    "verification_frr",
    "unknown_false_accept_rate",
    "known_rejection_rate",
    "known_misidentification_rate",
    "known_correct_accept_rate",
)


@dataclass
class TrialResults:
    """Aggregate distributions only. No query, recording or speaker identifiers."""

    development: VoiceScores
    conditions: dict[str, VoiceScores]

    def summary(self, max_far: float) -> dict[str, Any]:
        threshold = self.development.calibrate(max_far)
        test = VoiceScores(self.development.gallery_size)
        for name, table in self.conditions.items():
            if name not in CONDITIONS:
                raise VoiceEvaluationError("Unknown test condition.")
            test.include(table)
        held_out = test.describe(threshold)
        target_met = None
        if threshold is not None:
            target_met = held_out["at_threshold"]["unknown_false_accept_rate"] <= max_far
        return {
            "threshold": threshold,
            "held_out_target_met": target_met,
            "development": self.development.describe(threshold),
            "test": held_out,
            "test_by_condition": {k: v.decisions(threshold) for k, v in self.conditions.items()},
        }

    def distributions(self) -> dict[str, Any]:
        return {
            "development": self.development.to_dict(),
            "test_by_condition": {k: v.to_dict() for k, v in self.conditions.items()},
        }

    def report(self, result: BenchmarkResult) -> dict[str, Any]:
        summary = self.summary(result.config["max_unknown_far"])
        config = result.config
        gallery = self.development.gallery_size
        enrolled = config["enrollment_clips"]
        counts = {
            "enrollment": enrolled,
            "development": self.development.known + self.development.unknown,
            "test": summary["test"]["known_probes"] + summary["test"]["unknown_probes"],
        }
        if (
            type(enrolled) is not int
            or enrolled < gallery
            or type(config["gallery_size"]) is not int
            or config["gallery_size"] != gallery
            or self.development.known < gallery
            or summary["test"]["known_probes"] < gallery
            or content_digest(config["split_counts"]) != content_digest(counts)
            or type(result.samples_evaluated) is not int
            or result.samples_evaluated != counts["test"]
        ):
            raise VoiceEvaluationError("Inconsistent enrollment or probe counts.")
        if content_digest(config["development_threshold"]) != content_digest(summary["threshold"]):
            raise VoiceEvaluationError("Recorded threshold disagrees with the development scores.")
        if content_digest([asdict(m) for m in metrics(summary)]) != content_digest(
            [asdict(m) for m in result.metrics]
        ):
            raise VoiceEvaluationError(
                "Recorded measurements disagree with the score distributions."
            )
        body = {
            "format": PROTOCOL,
            "benchmark_result": result.to_dict(),
            "scores": self.distributions(),
            "summary": summary,
        }
        return {**body, "report_sha256": content_digest(body)}


def dataset_name(source: str) -> str:
    return _DATASETS[source]


def metrics(summary: dict[str, Any]) -> list[BenchmarkMetric]:
    """Measure held-out performance. The development operating point is configuration."""
    threshold = summary["threshold"]
    test = summary["test"]
    reason = "no_feasible_development_threshold" if threshold is None else None
    measurements = [
        BenchmarkMetric("verification_eer", test["verification_eer"], "fraction"),
        BenchmarkMetric("closed_set_top1", test["closed_set_top1"], "fraction"),
    ]
    for name in _AT_THRESHOLD:
        value = None if threshold is None else test["at_threshold"][name]
        measurements.append(BenchmarkMetric(name, value, "fraction", reason=reason))
    return measurements


def verify_evaluation(document: dict[str, Any]) -> None:
    """Recompute the development decision and all metrics without audio or model access."""
    try:
        if not isinstance(document, dict) or document["format"] != PROTOCOL:
            raise ValueError
        result = BenchmarkResult.from_dict(document["benchmark_result"])
        config = result.config
        space = EmbeddingSpace(**config["embedding_space"])
        runtime = config["runtime"]
        if (
            result.track != "speaker_identity"
            or result.split != "test"
            or result.dataset != dataset_name(config["source"])
            or config["protocol"] != PROTOCOL
            or config["aggregation"] != AGGREGATION
            or config["track"] != result.track
            or config["dataset"] != result.dataset
            or config["split"] != result.split
            or config["limit"] is not None
            or space.backend not in ("speechbrain", "resemblyzer")
            or runtime["device"] not in ("cpu", "cuda")
            or runtime["backend"] != space.backend
            or runtime["model"] != space.model
            or runtime["model_revision"] != space.revision
            or result.receipt is None
            or result.receipt.dataset_digest is None
            or result.receipt.manifest_digest is None
            or result.samples_failed
            or result.errors
        ):
            raise ValueError
        tables = document["scores"]
        trials = TrialResults(
            VoiceScores.from_dict(tables["development"]),
            {key: VoiceScores.from_dict(row) for key, row in tables["test_by_condition"].items()},
        )
        if content_digest(document) != content_digest(trials.report(result)):
            raise ValueError
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise VoiceEvaluationError(
            "The report does not reproduce from its retained scores and receipt."
        ) from exc
