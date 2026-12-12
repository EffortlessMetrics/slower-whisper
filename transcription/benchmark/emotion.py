"""One decoded clip and one bound model selection for emotion evaluation."""

from __future__ import annotations

import math
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .diagnostics import metric
from .recordings import DIMENSIONS
from .results import BenchmarkMetric, BenchmarkResult
from .runner import BenchmarkRunner

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

    from .._emotion_source import EmotionSources
    from ..benchmarks import EvalSample
    from ..emotion import EmotionRecognizerLike


SAMPLE_RATE = 16000
# Project classifier synonyms onto the consensus vocabulary. Keep distinct human labels.
LABEL_MAP = {"disgust": "disgusted", "fear": "fearful", "calm": "neutral", "surprise": "surprised"}
RELATED_LABELS = {"excited": "happy", "frustrated": "angry"}


def _load(path: Path) -> np.ndarray:
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    mono: np.ndarray = audio[:, 0] if audio.shape[1] == 1 else audio.mean(axis=1)
    if not len(mono) or not np.isfinite(mono).all():
        raise ValueError("Invalid audio")
    if sr != SAMPLE_RATE:
        from librosa import resample

        mono = resample(mono, orig_sr=sr, target_sr=SAMPLE_RATE)
    return mono


def _score(value: Any) -> float:
    number = float(value)
    if not 0 <= number <= 1:
        raise ValueError("Invalid model score")
    return number


def observed_head(sources: EmotionSources, head: str) -> dict[str, str]:
    """Describe a checkpoint only after the corresponding inference succeeded."""
    source = sources.categorical if head == "categorical" else sources.dimensional
    if source is None:
        raise ValueError("Missing model identity")
    mixed = sources.device == "cuda" and os.getenv("SLOWER_WHISPER_EMOTION_AUTOMIXED", "1") == "1"
    return {
        "backend": "transformers",
        "device": sources.device,
        "model": source.name if source.revision else "local-checkpoint",
        "model_revision": source.fingerprint,
        "compute_type": "float16-autocast" if mixed else "float32",
    }


@dataclass
class EmotionSession:
    """Identify requested heads lazily, then keep their snapshots fixed for this run."""

    categorical: bool = True
    dimensional: bool = False
    device: str | None = None
    group_related: bool = False
    components: dict[str, dict[str, str]] = field(default_factory=dict, init=False)
    _sources: EmotionSources | None = field(default=None, init=False)
    _recognizer: EmotionRecognizerLike | None = field(default=None, init=False)
    _unavailable: bool = field(default=False, init=False)

    def settings(self) -> dict[str, Any]:
        return {
            "sample_rate": SAMPLE_RATE,
            "requested_device": self.device,
            "classifier_labels": LABEL_MAP if self.categorical else {},
            "grouped_labels": RELATED_LABELS if self.group_related else {},
        }

    def _get_model(self) -> EmotionRecognizerLike:
        if self._recognizer is None:
            from ..emotion import get_emotion_recognizer, identify_emotion_sources

            try:
                self._sources = identify_emotion_sources(
                    self.device, self.dimensional, self.categorical, None, None
                )
                self._recognizer = get_emotion_recognizer(sources=self._sources)
            except Exception:
                # An unavailable snapshot cannot be substituted for later rows in this run.
                self._unavailable = True
                raise
        return self._recognizer

    def _observed(self, head: str) -> None:
        assert self._sources is not None
        self.components[head] = observed_head(self._sources, head)

    def predict(self, sample: EvalSample) -> dict[str, dict[str, Any]]:
        reference = sample.reference_emotions[0] if sample.reference_emotions else None
        ratings = (sample.metadata or {}).get("ratings")
        if self.categorical and not reference:
            raise ValueError("Missing emotion reference")
        if self.dimensional and not ratings:
            raise ValueError("Missing dimensional reference")
        if self._unavailable:
            raise RuntimeError("Emotion model unavailable for this run")
        audio = _load(sample.require_audio())
        model = self._get_model()
        rows: dict[str, dict[str, Any]] = {}
        if self.categorical:
            assert reference is not None
            category = model.extract_emotion_categorical(audio, sr=SAMPLE_RATE)["categorical"]
            raw = category["primary"].strip().lower()
            if not raw:
                raise ValueError("Missing classifier label")
            predicted = LABEL_MAP.get(raw, raw)
            actual = reference.lower()
            if self.group_related:
                actual = RELATED_LABELS.get(actual, actual)
                predicted = RELATED_LABELS.get(predicted, predicted)
            rows["categorical"] = {
                "clip_id": sample.id,
                "reference": actual,
                "reference_original": reference,
                "predicted": predicted,
                "predicted_raw": raw,
                "confidence": _score(category["confidence"]),
                "all_scores": {k: _score(v) for k, v in category["all_scores"].items()},
                "correct": actual == predicted,
            }
            self._observed("categorical")
        if self.dimensional:
            values = model.extract_emotion_dimensional(audio, sr=SAMPLE_RATE)
            rows["dimensional"] = {
                "clip_id": sample.id,
                "reference": ratings,
                "predicted": {k: _score(values[k]["score"]) for k in DIMENSIONS},
                "predicted_levels": {k: values[k]["level"] for k in DIMENSIONS},
            }
            self._observed("dimensional")
        return rows


def classification(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute full-precision statistics in one pass over scored label pairs."""
    pairs = Counter((r["reference"], r["predicted"]) for r in rows)
    actual: Counter[str] = Counter()
    predicted: Counter[str] = Counter()
    matrix: dict[str, dict[str, int]] = {}
    for (ref, hyp), count in sorted(pairs.items()):
        actual[ref] += count
        predicted[hyp] += count
        matrix.setdefault(ref, {})[hyp] = count
    per_class = {}
    for label in sorted(actual.keys() | predicted.keys()):
        tp = pairs[label, label]
        per_class[label] = {
            "precision": tp / predicted[label] if predicted[label] else 0.0,
            "recall": tp / actual[label] if actual[label] else 0.0,
            "f1": 2 * tp / (actual[label] + predicted[label]),
            "support": actual[label],
        }
    n = len(rows)
    weighted = sum(values["f1"] * values["support"] for values in per_class.values())
    return {
        "n_samples": n,
        "confusion_matrix": matrix,
        "per_class_scores": per_class,
        "accuracy": sum(pairs[k, k] for k in actual) / n if n else None,
        "f1_weighted": weighted / n if n else None,
        "f1_macro": sum(v["f1"] for v in per_class.values()) / len(per_class) if n else None,
        "predictions": rows,
    }


def regression(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pearson correlation is undefined when either series has zero variance."""
    n = len(rows)
    report: dict[str, Any] = {"n_samples": n, "predictions": rows}
    for name in DIMENSIONS:
        observed = [row["reference"][name] for row in rows]
        estimates = [row["predicted"][name] for row in rows]
        errors = [ref - pred for ref, pred in zip(observed, estimates, strict=True)]
        correlation = None
        if n >= 2 and min(observed) != max(observed) and min(estimates) != max(estimates):
            from statistics import correlation as pearson

            correlation = pearson(observed, estimates)
        report[name] = {
            "mae": math.fsum(map(abs, errors)) / n if n else None,
            "rmse": math.sqrt(math.fsum(e * e for e in errors) / n) if n else None,
            "correlation": correlation,
        }
    return report


class EmotionBenchmarkRunner(BenchmarkRunner):
    """Standard CLI track, scored in percent on the ungrouped label set."""

    LABEL_MAP = LABEL_MAP
    _session: EmotionSession | None = None

    def run(self, limit: int | None = None, verbose: bool = False) -> BenchmarkResult:
        self._session = EmotionSession()
        self.options.update(self._session.settings())
        try:
            return super().run(limit, verbose)
        finally:
            self._session = None

    def evaluate_sample(self, sample: EvalSample) -> dict[str, Any]:
        if not sample.reference_emotions:
            return {"id": sample.id, "reason": "missing_reference"}
        from ..emotion import EMOTION_AVAILABLE

        if not EMOTION_AVAILABLE:
            return {"id": sample.id, "reason": "model_unavailable"}
        session = self._session or EmotionSession()
        row = session.predict(sample)["categorical"]
        self.runtime.update(session.components["categorical"])
        return {"id": sample.id, **row}

    def aggregate_metrics(self, sample_results: list[dict[str, Any]]) -> list[BenchmarkMetric]:
        rows = [r for r in sample_results if r.get("reference") and r.get("predicted")]
        scores = classification(rows)
        reason = (
            sample_results[0].get("reason", "missing_prediction")
            if sample_results
            else "no_samples"
        )
        return [
            metric(
                name,
                scores[name] * 100 if rows else None,
                "%",
                len(rows),
                len(sample_results),
                reason,
            )
            for name in ("accuracy", "f1_weighted")
        ]
