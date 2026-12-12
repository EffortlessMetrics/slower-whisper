"""Semantic benchmark selection, tag scoring and optional judged summaries."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..benchmarks import EvalSample, benchmark_fixtures
from ..llm_provider import LLMProviderConfigError, LLMProviderDependencyError
from ..semantic import KeywordSemanticAnnotator
from .results import BenchmarkMetric, BenchmarkResult
from .runner import BenchmarkRunner
from .semantic_metrics import compute_action_metrics, compute_risk_metrics, compute_topic_f1
from .summary import SCORES, EvaluationModel, prompt_settings, summary_model

if TYPE_CHECKING:
    from ..models import Transcript

logger = logging.getLogger(__name__)
MAX_CONTEXT = 8000

# Type alias for semantic evaluation mode
SemanticMode = Literal["tags", "summary", "both"]


class SemanticBenchmarkRunner(BenchmarkRunner):
    """Benchmark runner for semantic annotation evaluation.

    Evaluates semantic tagging (deterministic, CI-friendly) and/or
    LLM-based summary quality (requires ANTHROPIC_API_KEY).

    Args:
        track: Benchmark track name
        dataset: Dataset to evaluate on
        split: Dataset split (train/dev/test)
        mode: Evaluation mode - "tags" (deterministic), "summary" (LLM), or "both"
    """

    def __init__(
        self,
        track: str,
        dataset: str,
        split: str = "test",
        mode: SemanticMode = "tags",
        llm_delay_s: float = 0.0,
    ):
        super().__init__(track, dataset, split)
        self.mode = mode
        self.llm_delay_s = max(0.0, float(llm_delay_s))
        self.options.update(mode=self.mode, llm_delay_s=self.llm_delay_s)
        if self.mode in ("both", "summary"):
            self.options.update(
                summary_model=summary_model(), max_summary_chars=MAX_CONTEXT, **prompt_settings()
            )
        self._model: EvaluationModel | None = None
        self._annotator = KeywordSemanticAnnotator()
        # Gold labels are in project's benchmarks/gold/semantic directory
        self._gold_dir = self._get_gold_dir()
        # Directory containing sample transcript JSON files with proper segments
        self._samples_dir = self._get_samples_dir()

    def _reference_dirs(self) -> tuple[Path, ...]:
        return (self._gold_dir, self._samples_dir) if self.mode in ("tags", "both") else ()

    def _get_gold_dir(self) -> Path:
        """Get the directory containing gold semantic labels.

        Returns the gold directory from benchmarks/gold/semantic/ in the project
        (version-controlled test fixtures, not cache data).
        """
        return benchmark_fixtures() / "gold" / "semantic"

    def _get_samples_dir(self) -> Path:
        """Get the directory containing sample transcript JSON files.

        Returns the samples directory from benchmarks/data/speaker_analytics_samples/
        which contains properly segmented transcript JSON files for evaluation.
        """
        # Project root's benchmarks/data/speaker_analytics_samples directory
        return benchmark_fixtures() / "data" / "speaker_analytics_samples"

    def _load_gold_labels(self, meeting_id: str) -> dict[str, Any] | None:
        """Load gold labels from benchmarks/gold/semantic/{meeting_id}.json if exists."""
        gold_path = self._gold_dir / f"{meeting_id}.json"
        if gold_path.exists():
            try:
                with open(gold_path) as f:
                    data: dict[str, Any] = json.load(f)
                    return data
            except (json.JSONDecodeError, OSError) as e:
                logger.warning(f"Failed to load gold labels from {gold_path}: {e}")
        return None

    def _load_transcript_json(self, meeting_id: str) -> Transcript | None:
        """Load transcript from JSON file if available.

        Attempts to load from benchmarks/data/speaker_analytics_samples/{meeting_id}.json.
        Falls back to None if not available, in which case _evaluate_tags will
        create a synthetic single-segment transcript.

        Args:
            meeting_id: The meeting/sample identifier

        Returns:
            Transcript object if JSON file exists and is valid, None otherwise
        """
        from ..writers import load_transcript_from_json

        transcript_path = self._samples_dir / f"{meeting_id}.json"
        if transcript_path.exists():
            try:
                return load_transcript_from_json(transcript_path)
            except (json.JSONDecodeError, OSError, KeyError) as e:
                logger.warning(f"Failed to load transcript from {transcript_path}: {e}")
        return None

    def _not_measured_tags(self, reason: str) -> dict[str, Any]:
        """Return a tags result dict with all metrics set to None."""
        return {
            "topic_precision": None,
            "topic_recall": None,
            "topic_f1": None,
            "risk_precision": None,
            "risk_recall": None,
            "risk_f1": None,
            "action_precision": None,
            "action_recall": None,
            "action_f1": None,
            "tags_reason": reason,
        }

    def _evaluate_tags(self, sample: EvalSample, gold: dict[str, Any] | None) -> dict[str, Any]:
        """Evaluate semantic tagging against gold labels.

        Returns metrics dict with topic_precision, topic_recall, topic_f1,
        risk_precision, risk_recall, risk_f1, action_precision, action_recall, action_f1.
        All values are None if no gold labels exist.

        Uses semantic_metrics module for deterministic scoring against gold
        schema fields (topics, risks, actions).
        """
        if gold is None:
            return self._not_measured_tags("no_gold_labels")

        # Load transcript and run annotator
        from ..models import Segment, Transcript

        # Try to load actual transcript JSON with proper segments first
        transcript = (
            sample.conversation.transcript
            if sample.conversation is not None
            else self._load_transcript_json(sample.id)
        )
        synthetic_segments = False

        if transcript is None:
            # Fall back to creating a minimal transcript from the sample's reference transcript
            transcript_text = sample.reference_transcript or ""
            if not transcript_text:
                return self._not_measured_tags("no_transcript")

            # Build a simple transcript with one segment
            # NOTE: This is a synthetic single-segment transcript. Gold labels with
            # segment_id > 0 will not match predicted segment IDs.
            segments = [Segment(id=0, start=0.0, end=1.0, text=transcript_text)]
            transcript = Transcript(
                file_name=f"{sample.id}.json",
                language="en",
                segments=segments,
            )
            synthetic_segments = True  # Flag for measurement integrity note

        # The annotator merges into existing tags in place. Score fresh predictions
        # even when a staged transcript was previously annotated.
        annotated = self._annotator.annotate(replace(transcript, annotations=None))
        self.runtime["backend"] = "keyword-annotator"
        semantic = (annotated.annotations or {}).get("semantic", {})

        # --- TOPICS ---
        # Gold schema uses topics[].label; annotator produces keywords + risk_tags
        gold_topics = [t.get("label") for t in (gold.get("topics") or []) if t.get("label")]

        # Best available predicted topic proxy: risk_tags are closer to coarse topics
        # than raw keywords, include both for broader vocabulary overlap
        pred_topics = list(
            dict.fromkeys((semantic.get("risk_tags") or []) + (semantic.get("keywords") or []))
        )

        topic_result = compute_topic_f1(pred_topics, gold_topics)
        topic_precision = topic_result["precision"] if topic_result else None
        topic_recall = topic_result["recall"] if topic_result else None
        topic_f1_val = topic_result["f1"] if topic_result else None

        topic_note = None
        if gold_topics and pred_topics and set(gold_topics).isdisjoint(set(pred_topics)):
            topic_note = "vocabulary_mismatch"

        # --- RISKS ---
        # Gold schema uses risks[].{type, severity, segment_id}
        # Annotator produces matches[].{risk, keyword, segment_id} - no severity
        gold_risks = gold.get("risks") or []

        # Map risk type names (annotator uses "churn_risk", gold may use "churn")
        risk_type_map = {"churn_risk": "churn", "escalation": "escalation", "pricing": "pricing"}

        pred_risks = []
        for m in semantic.get("matches") or []:
            r = m.get("risk")
            if not r:
                continue
            pred_risks.append(
                {
                    "type": risk_type_map.get(r, r),
                    "segment_id": m.get("segment_id"),
                    # No severity produced by KeywordSemanticAnnotator
                }
            )

        risk_result = compute_risk_metrics(pred_risks, gold_risks)
        risk_precision = risk_result["overall"]["precision"] if risk_result else None
        risk_recall = risk_result["overall"]["recall"] if risk_result else None
        risk_f1_val = risk_result["overall"]["f1"] if risk_result else None

        risk_note = None
        # If gold requires severity matching, note that we can't measure it
        if any(r.get("severity") for r in gold_risks):
            risk_note = "severity_not_measured"

        # --- ACTIONS ---
        # Gold schema uses actions[].{text, speaker_id?, segment_ids?}
        # Annotator uses same format: actions[].{text, speaker_id, segment_ids}
        gold_actions = gold.get("actions") or []
        pred_actions = semantic.get("actions") or []

        action_result = compute_action_metrics(pred_actions, gold_actions)
        action_precision = action_result["precision"] if action_result else None
        action_recall = action_result["recall"] if action_result else None
        # compute_action_metrics uses accuracy as harmonic mean (same as F1)
        action_f1_val = action_result["accuracy"] if action_result else None
        action_matched = action_result.get("matched_count") if action_result else None
        action_gold = action_result.get("gold_count") if action_result else None

        out: dict[str, Any] = {
            "topic_precision": topic_precision,
            "topic_recall": topic_recall,
            "topic_f1": topic_f1_val,
            "risk_precision": risk_precision,
            "risk_recall": risk_recall,
            "risk_f1": risk_f1_val,
            "action_precision": action_precision,
            "action_recall": action_recall,
            "action_f1": action_f1_val,
            "tags_reason": None,
        }

        # Add optional notes for known measurement gaps
        if synthetic_segments:
            out["tags_note"] = "synthetic_transcript_segments"
        if topic_note:
            out["topic_note"] = topic_note
        if risk_note:
            out["risk_note"] = risk_note
        if action_matched is not None:
            out["action_matched"] = action_matched
            out["action_gold"] = action_gold

        return out

    def _sleep_if_needed(self, stage: str) -> None:
        """Sleep between LLM API calls to respect rate limits."""
        if self.llm_delay_s <= 0:
            return
        logger.debug("Sleeping %.2fs before %s", self.llm_delay_s, stage)
        time.sleep(self.llm_delay_s)

    def run(self, limit: int | None = None, verbose: bool = False) -> BenchmarkResult:
        self._model = None
        self.options.pop("observed_summary_models", None)
        return super().run(limit, verbose)

    def _evaluate_summary(self, sample: EvalSample) -> dict[str, Any]:
        """Use the reference transcript here. The focused script measures ASR summaries."""

        def unavailable(reason: str) -> dict[str, Any]:
            return {**dict.fromkeys(SCORES), "summary_reason": reason}

        if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
            return unavailable("missing_api_key")
        if not sample.reference_summary or not sample.reference_summary.strip():
            return unavailable("no_reference_summary")
        transcript = (sample.reference_transcript or "").strip()
        if not transcript:
            return unavailable("no_transcript")
        if self._model is None:
            self._model = EvaluationModel("anthropic", self.options["summary_model"])
        try:
            self._sleep_if_needed("summary_generation")
            candidate = self._model.generate(transcript[:MAX_CONTEXT])
            self._sleep_if_needed("summary_judgement")
            scores = self._model.judge(sample.reference_summary, candidate)
        except LLMProviderDependencyError:
            return unavailable("anthropic_not_installed")
        except LLMProviderConfigError:
            return unavailable("invalid_provider_configuration")
        finally:
            self.runtime.pop("model", None)
            self.runtime.pop("provider", None)
            self.runtime.update(self._model.runtime)
            self.options["observed_summary_models"] = sorted(m for m in self._model.observed if m)
        return {
            **{k: scores[k] for k in SCORES},
            "summary_comments": scores["comments"],
            "candidate_summary": candidate,
        }

    def evaluate_sample(self, sample: EvalSample) -> dict[str, Any]:
        """Evaluate a single sample based on the configured mode."""
        result: dict[str, Any] = {"id": sample.id}

        if self.mode in ("tags", "both"):
            gold = (
                sample.conversation.gold
                if sample.conversation is not None
                else self._load_gold_labels(sample.id)
            )
            tags_metrics = self._evaluate_tags(sample, gold)
            result.update(tags_metrics)

        if self.mode in ("summary", "both"):
            summary_metrics = self._evaluate_summary(sample)
            result.update(summary_metrics)

        return result

    def aggregate_metrics(self, sample_results: list[dict[str, Any]]) -> list[BenchmarkMetric]:
        """Aggregate per-sample metrics, handling None values properly."""
        metrics: list[BenchmarkMetric] = []
        total_count = len(sample_results)

        def aggregate_metric(key: str, unit: str, description: str) -> BenchmarkMetric | None:
            """Compute average for a metric, excluding None values."""
            values = [r[key] for r in sample_results if r.get(key) is not None]
            measured_count = len(values)

            if measured_count == 0:
                # Find reason if available
                reasons = [
                    r.get(f"{key.split('_')[0]}_reason")
                    or r.get("tags_reason")
                    or r.get("summary_reason")
                    for r in sample_results
                    if r.get(key) is None
                ]
                reason = next((r for r in reasons if r), "not_measured")
                return BenchmarkMetric(
                    name=key,
                    value=None,
                    unit=unit,
                    description=description,
                    measured_count=0,
                    total_count=total_count,
                    reason=reason,
                )

            avg_value = sum(values) / measured_count
            return BenchmarkMetric(
                name=key,
                value=avg_value,
                unit=unit,
                description=description,
                measured_count=measured_count,
                total_count=total_count,
            )

        # Tags metrics (if mode includes tags)
        if self.mode in ("tags", "both"):
            tag_metrics = [
                ("topic_precision", "fraction", "Precision of keyword/topic detection"),
                ("topic_recall", "fraction", "Recall of keyword/topic detection"),
                ("topic_f1", "fraction", "F1 score for keyword/topic detection"),
                ("risk_precision", "fraction", "Precision of risk tag detection"),
                ("risk_recall", "fraction", "Recall of risk tag detection"),
                ("risk_f1", "fraction", "F1 score for risk tag detection"),
                ("action_precision", "fraction", "Precision of action item detection"),
                ("action_recall", "fraction", "Recall of action item detection"),
                ("action_f1", "fraction", "F1 score for action item detection"),
            ]
            for key, unit, desc in tag_metrics:
                m = aggregate_metric(key, unit, desc)
                if m is not None:
                    metrics.append(m)

        # Summary metrics (if mode includes summary)
        if self.mode in ("summary", "both"):
            summary_metrics_defs = [
                ("faithfulness", "/10", "Factual accuracy of generated summary"),
                ("coverage", "/10", "Completeness of key information in summary"),
                ("clarity", "/10", "Readability and coherence of summary"),
            ]
            for key, unit, desc in summary_metrics_defs:
                m = aggregate_metric(key, unit, desc)
                if m is not None:
                    metrics.append(m)

        return metrics
