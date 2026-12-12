"""Offline ASR accuracy and performance measurements on English evaluation audio."""

from __future__ import annotations

import re
from dataclasses import asdict
from time import perf_counter
from typing import TYPE_CHECKING, Any

from ..benchmarks import EvalSample, iter_commonvoice, iter_librispeech, iter_smoke_asr
from .results import BenchmarkMetric
from .runner import BenchmarkRunner
from .timing import duration_seconds, timing_metrics

if TYPE_CHECKING:
    from ..asr_engine import TranscriptionEngine


class ASRBenchmarkRunner(BenchmarkRunner):
    """Average normalized WER and CER per recording and time the complete file call."""

    def __init__(self, track: str, dataset: str, split: str = "test"):
        super().__init__(track, dataset, split)
        self.options.update(normalization="lower-strip-punctuation-v1", aggregation="sample-mean")
        self.engine: TranscriptionEngine | None = None

    def _load_engine(self) -> TranscriptionEngine:
        from ..asr_engine import TranscriptionEngine
        from ..config import AsrConfig, TranscriptionConfig

        selected = TranscriptionConfig.from_env()
        config = AsrConfig(
            model_name=selected.model,
            device=selected.device,
            compute_type=selected.compute_type,
            beam_size=selected.beam_size,
            task="transcribe",
            language="en",
        )
        self.options["requested_asr"] = asdict(config)
        return TranscriptionEngine(config)

    def get_samples(self, limit: int | None = None) -> list[EvalSample]:
        if self.dataset == "librispeech":
            return list(iter_librispeech(split=self.split, limit=limit))
        elif self.dataset == "commonvoice_en_smoke":
            return list(iter_commonvoice(subset="en_smoke", limit=limit))
        elif self.dataset == "smoke":
            return list(iter_smoke_asr(limit=limit))
        raise ValueError(f"Dataset {self.dataset} not supported for ASR track")

    def _normalize_text(self, text: str) -> str:
        """Normalize text for ASR evaluation (lowercase, remove punctuation)."""
        if not text:
            return ""
        # Lowercase
        text = text.lower()
        # Remove punctuation (keep alphanumeric and spaces)
        text = re.sub(r"[^\w\s]", "", text)
        # Collapse whitespace
        return " ".join(text.split())

    def evaluate_sample(self, sample: EvalSample) -> dict[str, Any]:
        import jiwer

        if sample.reference_transcript is None:
            raise ValueError("ASR evaluation requires a reference transcript")
        duration = duration_seconds(sample.audio_path)
        if duration <= 0:
            raise ValueError("No audio samples decoded")
        if self.engine is None:
            self.engine = self._load_engine()
        self._record_asr(self.engine)

        start = perf_counter()
        transcript = self.engine.transcribe_file(sample.audio_path)
        elapsed = perf_counter() - start
        hypothesis = " ".join(seg.text for seg in transcript.segments)
        ref_norm = self._normalize_text(sample.reference_transcript)
        hyp_norm = self._normalize_text(hypothesis)

        return {
            "id": sample.id,
            "wer": jiwer.wer(ref_norm, hyp_norm) * 100,
            "cer": jiwer.cer(ref_norm, hyp_norm) * 100,
            "reference_length": len(ref_norm),
            "hypothesis_length": len(hyp_norm),
            "reference": ref_norm,
            "hypothesis": hyp_norm,
            "latency_total_ms": elapsed * 1000,
            "audio_duration_s": duration,
            "rtf": elapsed / duration,
        }

    def aggregate_metrics(self, sample_results: list[dict[str, Any]]) -> list[BenchmarkMetric]:
        if not sample_results:
            return []

        avg_wer = sum(r["wer"] for r in sample_results) / len(sample_results)
        avg_cer = sum(r["cer"] for r in sample_results) / len(sample_results)

        return [
            BenchmarkMetric(
                name="wer",
                value=avg_wer,
                unit="%",
                description="Word Error Rate (lower is better)",
            ),
            BenchmarkMetric(
                name="cer",
                value=avg_cer,
                unit="%",
                description="Character Error Rate (lower is better)",
            ),
            *timing_metrics(sample_results, streaming=False),
        ]
