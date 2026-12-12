"""Measure incremental inference through the service's revision controller."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter
from typing import TYPE_CHECKING, Any

from ..benchmarks import EvalSample
from .accuracy import NORMALIZATION, load_scorer, normalize_text
from .results import BenchmarkMetric, BenchmarkResult
from .runner import BenchmarkRunner
from .timing import CHUNK_SAMPLES, SAMPLE_RATE, pcm_blocks, timing_metrics

if TYPE_CHECKING:
    from ..service_runtime import ASRRuntime
    from ..streaming_ws import EventEnvelope


class StreamingBenchmarkRunner(BenchmarkRunner):
    """Feed PCM without real-time pacing, using one owned runtime per evaluation run."""

    def __init__(
        self, track: str, dataset: str, split: str = "test", *, partial_results: bool = True
    ):
        super().__init__(track, dataset, split)
        if type(partial_results) is not bool:
            raise ValueError("partial_results must be a boolean")
        self.partial_results = partial_results
        self._loop: asyncio.Runner | None = None
        self._runtime: ASRRuntime | None = None

    @contextmanager
    def _session(self) -> Iterator[asyncio.Runner]:
        if self._loop is not None:
            yield self._loop
            return
        with asyncio.Runner() as loop:
            self._loop = loop
            try:
                yield loop
            finally:
                runtime, self._runtime = self._runtime, None
                self._loop = None
                if runtime is not None:
                    loop.run(runtime.close())

    def run(self, limit: int | None = None, verbose: bool = False) -> BenchmarkResult:
        self.options.clear()
        self.options["partial_results"] = self.partial_results
        with self._session():
            return super().run(limit=limit, verbose=verbose)

    def evaluate_sample(self, sample: EvalSample) -> dict[str, Any]:
        # Direct calls own the same cleanup boundary as a complete run.
        with self._session() as loop:
            return loop.run(self._evaluate(sample))

    async def _evaluate(self, sample: EvalSample) -> dict[str, Any]:
        from ..asr_engine import TranscriptionEngine
        from ..config import TranscriptionConfig
        from ..service_runtime import ASRRuntime, RuntimeProfile
        from ..streaming_revision_controller import RevisionStreamingController
        from ..streaming_transport import StreamingTransportLimits
        from ..streaming_ws import (
            ServerMessageType,
            WebSocketSessionConfig,
            WebSocketStreamingSession,
        )

        if self._runtime is None:
            profile = RuntimeProfile.from_config(TranscriptionConfig.from_env())
            self.options.update(
                requested_asr=asdict(profile.to_asr_config()),
                method="incremental-pcm-unpaced-v2",
                partial_results=self.partial_results,
                normalization=NORMALIZATION,
                aggregation="sample-mean",
                chunk_samples=CHUNK_SAMPLES,
            )
            self._runtime = ASRRuntime(profile, engine_factory=TranscriptionEngine)
            await self._runtime.start()
        self._record_asr(self._runtime.engine)
        config = StreamingTransportLimits().asr_config()
        session = WebSocketStreamingSession(
            WebSocketSessionConfig(partial_results=self.partial_results)
        )
        self.options.update(incremental=asdict(config), max_gap_sec=session.config.max_gap_sec)
        controller = RevisionStreamingController(session, self._runtime, config=config)
        await controller.start({})

        reference = sample.reference_transcript
        score = None
        missing = "missing_reference"
        if reference is not None:
            try:
                score = load_scorer()
            except ModuleNotFoundError as exc:
                if exc.name != "jiwer":
                    raise
                missing = "jiwer_not_installed"
                self.options["scorer"] = "unavailable"
            else:
                self.options["scorer"] = "jiwer"

        finals: list[str] = []

        def observe(events: list[EventEnvelope]) -> bool:
            # A hypothesis may be revised repeatedly. Only the final of each
            # utterance contributes to accuracy, including finals before EOF.
            visible = False
            for event in events:
                if event.type in (ServerMessageType.PARTIAL, ServerMessageType.FINALIZED):
                    text = event.payload.get("text", "").strip()
                    if text:
                        visible = True
                        if score is not None and event.type == ServerMessageType.FINALIZED:
                            finals.append(text)
            return visible

        submitted = 0
        first = None
        start = perf_counter()
        for sequence, block in enumerate(pcm_blocks(sample.require_audio()), 1):
            events = await controller.process_audio_chunk(block, sequence)
            submitted += len(block) // 2
            if observe(events) and first is None:
                first = perf_counter()
        final_events = await controller.end()
        end = perf_counter()
        if not submitted:
            raise ValueError("No audio samples decoded")
        if observe(final_events) and first is None:
            first = end
        work = controller.incremental.metrics
        if work.absolute_samples_received != submitted:
            raise ValueError("Incremental ASR did not account for all input samples")
        wer = cer = None
        if score is not None and reference is not None:
            wer, cer = score(normalize_text(reference), normalize_text(" ".join(finals)))
        duration = submitted / SAMPLE_RATE
        return {
            "id": sample.id,
            "model_calls": work.model_calls,
            "submitted_audio_samples": work.submitted_audio_samples,
            "input_samples": submitted,
            "peak_active_audio_bytes": work.peak_active_audio_bytes,
            "final_wer": wer,
            "final_cer": cer,
            "score_reason": missing if score is None else None,
            "latency_first_revision_ms": (first - start) * 1000 if first is not None else None,
            "latency_total_ms": (end - start) * 1000,
            "audio_duration_s": duration,
            "rtf": (end - start) / duration,
        }

    def aggregate_metrics(self, sample_results: list[dict[str, Any]]) -> list[BenchmarkMetric]:
        if not sample_results:
            return []
        submitted = sum(row["submitted_audio_samples"] for row in sample_results)
        received = sum(row["input_samples"] for row in sample_results)
        metrics = [
            *timing_metrics(sample_results, streaming=True),
            BenchmarkMetric(
                "model_calls",
                sum(row["model_calls"] for row in sample_results),
                "calls",
                "Total backend calls, including partial hypotheses",
            ),
            BenchmarkMetric(
                "submitted_audio_ratio",
                submitted / received,
                "x",
                "PCM samples submitted to ASR per input sample, including repeated prefixes",
            ),
            BenchmarkMetric(
                "peak_active_audio_bytes",
                max(row["peak_active_audio_bytes"] for row in sample_results),
                "bytes",
                "Largest active utterance buffer across recordings",
            ),
        ]
        for name, label in (("final_wer", "word"), ("final_cer", "character")):
            values = [row[name] for row in sample_results if row[name] is not None]
            reasons = sorted({row["score_reason"] for row in sample_results if row["score_reason"]})
            metrics.append(
                BenchmarkMetric(
                    name,
                    sum(values) / len(values) if values else None,
                    "%",
                    f"Mean {label} error rate of the finalized transcript per recording",
                    measured_count=len(values),
                    total_count=len(sample_results),
                    reason=",".join(reasons) or None,
                )
            )
        return metrics
