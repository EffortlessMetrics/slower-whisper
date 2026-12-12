"""Measure incremental inference through the service's revision controller."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from time import perf_counter
from typing import TYPE_CHECKING, Any

from ..benchmarks import EvalSample, iter_ami_meetings, iter_librispeech, iter_smoke_asr
from .results import BenchmarkMetric, BenchmarkResult
from .runner import BenchmarkRunner
from .timing import CHUNK_SAMPLES, SAMPLE_RATE, pcm_blocks, timing_metrics

if TYPE_CHECKING:
    from ..service_runtime import ASRRuntime
    from ..streaming_ws import EventEnvelope


class StreamingBenchmarkRunner(BenchmarkRunner):
    """Feed PCM without real-time pacing, using one owned runtime per evaluation run."""

    def __init__(self, track: str, dataset: str, split: str = "test"):
        super().__init__(track, dataset, split)
        self._loop: asyncio.Runner | None = None
        self._runtime: ASRRuntime | None = None

    def get_samples(self, limit: int | None = None) -> list[EvalSample]:
        if self.dataset == "smoke":
            return list(iter_smoke_asr(limit=limit))
        if self.dataset == "librispeech":
            return list(iter_librispeech(split=self.split, limit=limit))
        if self.dataset == "ami":
            return list(iter_ami_meetings(split=self.split, limit=limit))
        raise ValueError(f"Dataset {self.dataset} not supported for streaming track")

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
                method="incremental-pcm-unpaced-v1",
                chunk_samples=CHUNK_SAMPLES,
            )
            self._runtime = ASRRuntime(profile, engine_factory=TranscriptionEngine)
            await self._runtime.start()
        self._record_asr(self._runtime.engine)
        config = StreamingTransportLimits().asr_config()
        session = WebSocketStreamingSession(WebSocketSessionConfig())
        self.options.update(incremental=asdict(config), max_gap_sec=session.config.max_gap_sec)
        controller = RevisionStreamingController(session, self._runtime, config=config)
        await controller.start({})

        def has_text(events: list[EventEnvelope]) -> bool:
            return any(
                event.type in (ServerMessageType.PARTIAL, ServerMessageType.FINALIZED)
                and event.payload.get("text", "").strip()
                for event in events
            )

        submitted = 0
        first = None
        start = perf_counter()
        for sequence, block in enumerate(pcm_blocks(sample.audio_path), 1):
            events = await controller.process_audio_chunk(block, sequence)
            submitted += len(block) // 2
            if first is None and has_text(events):
                first = perf_counter()
        final_events = await controller.end()
        end = perf_counter()
        if not submitted:
            raise ValueError("No audio samples decoded")
        if first is None and has_text(final_events):
            first = end
        duration = submitted / SAMPLE_RATE
        return {
            "id": sample.id,
            "latency_first_revision_ms": (first - start) * 1000 if first is not None else None,
            "latency_total_ms": (end - start) * 1000,
            "audio_duration_s": duration,
            "rtf": (end - start) / duration,
        }

    def aggregate_metrics(self, sample_results: list[dict[str, Any]]) -> list[BenchmarkMetric]:
        return timing_metrics(sample_results, streaming=True)
