"""Common selection, measurement and receipt lifecycle for benchmark tracks."""

from __future__ import annotations

import logging
import os
import platform
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..benchmarks import EvalSample
from ..receipt import normalize_config
from .inputs import identify_inputs
from .results import BenchmarkMetric, BenchmarkReceipt, BenchmarkResult, build_benchmark_receipt

if TYPE_CHECKING:
    from ..asr_engine import TranscriptionEngine

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Track implementations supply samples, scoring and observed runtime information."""

    def __init__(self, track: str, dataset: str, split: str = "test"):
        self.track = track
        self.dataset = dataset
        self.split = (
            "smoke" if dataset in {"smoke", "smoke_tones", "commonvoice_en_smoke"} else split
        )
        self.options: dict[str, Any] = {}
        self.runtime: dict[str, str] = {}

    def get_samples(self, limit: int | None = None) -> list[EvalSample]:
        from .inventory import selected_samples

        return selected_samples(self.track, self.dataset, self.split, limit)

    def evaluate_sample(self, sample: EvalSample) -> dict[str, Any]:
        raise NotImplementedError

    def aggregate_metrics(self, sample_results: list[dict[str, Any]]) -> list[BenchmarkMetric]:
        raise NotImplementedError

    def _reference_dirs(self) -> tuple[Path, ...]:
        return ()

    def _configuration(self, limit: int | None) -> dict[str, Any]:
        return normalize_config(
            {
                **self.options,
                "track": self.track,
                "dataset": self.dataset,
                "split": self.split,
                "limit": limit,
                "runtime": self.runtime,
            }
        )

    def _record_asr(self, engine: TranscriptionEngine) -> None:
        """Read selected options after loading, including actual fallback choices."""
        from ..config import AsrConfig

        if not isinstance(getattr(engine, "cfg", None), AsrConfig):
            return
        self.options["asr"] = asdict(engine.cfg)
        self.options["load_attempts"] = [dict(item) for item in engine.model_load_attempts]
        self.runtime.update(backend="faster-whisper", model=engine.cfg.model_name)
        if engine.cfg.device in {"cuda", "cpu"}:
            self.runtime["device"] = engine.cfg.device
        # These environment settings can change decoded words on the same audio.
        # They describe requested overrides, not automatic dispatch within oneDNN or MKL.
        self.options.pop("requested_cpu_math", None)
        if engine.cfg.device == "cpu":
            overrides = {
                name: os.environ[name]
                for name in (
                    "CT2_USE_MKL",
                    "CT2_FORCE_CPU_ISA",
                    "ONEDNN_MAX_CPU_ISA",
                    "DNNL_MAX_CPU_ISA",
                    "MKL_ENABLE_INSTRUCTIONS",
                )
                if os.getenv(name)
            }
            if overrides:
                self.options["requested_cpu_math"] = overrides
        if engine.cfg.compute_type and engine.cfg.compute_type not in {
            "default",
            "auto",
            "unknown",
        }:
            self.runtime["compute_type"] = engine.cfg.compute_type

    def run(self, limit: int | None = None, verbose: bool = False) -> BenchmarkResult:
        """Capture selected inputs before starting any per-sample measurement."""
        self.runtime.clear()
        if limit is not None and limit < 0:
            raise ValueError("Sample limit cannot be negative")
        samples = [] if limit == 0 else self.get_samples(limit=limit)
        dataset_digest, manifest_digest = identify_inputs(
            self.track,
            self.dataset,
            samples,
            split=self.split,
            semantic_dirs=self._reference_dirs(),
        )
        sample_results = []
        errors = []
        for index, sample in enumerate(samples, 1):
            if verbose:
                logger.info("[%d/%d] Processing %s", index, len(samples), sample.id)
            try:
                sample_results.append(self.evaluate_sample(sample))
            except Exception as exc:
                # Model and provider messages can include private input or request data.
                logger.warning("Evaluation failed for %s (%s)", sample.id, type(exc).__name__)
                errors.append(f"{sample.id}: {type(exc).__name__}")

        metrics = self.aggregate_metrics(sample_results)
        config = self._configuration(limit)
        receipt = build_benchmark_receipt(
            self.track,
            self.dataset,
            self.split,
            config,
            metrics=metrics,
            evaluated=len(sample_results),
            failed=len(errors),
            dataset_digest=dataset_digest,
            manifest_digest=manifest_digest,
        )
        return BenchmarkResult(
            track=self.track,
            dataset=self.dataset,
            split=self.split,
            samples_evaluated=len(sample_results),
            samples_failed=len(errors),
            metrics=metrics,
            config=config,
            errors=errors,
            system_info=self._get_system_info(),
            receipt=receipt,
        )

    def _generate_receipt(self) -> BenchmarkReceipt:
        """Configuration preview. Without a run, no measured inputs can be claimed."""
        return build_benchmark_receipt(
            self.track,
            self.dataset,
            self.split,
            self._configuration(None),
            metrics=[],
            evaluated=0,
            failed=0,
        )

    def _get_system_info(self) -> dict[str, Any]:
        info: dict[str, Any] = {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        }
        if self.runtime.get("backend") == "faster-whisper":
            for distribution in ("faster-whisper", "ctranslate2"):
                try:
                    info[distribution] = version(distribution)
                except PackageNotFoundError:
                    continue
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                if (threads := os.getenv(name)) and threads.isdecimal():
                    info[name] = int(threads)
        return info
