"""Reproducible audio enrichment measurements on synthetic mono PCM."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from dataclasses import asdict, dataclass
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from transcription.benchmark.enrichment import FEATURES, MemoryMonitor, measure
from transcription.benchmark.inputs import file_digest
from transcription.benchmark.results import BenchmarkResult as Result
from transcription.benchmark.results import utc_now, write_document
from transcription.enrichment_config import validate_workers
from transcription.exceptions import ConfigurationError
from transcription.models import Segment, Transcript

__all__ = [
    "AudioEnrichmentBenchmark",
    "BenchmarkConfig",
    "BenchmarkResult",
    "MemoryMonitor",
    "main",
]
Device = Literal["cpu", "cuda"]
SAMPLE_RATE = 16000
DESCRIPTIONS = {
    "prosody": "Prosody only",
    "emotion": "Dimensional emotion",
    "full": "Prosody and dimensional emotion",
    "categorical": "Prosody, dimensional and categorical emotion",
}


@dataclass(frozen=True)
class BenchmarkConfig:
    duration_seconds: float
    config_mode: str
    device: str
    description: str


@dataclass(frozen=True)
class BenchmarkResult:
    """Project the retained result onto the original CSV and JSON columns."""

    config: BenchmarkConfig
    execution_time_seconds: float | None
    peak_memory_mb: float | None
    avg_memory_mb: float | None
    segments_processed: int
    segments_per_second: float | None
    time_per_segment_ms: float | None
    prosody_time_ms: float | None
    emotion_time_ms: float | None
    success_count: int
    failure_count: int
    timestamp: str
    system_info: dict[str, Any]
    benchmark_result: Result

    @classmethod
    def from_result(cls, result: Result) -> BenchmarkResult:
        if result.track != "enrichment" or result.config.get("evaluator") != "audio_enrichment":
            raise ValueError("Expected an audio enrichment result")
        settings = result.config["settings"]
        mode = settings["config_mode"]
        config = BenchmarkConfig(
            settings["duration_seconds"], mode, settings["requested_device"], DESCRIPTIONS[mode]
        )
        values = {metric.name: metric.value for metric in result.metrics}
        return cls(
            config,
            values["execution_time_seconds"],
            values.get("peak_memory_mb"),
            values.get("avg_memory_mb"),
            result.samples_evaluated + result.samples_failed,
            values["segments_per_second"],
            values["time_per_segment_ms"],
            None,
            None,
            result.samples_evaluated,
            result.samples_failed,
            result.timestamp,
            result.system_info,
            result,
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["benchmark_result"] = self.benchmark_result.to_dict()
        return data


def _system_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "cpu_count_logical": os.cpu_count(),
    }
    for name in ("numpy", "soundfile", "librosa", "praat-parselmouth", "torch", "transformers"):
        try:
            info[f"{name}_version"] = version(name)
        except PackageNotFoundError:
            pass
    try:
        psutil = import_module("psutil")
        info.update(
            cpu_count=psutil.cpu_count(logical=False),
            total_ram_gb=psutil.virtual_memory().total / 2**30,
        )
    except (ImportError, OSError, RuntimeError, AttributeError):
        pass
    return info


class AudioEnrichmentBenchmark:
    """Generate once per length, then measure the same inputs across configurations."""

    DURATIONS: dict[str, list[float]] = {
        "quick": [10, 30],
        "standard": [10, 60, 300, 1800],
        "full": [10, 60, 300, 1800, 3600],
    }
    CONFIGS = {
        mode: {
            "description": DESCRIPTIONS[mode],
            "enable_prosody": "prosody" in features,
            "enable_emotion": "emotion_dimensional" in features,
            "enable_categorical_emotion": "emotion_categorical" in features,
        }
        for mode, features in FEATURES.items()
    }

    def __init__(
        self, output_dir: Path | None = None, *, max_workers: int = 1, seed: int = 0
    ) -> None:
        validate_workers(max_workers)
        if seed < 0:
            raise ValueError("Seed cannot be negative")
        self.output_dir = output_dir or Path(__file__).parent / "results"
        self.output_dir.mkdir(exist_ok=True, parents=True)
        self.test_audio_dir = self.output_dir / "test_audio"
        self._prepared: dict[Path, str] = {}
        self.max_workers = max_workers
        self.seed = seed
        self._info = _system_info()

    def get_system_info(self) -> dict[str, Any]:
        return self._info.copy()

    def prepare_test_audio(self, duration_seconds: float) -> Path:
        from benchmarks.test_audio_generator import frame_count, generate_test_audio_file

        frames = frame_count(duration_seconds, SAMPLE_RATE)
        path = self.test_audio_dir / f"test_audio_{frames}frames_seed{self.seed}.wav"
        if path not in self._prepared or file_digest(path) != self._prepared[path]:
            generate_test_audio_file(path, frames / SAMPLE_RATE, SAMPLE_RATE, seed=self.seed)
            digest = file_digest(path)
            if not digest:
                raise ValueError("Missing generated audio")
            self._prepared[path] = digest
        return path

    def create_test_segments(
        self, duration_seconds: float, segment_duration: float = 5.0
    ) -> list[Segment]:
        from benchmarks.test_audio_generator import frame_count

        frames = frame_count(duration_seconds, SAMPLE_RATE)
        step = frame_count(segment_duration, SAMPLE_RATE)
        return [
            Segment(
                id=i,
                start=start / SAMPLE_RATE,
                end=min(start + step, frames) / SAMPLE_RATE,
                text=f"Test segment {i + 1} with some sample text for syllable counting.",
            )
            for i, start in enumerate(range(0, frames, step))
        ]

    def run_single_benchmark(
        self, duration_seconds: float, config_mode: str, device: Device = "cpu"
    ) -> BenchmarkResult:
        if config_mode not in self.CONFIGS or device not in ("cpu", "cuda"):
            raise ValueError("Unknown enrichment mode or device")
        if config_mode == "prosody" and device != "cpu":
            raise ValueError("Prosody runs on CPU")
        path = self.prepare_test_audio(duration_seconds)
        transcript = Transcript(
            file_name=path.name, language="en", segments=self.create_test_segments(duration_seconds)
        )
        result = measure(
            path,
            transcript,
            mode=config_mode,
            device=device,
            max_workers=self.max_workers,
            sample_rate=SAMPLE_RATE,
            seed=self.seed,
        )
        result.system_info = self.get_system_info()
        if result.errors:
            logging.error(
                "%s on %s failed for %d segments. %s",
                config_mode,
                device,
                result.samples_failed,
                result.errors[0],
            )
        return BenchmarkResult.from_result(result)

    def run_benchmark_suite(
        self,
        duration_preset: str = "standard",
        config_modes: list[str] | None = None,
        devices: list[Device] | None = None,
        *,
        duration_seconds: float | None = None,
    ) -> list[BenchmarkResult]:
        if duration_preset not in self.DURATIONS:
            raise ValueError("Invalid duration preset")
        durations = (
            self.DURATIONS[duration_preset] if duration_seconds is None else [duration_seconds]
        )
        modes = list(self.CONFIGS) if config_modes is None else config_modes
        if devices is None:
            from transcription.device import resolve_device

            devices = ["cpu"]
            if (
                any(mode != "prosody" for mode in modes)
                and resolve_device("auto", backend="torch").device == "cuda"
            ):
                devices.append("cuda")
        runs = [
            self.run_single_benchmark(duration, mode, device)
            for duration in durations
            for mode in modes
            for device in devices
            if mode != "prosody" or device == "cpu"
        ]
        if not runs:
            raise ValueError("Empty selection. Prosody requires CPU.")
        return runs

    def save_results(self, results: list[BenchmarkResult], filename: str | None = None) -> Path:
        if not results:
            raise ValueError("Cannot save an empty suite")
        first = results[0].benchmark_result.receipt
        assert first is not None
        path = self.output_dir / (filename or f"benchmark_results_{first.run_id}.json")
        write_document(
            path,
            {
                "benchmark_info": {
                    "format_version": 2,
                    "timestamp": utc_now(),
                    "total_runs": len(results),
                    "system_info": self.get_system_info(),
                },
                "results": [r.to_dict() for r in results],
            },
        )
        return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    length = parser.add_mutually_exclusive_group()
    length.add_argument(
        "--duration", type=float, help="Audio duration in seconds for each selected configuration"
    )
    length.add_argument(
        "--preset", choices=list(AudioEnrichmentBenchmark.DURATIONS), default="standard"
    )
    length.add_argument(
        "--quick", action="store_const", const="quick", dest="preset", help="10 and 30 seconds"
    )
    length.add_argument(
        "--all", action="store_const", const="full", dest="preset", help="Full duration preset"
    )
    parser.add_argument("--config", choices=list(FEATURES), help="Default runs all modes")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), help="Emotion device. Prosody runs on CPU."
    )
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from benchmarks.results_reporter import generate_reports

    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    try:
        runner = AudioEnrichmentBenchmark(
            args.output_dir, max_workers=args.max_workers, seed=args.seed
        )
        results = runner.run_benchmark_suite(
            args.preset,
            [args.config] if args.config else None,
            [args.device] if args.device else None,
            duration_seconds=args.duration,
        )
        path = runner.save_results(results)
        generate_reports(path)
    except (OSError, ValueError, ImportError, RuntimeError, ConfigurationError) as error:
        print(f"Benchmark failed. {error}", file=sys.stderr)
        return 1
    print(f"Saved {len(results)} runs to {path}")
    return 1 if any(row.failure_count for row in results) else 0


if __name__ == "__main__":
    sys.exit(main())
