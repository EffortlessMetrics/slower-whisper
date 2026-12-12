"""Benchmark entry points with opt-in audio generation and profiling tools."""

from importlib import import_module
from typing import Any

__version__ = "1.0.0"

_EXPORTS = {
    "AudioEnrichmentBenchmark": "benchmark_audio_enrich",
    "BenchmarkConfig": "benchmark_audio_enrich",
    "BenchmarkResult": "benchmark_audio_enrich",
    "generate_test_audio_file": "test_audio_generator",
    "generate_benchmark_test_suite": "test_audio_generator",
    "BenchmarkReporter": "results_reporter",
    "generate_reports": "results_reporter",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Keep the standalone evaluation harnesses independent of profiling extras."""
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
