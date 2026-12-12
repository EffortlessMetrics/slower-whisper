"""Measure one production transcript pass. Keep optional features and devices explicit."""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import replace
from importlib import import_module
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, Literal

from ..device import format_preflight_banner, resolve_device
from .diagnostics import DiagnosticInputs, common_runtime, metric
from .emotion import observed_head
from .inputs import file_digest
from .results import BenchmarkResult, content_digest

if TYPE_CHECKING:
    from pathlib import Path

    from .._emotion_source import EmotionSources
    from ..models import Transcript

FEATURES = {
    "prosody": ("prosody",),
    "emotion": ("emotion_dimensional",),
    "full": ("prosody", "emotion_dimensional"),
    "categorical": ("prosody", "emotion_dimensional", "emotion_categorical"),
}
UNITS = {
    "execution_time_seconds": "s",
    "time_per_segment_ms": "ms",
    "segments_per_second": "segments/s",
    "throughput": "x",
    "rtf": "ratio",
}


class MemoryMonitor:
    """Optional process RSS samples, independent of the number of worker threads."""

    interval = 0.02

    def __init__(self) -> None:
        self._stop = Event()
        self._thread: Thread | None = None
        self._count = 0
        self._peak = self._total = 0.0
        try:
            self._process = import_module("psutil").Process()
            self._baseline = self._process.memory_info().rss
        except (ImportError, OSError, RuntimeError, AttributeError):
            self._process = None

    def sample(self) -> None:
        if self._process is None:
            return
        try:
            delta = max(0, self._process.memory_info().rss - self._baseline) / 2**20
        except (OSError, RuntimeError):
            self._stop.set()
            self._process = None
            return
        self._peak = max(delta, self._peak)
        self._total += delta
        self._count += 1

    def _poll(self) -> None:
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self) -> MemoryMonitor:
        if self._process is not None:
            self._thread = Thread(target=self._poll, name="benchmark-rss", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.sample()

    def get_peak_delta_mb(self) -> float | None:
        return self._peak if self._process is not None and self._count else None

    def get_avg_delta_mb(self) -> float | None:
        return self._total / self._count if self._process is not None and self._count else None


def _number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _observed(state: dict[str, Any], feature: str) -> bool:
    """A placeholder, a skipped head or an empty numeric result is not a measurement."""
    if state.get("extraction_status", {}).get(feature) != "success":
        return False
    if feature == "prosody":
        acoustic = state.get("prosody") or {}
        pitch = acoustic.get("pitch") or {}
        rate = acoustic.get("rate") or {}
        pauses = acoustic.get("pauses") or {}
        # An unvoiced segment can legitimately have no fundamental frequency.
        return (
            "mean_hz" in pitch
            and (pitch["mean_hz"] is None or _number(pitch["mean_hz"]))
            and _number((acoustic.get("energy") or {}).get("db_rms"))
            and _number(rate.get("syllables_per_sec"))
            and _number(rate.get("words_per_sec"))
            and _number(pauses.get("count"))
            and _number(pauses.get("longest_ms"))
        )
    emotion = state.get("emotion") or {}
    if feature == "emotion_dimensional":
        return all(
            _number(emotion.get(key, {}).get("score"))
            for key in ("valence", "arousal", "dominance")
        )
    category = emotion.get("categorical") or {}
    return bool(category.get("primary") and _number(category.get("confidence")))


def _coverage(
    transcript: Transcript, features: tuple[str, ...], sources: EmotionSources | None
) -> tuple[list[str], dict[str, dict[str, str]]]:
    errors = []
    components: dict[str, dict[str, str]] = {}
    for segment in transcript.segments:
        state = segment.audio_state or {}
        missing = []
        for feature in features:
            if not _observed(state, feature):
                missing.append(feature)
            elif feature == "prosody":
                components["prosody"] = {
                    "backend": "prosody",
                    "pitch_backend": "praat-parselmouth",
                    "device": "cpu",
                    "compute_type": "native",
                }
            elif sources:
                head = feature.removeprefix("emotion_")
                if head not in components:
                    components[head] = observed_head(sources, head)
        if missing or state.get("extraction_status", {}).get("errors"):
            errors.append(f"Segment {segment.id}: {', '.join(missing) or 'extraction error'}")
    return errors, components


def measure(
    path: Path,
    transcript: Transcript,
    *,
    mode: str,
    device: Literal["cpu", "cuda"],
    max_workers: int,
    sample_rate: int,
    seed: int,
) -> BenchmarkResult:
    """Include lazy loading, decoding, inference, baseline and rendering in wall time."""
    features = FEATURES[mode]
    emotion = "emotion_dimensional" in features
    categorical = "emotion_categorical" in features
    if not emotion and device != "cpu":
        raise ValueError("Prosody runs on CPU")
    count = len(transcript.segments)
    audio_digest = file_digest(path)
    if not count or not audio_digest:
        raise ValueError("Missing input audio or transcript")
    inputs = DiagnosticInputs(
        "smoke",
        "smoke",
        count,
        content_digest(
            {
                "audio": audio_digest,
                "segments": [(s.id, s.start, s.end, s.text) for s in transcript.segments],
            }
        ),
    )
    duration = transcript.segments[-1].end
    settings: dict[str, Any] = {
        "duration_seconds": duration,
        "sample_rate": sample_rate,
        "seed": seed,
        "audio_sha256": audio_digest,
        "requested_device": device,
        "config_mode": mode,
        "max_workers": max_workers,
        "features": list(features),
        "compute_baseline": "prosody" in features,
        "use_cache": False,
        "timing": "one_transcript_pass",
    }
    sources = None
    values: dict[str, float] = {}
    components: dict[str, dict[str, str]] = {}
    stage = "dependency"
    try:
        from ..audio_enrichment import enrich_transcript_audio

        if "prosody" in features:
            from ..prosody import PARSELMOUTH_AVAILABLE

            if not PARSELMOUTH_AVAILABLE:
                stage = "missing praat-parselmouth (install enrich-prosody)"
                raise ImportError(stage)

        stage = f"{device} device selection"
        resolved = resolve_device(device, allow_fallback=False, backend="torch")
        if emotion:
            stage = "checkpoint selection"
            from ..emotion import identify_emotion_sources

            sources = identify_emotion_sources(resolved.device, True, categorical, None, None)
        mixed = device == "cuda" and os.getenv("SLOWER_WHISPER_EMOTION_AUTOMIXED", "1") == "1"
        precision = ("float16-autocast" if mixed else "float32") if emotion else "native"
        print(
            format_preflight_banner(replace(resolved, compute_type=precision), mode),
            file=sys.stderr,
        )
        if device == "cuda":
            import torch

            torch.cuda.synchronize()
        stage = "transcript enrichment"
        with MemoryMonitor() as rss:
            start = time.perf_counter()
            enriched = enrich_transcript_audio(
                transcript,
                path,
                enable_prosody="prosody" in features,
                enable_emotion=emotion,
                enable_categorical_emotion=categorical,
                compute_baseline="prosody" in features,
                device=resolved.device,
                max_workers=max_workers,
                use_cache=False,
                _emotion_sources=sources,
            )
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        if not math.isfinite(elapsed) or elapsed <= 0 or len(enriched.segments) != count:
            raise ValueError("Invalid benchmark interval or changed selection")
        errors, components = _coverage(enriched, features, sources)
        metadata = (enriched.meta or {}).get("audio_enrichment", {})
        if "effective_workers" in metadata:
            settings["effective_workers"] = metadata["effective_workers"]
        if "prosody" in features and not metadata.get("speaker_baseline_computed"):
            errors = [f"Segment {s.id}: incomplete prosody baseline" for s in transcript.segments]
        if not errors:
            values.update(
                execution_time_seconds=elapsed,
                time_per_segment_ms=1000 * elapsed / count,
                segments_per_second=count / elapsed,
                throughput=duration / elapsed,
                rtf=elapsed / duration,
            )
            peak, mean = rss.get_peak_delta_mb(), rss.get_avg_delta_mb()
            if peak is not None and mean is not None:
                values.update(peak_memory_mb=peak, avg_memory_mb=mean)
    except Exception as exc:
        errors = [f"Segment {s.id}: {stage} ({type(exc).__name__})" for s in transcript.segments]
    runtime = common_runtime([v for k, v in components.items() if k != "prosody"])
    if components:
        runtime["backend"] = "audio-enrichment"
        runtime.setdefault("device", "cpu")
        if not emotion:
            runtime["compute_type"] = "native"
    settings["rss_interval_seconds"] = (
        MemoryMonitor.interval if "peak_memory_mb" in values else None
    )
    units = dict(UNITS)
    if "peak_memory_mb" in values:
        units.update(peak_memory_mb="MiB", avg_memory_mb="MiB")
    return inputs.result(
        "enrichment",
        "audio_enrichment",
        settings=settings,
        metrics=[
            metric(key, values.get(key), unit, count, count, "incomplete_enrichment")
            for key, unit in units.items()
        ],
        errors=errors,
        runtime=runtime,
        components=components,
    )
