"""Duration and timing shared by the offline and incremental ASR tracks."""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import chain
from pathlib import Path
from statistics import median
from typing import Any

from .results import BenchmarkMetric

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 3_200


def pcm_blocks(path: Path) -> Iterator[bytes]:
    """Decode the first audio stream to 200 ms of mono S16LE at a time, including EOF."""
    import av

    with av.open(str(path)) as source:
        resampler = av.AudioResampler(
            format="s16", layout="mono", rate=SAMPLE_RATE, frame_size=CHUNK_SAMPLES
        )
        for frame in chain(source.decode(audio=0), (None,)):
            for block in resampler.resample(frame):
                # Planes can include alignment padding. Send only complete PCM samples.
                yield block.to_ndarray().astype("<i2", copy=False).tobytes()


def duration_seconds(path: Path) -> float:
    """Use container sample timing, or count decoded samples for unindexed audio."""
    import av

    with av.open(str(path)) as source:
        stream = source.streams.audio[0]
        if stream.duration and stream.duration > 0 and stream.time_base:
            return float(stream.duration * stream.time_base)
    return sum(len(block) // 2 for block in pcm_blocks(path)) / SAMPLE_RATE


def timing_metrics(rows: list[dict[str, Any]], *, streaming: bool) -> list[BenchmarkMetric]:
    """Use total elapsed and audio seconds so that short clips do not dominate RTF."""
    if not rows:
        return []
    audio = math.fsum(row["audio_duration_s"] for row in rows)
    elapsed = math.fsum(row["latency_total_ms"] for row in rows) / 1000
    completion = median(row["latency_total_ms"] for row in rows)
    metrics = [
        BenchmarkMetric(
            "completion_p50", completion, "ms", "Median time to complete one recording"
        ),
        BenchmarkMetric(
            "rtf", elapsed / audio if audio > 0 else None, "x", "Wall seconds per audio second"
        ),
        BenchmarkMetric(
            "throughput",
            audio / elapsed if elapsed > 0 else None,
            "audio s/s",
            "Audio seconds processed per wall second",
        ),
    ]
    if streaming:
        latencies = sorted(
            row["latency_first_revision_ms"]
            for row in rows
            if row["latency_first_revision_ms"] is not None
        )
        metrics.extend(
            [
                BenchmarkMetric(
                    "latency_p50",
                    median(latencies) if latencies else None,
                    "ms",
                    "Median time to the first nonempty revision",
                    measured_count=len(latencies),
                    total_count=len(rows),
                    reason=None if latencies else "no_text_revision",
                ),
                BenchmarkMetric(
                    "latency_p99",
                    latencies[math.ceil(0.99 * len(latencies)) - 1]
                    if len(latencies) >= 100
                    else None,
                    "ms",
                    "99th percentile time to first nonempty revision (nearest rank, n >= 100)",
                    measured_count=len(latencies) if len(latencies) >= 100 else 0,
                    total_count=len(rows),
                    reason=None if len(latencies) >= 100 else "fewer_than_100_text_revisions",
                ),
            ]
        )
    return metrics
