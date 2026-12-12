"""Exercise the real PCM, scheduling, inference adapter and revision path on CPU."""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from transcription import asr_engine
from transcription.benchmark import streaming
from transcription.benchmark.timing import duration_seconds, pcm_blocks, timing_metrics
from transcription.benchmark_cli import (
    ASRBenchmarkRunner,
    BenchmarkResult,
    StreamingBenchmarkRunner,
    handle_benchmark_run,
)
from transcription.benchmarks import EvalSample
from transcription.models import Segment, Transcript


@pytest.fixture
def engines(monkeypatch):
    instances = []

    class Engine:
        output = "words"
        fail = False

        def __init__(self, cfg):
            instances.append(self)
            self.cfg = cfg
            self.model_load_attempts = []
            self.lengths = []
            self.closed = False

        def transcribe_file(self, path):
            with wave.open(str(path)) as wav:
                self.lengths.append((wav.getframerate(), wav.getnframes()))
            if self.fail:
                raise ValueError("private error details")
            return Transcript(path.name, "en", [Segment(5, 0.0, 0.125, self.output)])

        def close(self):
            self.closed = True

    monkeypatch.setenv("SLOWER_WHISPER_DEVICE", "cpu")
    monkeypatch.setenv("SLOWER_WHISPER_MODEL", "base")
    monkeypatch.setenv("SLOWER_WHISPER_COMPUTE_TYPE", "int8")
    monkeypatch.setattr(asr_engine, "TranscriptionEngine", Engine)
    return Engine, instances


def clip(root: Path, frames=17_013, value=4096) -> EvalSample:
    path = root / "file.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "NONE"))
        wav.writeframes(value.to_bytes(2, "little") * frames)
    return EvalSample("local", "demo", path, reference_transcript="Words!")


def test_pcm_resamples_narrowband_and_flushes_partial_tail(tmp_path):
    sample = clip(tmp_path)
    blocks = list(pcm_blocks(sample.audio_path))
    assert all(len(block) == 6400 for block in blocks[:-1])
    assert len(blocks[-1]) == 4052
    assert sum(map(len, blocks)) / 32000 == duration_seconds(sample.audio_path) == 17013 / 8000


def test_streaming_revisions_use_one_runtime_and_retain_per_sample_timing(
    tmp_path, monkeypatch, engines
):
    runner = StreamingBenchmarkRunner("streaming", "local")
    sample = clip(tmp_path)
    monkeypatch.setattr(runner, "get_samples", lambda limit: [sample, sample])
    times = iter([0, 0.1, 0.25, 2.5, 2.8, 3.0])
    monkeypatch.setattr(streaming, "perf_counter", lambda: next(times))
    result = runner.run()
    assert result.samples_evaluated == 2
    assert result.samples_failed == 0
    assert len(engines[1]) == 1
    engine = engines[1][0]
    assert engine.closed
    assert engine.lengths[0] == (16000, 16000)
    assert engine.lengths[-1] == (16000, 34026)
    assert engine.lengths.count(engine.lengths[-1]) == 2
    metrics = {m.name: m for m in result.metrics}
    assert metrics["latency_p50"].value == pytest.approx(200)
    assert metrics["completion_p50"].value == pytest.approx(375)
    assert metrics["rtf"].value == pytest.approx(0.75 / (17013 / 4000))
    assert metrics["throughput"].value == pytest.approx((17013 / 4000) / 0.75)
    assert metrics["latency_p99"].value is None
    assert metrics["latency_p99"].reason == "fewer_than_100_text_revisions"
    assert result.receipt.measurement == "partial"
    assert result.receipt.model == "base"
    assert result.config["chunk_samples"] == 3200
    assert BenchmarkResult.from_dict(result.to_dict()).receipt == result.receipt


@pytest.mark.parametrize("speech", [True, False])
def test_missing_text_never_uses_completion_latency_as_first_text(tmp_path, engines, speech):
    engines[0].output = ""
    runner = StreamingBenchmarkRunner("streaming", "local")
    row = runner.evaluate_sample(clip(tmp_path, value=4096 if speech else 0))
    assert row["latency_first_revision_ms"] is None
    assert row["latency_total_ms"] > 0
    assert engines[1][0].closed
    metrics = {m.name: m for m in runner.aggregate_metrics([row])}
    assert metrics["latency_p50"].reason == "no_text_revision"
    assert metrics["rtf"].value > 0


def test_runtime_closes_on_failure_and_is_lazy_for_empty_selection(tmp_path, monkeypatch, engines):
    runner = StreamingBenchmarkRunner("streaming", "local")
    assert runner.run(limit=0).receipt.measurement == "unavailable"
    assert not engines[1]
    engines[0].fail = True
    monkeypatch.setattr(runner, "get_samples", lambda limit: [clip(tmp_path)])
    result = runner.run()
    assert result.receipt.measurement == "invalidated"
    assert result.samples_failed == 1
    assert engines[1][0].closed
    assert "private error" not in str(result.to_dict())


def test_p99_nearest_rank_and_duration_weighted_rtf():
    rows = [
        {"latency_first_revision_ms": n, "latency_total_ms": 200, "audio_duration_s": n}
        for n in range(1, 101)
    ]
    metrics = {m.name: m for m in timing_metrics(rows, streaming=True)}
    assert metrics["latency_p99"].value == 99
    assert metrics["rtf"].value == pytest.approx(20 / 5050)


def test_batch_timing_includes_file_call_and_excludes_scoring(tmp_path, monkeypatch, engines):
    pytest.importorskip("jiwer")
    runner = ASRBenchmarkRunner("asr", "local")
    times = iter([10, 10.25])
    monkeypatch.setattr("transcription.benchmark.asr.perf_counter", lambda: next(times))
    row = runner.evaluate_sample(clip(tmp_path, frames=16000))
    assert row["wer"] == row["cer"] == 0
    assert row["rtf"] == 0.125
    assert row["latency_total_ms"] == 250


def test_streaming_dry_run_uses_asr_manifest_without_loading_model(engines, capsys):
    assert handle_benchmark_run("streaming", "smoke", "test", None, None, False, dry_run=True) == 0
    assert "Samples defined: 3" in capsys.readouterr().out
    assert not engines[1]


def test_cpu_math_overrides_affect_identity_but_thread_context_stays_in_system_info(
    engines, monkeypatch
):
    runner = ASRBenchmarkRunner("asr", "smoke")
    engine = runner._load_engine()
    monkeypatch.delenv("ONEDNN_MAX_CPU_ISA", raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    runner._record_asr(engine)
    first = runner._generate_receipt()
    monkeypatch.setenv("ONEDNN_MAX_CPU_ISA", "AVX2")
    runner._record_asr(engine)
    assert runner.options["requested_cpu_math"]["ONEDNN_MAX_CPU_ISA"] == "AVX2"
    assert runner._generate_receipt().config_hash != first.config_hash
    monkeypatch.delenv("ONEDNN_MAX_CPU_ISA")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    runner._record_asr(engine)
    assert runner._generate_receipt().config_hash == first.config_hash
    info = runner._get_system_info()
    assert info["OMP_NUM_THREADS"] == 4
    assert info["faster-whisper"] and info["ctranslate2"]
