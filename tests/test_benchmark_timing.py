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


def test_both_modes_account_for_every_model_call_and_keep_distinct_receipts(
    tmp_path, monkeypatch, engines
):
    from transcription.benchmark.baselines import compare_with_baseline, create_baseline_from_result

    sample = clip(tmp_path)
    results = []
    for partials in (True, False):
        runner = StreamingBenchmarkRunner("streaming", "local", partial_results=partials)
        monkeypatch.setattr(runner, "get_samples", lambda limit: [sample])
        result = runner.run()
        assert result.config["partial_results"] is partials
        assert result.samples_evaluated == 1
        assert not result.samples_failed
        calls = [length for _, length in engines[1][-1].lengths]
        metrics = {m.name: m.value for m in result.metrics}
        assert metrics["model_calls"] == len(calls)
        assert metrics["submitted_audio_ratio"] == pytest.approx(sum(calls) / 34_026)
        assert metrics["peak_active_audio_bytes"] == 34_026 * 2
        assert calls[-1] == 34_026
        assert (len(calls) > 1) is partials
        assert engines[1][-1].closed
        results.append(BenchmarkResult.from_dict(result.to_dict()))
    interactive, final = results
    assert interactive.receipt.dataset_digest == final.receipt.dataset_digest
    assert interactive.receipt.config_hash != final.receipt.config_hash
    baseline = create_baseline_from_result(interactive)
    comparison = compare_with_baseline(final, baseline)
    assert "config_hash mismatch" in comparison.reasons
    assert not comparison.overall_passed


def test_streaming_quality_counts_each_final_once_and_excludes_scoring_time(
    tmp_path, monkeypatch, engines
):
    pytest.importorskip("jiwer")
    sample = clip(tmp_path)
    sample.reference_transcript = "Words, WORDS!"
    speech = b"\x00\x10" * 16_000
    blocks = [speech, b"\x00\x00" * 80_000, speech]
    monkeypatch.setattr(streaming, "pcm_blocks", lambda path: iter(blocks))
    times = iter([0.0, 0.25, 0.5])
    monkeypatch.setattr(streaming, "perf_counter", lambda: next(times))
    original = streaming.load_scorer

    def load_scorer():
        score = original()

        def check_clock(reference, hypothesis):
            assert next(times, None) is None
            assert reference == hypothesis == "words words"
            return score(reference, hypothesis)

        return check_clock

    monkeypatch.setattr(streaming, "load_scorer", load_scorer)
    runner = StreamingBenchmarkRunner("streaming", "local")
    row = runner.evaluate_sample(sample)
    assert row["final_wer"] == row["final_cer"] == 0
    assert row["latency_first_revision_ms"] == 250
    assert row["latency_total_ms"] == 500
    assert row["model_calls"] == 2
    assert row["submitted_audio_samples"] == 32_000
    assert row["input_samples"] == 112_000
    assert "words" not in str(row).lower()


def test_silence_is_zero_work_but_missing_words_are_counted(tmp_path, engines):
    pytest.importorskip("jiwer")
    runner = StreamingBenchmarkRunner("streaming", "local")
    silent = runner.evaluate_sample(clip(tmp_path, value=0))
    speech = runner.evaluate_sample(clip(tmp_path, frames=8000))
    metrics = {m.name: m for m in runner.aggregate_metrics([silent, speech])}
    assert silent["model_calls"] == silent["peak_active_audio_bytes"] == 0
    assert silent["final_wer"] == silent["final_cer"] == 100
    assert metrics["submitted_audio_ratio"].value == pytest.approx(16_000 / 50_026)
    assert metrics["peak_active_audio_bytes"].value == 32_000
    assert metrics["final_wer"].value == metrics["final_cer"].value == 50
    assert metrics["final_wer"].measured_count == metrics["final_wer"].total_count == 2
    assert metrics["latency_p50"].measured_count == 1


def test_streaming_reference_coverage_is_independent_of_timing(tmp_path, engines):
    pytest.importorskip("jiwer")
    runner = StreamingBenchmarkRunner("streaming", "local")
    sample = clip(tmp_path)
    covered = runner.evaluate_sample(sample)
    sample.reference_transcript = None
    missing = runner.evaluate_sample(sample)
    metrics = {m.name: m for m in runner.aggregate_metrics([covered, missing])}
    for name in ("final_wer", "final_cer"):
        metric = metrics[name]
        assert metric.value == 0
        assert (metric.measured_count, metric.total_count) == (1, 2)
        assert metric.reason == "missing_reference"
    assert metrics["latency_p50"].measured_count == 2


def test_no_scorer_keeps_timing_and_reports_unavailable_quality(tmp_path, monkeypatch, engines):
    def unavailable():
        raise ModuleNotFoundError(name="jiwer")

    monkeypatch.setattr(streaming, "load_scorer", unavailable)
    runner = StreamingBenchmarkRunner("streaming", "local")
    row = runner.evaluate_sample(clip(tmp_path))
    metrics = {m.name: m for m in runner.aggregate_metrics([row])}
    for name in ("final_wer", "final_cer"):
        assert metrics[name].value is None
        assert metrics[name].reason == "jiwer_not_installed"
    assert metrics["model_calls"].value > 0
    assert metrics["rtf"].value > 0


def test_incomplete_pcm_accounting_invalidates_the_result(tmp_path, monkeypatch, engines):
    from dataclasses import replace

    from transcription.incremental_asr import IncrementalASRSession

    original = IncrementalASRSession.metrics

    def lost_sample(session):
        metrics = original.__get__(session)
        return replace(metrics, absolute_samples_received=metrics.absolute_samples_received - 1)

    monkeypatch.setattr(IncrementalASRSession, "metrics", property(lost_sample))
    runner = StreamingBenchmarkRunner("streaming", "local")
    monkeypatch.setattr(runner, "get_samples", lambda limit: [clip(tmp_path)])
    result = runner.run()
    assert result.receipt.measurement == "invalidated"
    assert result.samples_failed == 1
    assert result.metrics == []
    assert engines[1][-1].closed


@pytest.mark.parametrize("action", ["run", "save-baseline", "compare"])
def test_final_only_on_other_tracks_fails_before_work(action, tmp_path, capsys, engines):
    from transcription.cli import main

    path = tmp_path / "report.json"
    args = ["benchmark", action, "--track", "asr", "--final-only", "--output", str(path)]
    assert main(args) == 1
    assert "--final-only requires --track streaming" in capsys.readouterr().err
    assert not engines[1] and not path.exists()


def test_invalid_streaming_option_does_not_start_a_runtime(engines):
    with pytest.raises(ValueError, match="partial_results"):
        StreamingBenchmarkRunner("streaming", "local", partial_results="false")
    assert not engines[1]


def test_broken_scoring_install_is_not_a_missing_optional_extra(tmp_path, monkeypatch, engines):
    def broken():
        raise ModuleNotFoundError(name="nested_dependency")

    monkeypatch.setattr(streaming, "load_scorer", broken)
    runner = StreamingBenchmarkRunner("streaming", "local")
    with pytest.raises(ModuleNotFoundError):
        runner.evaluate_sample(clip(tmp_path))
    assert engines[1][-1].closed


def test_final_only_cli_baseline_round_trip(tmp_path, monkeypatch, engines, capsys):
    from transcription.benchmark_cli import load_baseline
    from transcription.cli import main

    sample = clip(tmp_path)
    monkeypatch.setattr(StreamingBenchmarkRunner, "get_samples", lambda self, limit: [sample])
    monkeypatch.setenv("SLOWER_WHISPER_BASELINES", str(tmp_path / "baselines"))
    selection = ["--track", "streaming", "--dataset", "smoke"]

    for action in ("run", "save-baseline", "compare"):
        assert main(["benchmark", action, *selection, "--final-only"]) == 0
        output = capsys.readouterr().out
        assert "Partial results: False" in output
        assert "config_hash mismatch" not in output
        assert engines[1][-1].lengths == [(16000, 34026)]
        assert engines[1][-1].closed

    baseline = load_baseline("streaming", "smoke")
    assert baseline is not None
    assert baseline.metrics["model_calls"].value == 1
    assert main(["benchmark", "compare", *selection, "--gate"]) == 1
    assert "config_hash mismatch" in capsys.readouterr().out
    assert len(engines[1][-1].lengths) > 1
