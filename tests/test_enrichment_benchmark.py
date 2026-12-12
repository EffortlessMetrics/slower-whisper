"""The synthetic benchmark measures the actual transcript path and the entire selection."""

from __future__ import annotations

import csv
import json
import os
import sys

import pytest

from benchmarks import benchmark_audio_enrich as harness
from benchmarks.results_reporter import BenchmarkReporter, generate_reports
from transcription.benchmark.results import BenchmarkResult


def read(row):
    data = row.to_dict()
    return BenchmarkResult.from_dict(data["benchmark_result"])


@pytest.fixture
def runner(tmp_path):
    return harness.AudioEnrichmentBenchmark(tmp_path, max_workers=2)


@pytest.fixture
def measured(monkeypatch):
    from transcription import audio_enrichment, emotion

    calls = []

    def enrich(transcript, wav_path, **kwargs):
        calls.append((transcript, wav_path, kwargs))
        for segment in transcript.segments:
            segment.audio_state = {
                "extraction_status": {
                    "prosody": "success",
                    "emotion_dimensional": "success",
                    "emotion_categorical": "success",
                    "errors": [],
                },
                "prosody": {
                    "energy": {"db_rms": -12.0},
                    "pitch": {"mean_hz": None},
                    "rate": {"syllables_per_sec": 1.0, "words_per_sec": 0.5},
                    "pauses": {"count": 0, "longest_ms": 0},
                },
                "emotion": {
                    "valence": {"score": 0.5},
                    "arousal": {"score": 0.2},
                    "dominance": {"score": 0.3},
                    "categorical": {"primary": "happy", "confidence": 0.9},
                },
            }
        transcript.meta = {"audio_enrichment": {"speaker_baseline_computed": True}}
        return transcript

    monkeypatch.setattr(audio_enrichment, "enrich_transcript_audio", enrich)
    monkeypatch.setattr(
        emotion, "identify_emotion_sources", lambda *a: pytest.fail("Unexpected model access")
    )
    return calls


@pytest.mark.parametrize(
    ("seconds", "count"), [(0.125, 1), (3.5, 1), (5, 1), (6.25, 2), (10.0000625, 3)]
)
def test_tail_covered_on_sample_boundaries(runner, seconds, count):
    segments = runner.create_test_segments(seconds)
    assert len(segments) == count
    assert [s.id for s in segments] == list(range(count))
    assert segments[0].start == 0 and segments[-1].end == seconds
    assert all(
        left.end == right.start for left, right in zip(segments[:-1], segments[1:], strict=True)
    )
    assert all(0 < s.end - s.start <= 5 for s in segments)


@pytest.mark.parametrize("value", [-1, 0, 0.00001, float("inf"), float("nan")])
def test_no_unmeasurable_durations_or_steps(runner, value):
    with pytest.raises(ValueError):
        runner.create_test_segments(value)
    with pytest.raises(ValueError):
        runner.create_test_segments(1, value)


def test_generation_is_deterministic_exact_and_independent_of_process_rng(runner, tmp_path):
    import numpy as np
    import soundfile as sf

    from benchmarks.test_audio_generator import generate_test_audio_file, generate_varying_audio

    state = np.random.get_state()
    one = runner.prepare_test_audio(31)
    two = generate_test_audio_file(tmp_path / "another.wav", 31)
    info = sf.info(one)
    assert info.frames == 31 * 16000 and info.channels == 1 and info.samplerate == 16000
    assert one.read_bytes() == two.read_bytes()
    assert len(generate_varying_audio(1.125)) == 18000
    assert all(np.array_equal(a, b) for a, b in zip(state, np.random.get_state(), strict=True))
    assert runner.prepare_test_audio(1.25) != runner.prepare_test_audio(1.5)
    one.write_bytes(b"invalid")
    assert runner.prepare_test_audio(31).read_bytes() == two.read_bytes()


def test_one_pass_no_invented_feature_timers_or_process_side_effects(measured, runner, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setitem(sys.modules, "psutil", None)
    row = runner.run_single_benchmark(6.25, "prosody", "cpu")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "7"
    assert len(measured) == 1
    transcript, _, kwargs = measured[0]
    assert len(transcript.segments) == 2
    assert kwargs["max_workers"] == 2 and kwargs["device"] == "cpu" and not kwargs["use_cache"]
    assert row.prosody_time_ms is None and row.emotion_time_ms is None
    assert row.peak_memory_mb is None and row.avg_memory_mb is None
    result = read(row)
    assert result.samples_evaluated == row.success_count == 2
    assert result.receipt.device == "cpu" and result.receipt.evidence == "synthetic_smoke"
    assert result.receipt.backend == "audio-enrichment"
    assert result.receipt.compute_type == "native"
    assert result.config["components"]["prosody"]["pitch_backend"] == "praat-parselmouth"
    assert result.receipt.measurement == "measured" and result.receipt.model is None
    assert result.config["settings"]["max_workers"] == 2
    assert result.receipt.dataset_digest
    assert result.receipt.manifest_digest is None
    metrics = {m.name: m.value for m in result.metrics}
    assert metrics["rtf"] == pytest.approx(row.execution_time_seconds / 6.25)
    assert metrics["throughput"] == pytest.approx(1 / metrics["rtf"])
    assert metrics["segments_per_second"] == pytest.approx(2 / row.execution_time_seconds)
    assert "peak_memory_mb" not in metrics


def test_missing_pitch_backend_never_counts_as_a_prosody_run(measured, runner, monkeypatch):
    from transcription import prosody

    monkeypatch.setattr(prosody, "PARSELMOUTH_AVAILABLE", False)
    row = runner.run_single_benchmark(6.25, "prosody")
    result = read(row)
    assert not measured
    assert result.receipt.measurement == "invalidated"
    assert result.receipt.device is None
    assert result.samples_failed == 2 and result.samples_evaluated == 0
    assert "praat-parselmouth" in result.errors[0]
    assert row.execution_time_seconds is None


@pytest.mark.parametrize("missing_field", ["status", "pitch", "energy", "rate", "pauses"])
def test_partial_features_are_failed_even_without_an_exception(
    measured, runner, monkeypatch, missing_field
):
    from transcription import audio_enrichment

    original = audio_enrichment.enrich_transcript_audio

    def missing(*args, **kwargs):
        transcript = original(*args, **kwargs)
        state = transcript.segments[-1].audio_state
        if missing_field == "status":
            state["extraction_status"]["prosody"] = "skipped"
        else:
            del state["prosody"][missing_field]
        return transcript

    monkeypatch.setattr(audio_enrichment, "enrich_transcript_audio", missing)
    row = runner.run_single_benchmark(6, "prosody")
    result = read(row)
    assert row.success_count == row.failure_count == 1
    assert (result.samples_evaluated, result.samples_failed) == (1, 1)
    assert result.receipt.measurement == "invalidated"
    assert row.segments_per_second is None
    assert all(m.value is None and m.reason for m in result.metrics)
    assert "prosody" in result.errors[0]


def test_exact_pinned_heads_are_used_and_separately_identified(measured, runner, monkeypatch):
    from transcription import emotion
    from transcription._emotion_source import Checkpoint, EmotionSources

    snapshots = EmotionSources(
        "cpu", Checkpoint("/private/a", None, "a" * 64), Checkpoint("example/b", "rev", "b" * 64)
    )
    monkeypatch.setattr(emotion, "identify_emotion_sources", lambda *args: snapshots)
    row = runner.run_single_benchmark(6.25, "categorical")
    result = read(row)
    assert measured[0][2]["_emotion_sources"] is snapshots
    assert result.receipt.model is None
    components = result.config["components"]
    assert components["dimensional"]["model_revision"] == "a" * 64
    assert components["categorical"]["model_revision"] == "b" * 64
    assert components["categorical"]["device"] == "cpu"
    assert components["prosody"]["device"] == "cpu"
    assert "/private/" not in json.dumps(row.to_dict())


def test_no_cuda_claim_when_unavailable(runner, measured, monkeypatch):
    from transcription import device

    monkeypatch.setattr(device, "_detect_torch_cuda", lambda: (False, 0, "absent"))
    result = read(runner.run_single_benchmark(1, "emotion", "cuda"))
    assert not measured and result.receipt.device is None
    assert result.receipt.measurement == "invalidated"
    assert all(m.value is None for m in result.metrics)
    with pytest.raises(ValueError, match="CPU"):
        runner.run_single_benchmark(1, "prosody", "cuda")


def test_duration_alone_selects_all_modes_without_expanding_the_preset(runner, monkeypatch):
    calls = []
    monkeypatch.setattr(
        runner, "run_single_benchmark", lambda *args: calls.append(args) or object()
    )
    runner.run_benchmark_suite(duration_seconds=1.25, devices=["cpu"])
    assert calls == [(1.25, mode, "cpu") for mode in runner.CONFIGS]


def test_failed_mode_stays_visible_and_prevents_cli_success(measured, tmp_path, monkeypatch):
    from transcription import audio_enrichment

    def fail(*args, **kwargs):
        raise RuntimeError("private model path")

    monkeypatch.setattr(audio_enrichment, "enrich_transcript_audio", fail)
    code = harness.main(["--duration", "5.5", "--config", "prosody", "--output-dir", str(tmp_path)])
    assert code == 1
    (path,) = tmp_path.glob("*.json")
    data = json.loads(path.read_text())
    assert data["benchmark_info"]["total_runs"] == 1
    assert "private model path" not in path.read_text()
    result = BenchmarkResult.from_dict(data["results"][0]["benchmark_result"])
    assert result.samples_failed == 2
    assert "invalidated" in path.with_suffix(".md").read_text()
    assert "invalidated" in path.with_suffix(".csv").read_text()


def test_json_csv_and_markdown_retain_same_runs_and_reject_drift(measured, runner):
    rows = runner.run_benchmark_suite("quick", ["prosody"], ["cpu"])
    first, second = [read(row) for row in rows]
    assert first.receipt.dataset_digest != second.receipt.dataset_digest
    path = runner.save_results(rows)
    reports = generate_reports(path)
    data = json.loads(path.read_text())
    assert data["benchmark_info"]["total_runs"] == 2
    csv_rows = list(csv.DictReader(reports["csv"].read_text().splitlines()))
    assert len(csv_rows) == 2
    for csv_row, result in zip(csv_rows, (first, second), strict=True):
        assert csv_row["run_id"] == result.receipt.run_id
        assert json.loads(csv_row["benchmark_result"]) == result.to_dict()
        assert result.receipt.run_id in reports["markdown"].read_text()
    data["results"][0]["success_count"] = 200
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        BenchmarkReporter(path)


def test_old_rows_never_get_an_invented_receipt(tmp_path):
    path = tmp_path / "legacy.json"
    path.write_text(
        json.dumps(
            {
                "benchmark_info": {"total_runs": 1},
                "results": [
                    {
                        "config": {
                            "device": "cpu",
                            "config_mode": "prosody",
                            "duration_seconds": 10,
                        },
                        "segments_processed": 2,
                        "success_count": 2,
                        "failure_count": 0,
                        "execution_time_seconds": 0.1,
                        "time_per_segment_ms": 50,
                        "segments_per_second": 20,
                    }
                ],
            }
        )
    )
    paths = generate_reports(path)
    assert "unverified" in paths["markdown"].read_text().lower()
    assert "run_id" not in paths["markdown"].read_text()
    assert "unverified" in paths["csv"].read_text().lower()


def test_bad_options_do_not_trigger_a_fallback_suite(tmp_path, capsys):
    for flags in (
        ["--duration", "0"],
        ["--duration", "nan"],
        ["--max-workers", "0"],
        ["--seed", "-1"],
        ["--device", "cuda"],
    ):
        assert harness.main(["--output-dir", str(tmp_path), "--config", "prosody", *flags]) == 1
        assert "Benchmark failed" in capsys.readouterr().err
    assert not list(tmp_path.glob("*.json"))


def test_missing_baseline_does_not_count_as_a_complete_measurement(measured, runner, monkeypatch):
    from transcription import audio_enrichment

    original = audio_enrichment.enrich_transcript_audio

    def uncalibrated(*args, **kwargs):
        transcript = original(*args, **kwargs)
        transcript.meta["audio_enrichment"]["speaker_baseline_computed"] = False
        return transcript

    monkeypatch.setattr(audio_enrichment, "enrich_transcript_audio", uncalibrated)
    result = read(runner.run_single_benchmark(1, "prosody"))
    assert result.receipt.measurement == "invalidated"
    assert result.samples_failed == 1 and "baseline" in result.errors[0]


def test_memory_sampler_stops_on_exception_and_includes_final_sample(monkeypatch):
    from types import SimpleNamespace

    from transcription.benchmark.enrichment import MemoryMonitor

    proc = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=100))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: proc))
    with pytest.raises(RuntimeError):
        with MemoryMonitor() as monitor:
            proc.memory_info = lambda: SimpleNamespace(rss=100 + 2**20)
            raise RuntimeError("stop")
    assert monitor.get_peak_delta_mb() == 1.0
    assert 0 < monitor.get_avg_delta_mb() <= 1
    assert not monitor._thread.is_alive()


def test_actual_pipeline_reuses_the_selected_sources(monkeypatch, runner):
    from transcription import audio_enrichment, emotion
    from transcription._emotion_source import Checkpoint, EmotionSources
    from transcription.exceptions import ConfigurationError
    from transcription.models import Transcript

    snapshots = EmotionSources("cpu", Checkpoint("example/test", "rev", "c" * 64), None)
    recognizers = []
    calls = []

    class Recognizer:
        def extract_emotion_dimensional(self, samples, sample_rate):
            calls.append((len(samples), sample_rate))
            return {
                name: {"score": 0.5, "level": "neutral"}
                for name in ("arousal", "dominance", "valence")
            }

    def bind(**kwargs):
        recognizers.append(kwargs)
        return Recognizer()

    monkeypatch.setattr(emotion, "identify_emotion_sources", lambda *args: snapshots)
    monkeypatch.setattr(audio_enrichment, "get_emotion_recognizer", bind)
    result = read(runner.run_single_benchmark(6.25, "emotion"))
    assert len(recognizers) == 1 and recognizers[0]["sources"] is snapshots
    assert calls == [(80000, 16000), (20000, 16000)]
    assert result.receipt.measurement == "measured"
    assert result.receipt.model_revision == "c" * 64
    assert result.config["settings"]["effective_workers"] == 2
    transcript = Transcript(
        file_name="example.wav", language="en", segments=runner.create_test_segments(1)
    )
    with pytest.raises(ConfigurationError):
        audio_enrichment.enrich_transcript_audio(
            transcript, runner.prepare_test_audio(1), _emotion_sources=snapshots, device="cuda"
        )
