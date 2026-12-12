"""The CI report and the quality gate must describe the exact same execution."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import ci_benchmarks as ci
from transcription.benchmark_cli import (
    BaselineFile,
    BenchmarkMetric,
    BenchmarkResult,
    BenchmarkRunner,
    compare_with_baseline,
    create_baseline_from_result,
    save_baseline,
)
from transcription.benchmarks import EvalSample


class LocalRun(BenchmarkRunner):
    def __init__(self, track, path):
        super().__init__(track, "smoke")
        self.path = path
        self.calls = 0
        self.wer = 10
        self.cer = 5
        self.elapsed = 1
        self.fail = False

    def get_samples(self, limit=None):
        self.calls += 1
        return [EvalSample("smoke", "one", self.path, reference_transcript="reference")]

    def evaluate_sample(self, sample):
        if self.fail:
            raise RuntimeError("private sample text")
        return {}

    def aggregate_metrics(self, rows):
        if not rows:
            return []
        metrics = [BenchmarkMetric("rtf", self.elapsed, "x")]
        if self.track == "asr":
            metrics.extend(
                [BenchmarkMetric("wer", self.wer, "%"), BenchmarkMetric("cer", self.cer, "%")]
            )
        else:
            metrics.append(BenchmarkMetric("latency_p99", None, "ms", reason="not_enough_samples"))
        return metrics


@pytest.fixture
def selection(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_BASELINES", str(tmp_path / "refs"))
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(tmp_path))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "report"))
    monkeypatch.delenv("BENCHMARK_LIMIT", raising=False)
    audio = tmp_path / "audio"
    audio.write_bytes(b"first selection")
    asr, stream = (LocalRun(name, audio) for name in ("asr", "streaming"))
    monkeypatch.setattr(
        ci, "get_benchmark_runner", lambda track, *args: asr if track == "asr" else stream
    )
    return tmp_path / "report", asr, stream


def document(directory: Path, filename: str):
    return json.loads((directory / filename).read_text())


def test_gate_reuses_result_and_excludes_timing_from_quality(selection, capsys):
    out, asr, stream = selection
    save_baseline(create_baseline_from_result(asr.run()))
    asr.elapsed = 100
    assert ci.main(["--gate"]) == 0
    assert (asr.calls, stream.calls) == (2, 1)
    compared = document(out, "asr-comparison.json")
    raw = document(out, "asr-results.json")
    assert compared["current_result"] == raw
    assert BenchmarkResult.from_dict(raw).samples_evaluated == 1
    assert {r["metric"]: r["threshold"] for r in compared["results"]} == {"wer": 0.10, "cer": 0.05}
    assert document(out, "streaming-results.json")["receipt"]["measurement"] == "partial"
    report = (out / "SUMMARY.md").read_text()
    assert "Unavailable (not_enough_samples)" in report
    assert "Gate passed" in report
    assert report in capsys.readouterr().out


@pytest.mark.parametrize("failure", ["input", "missing", "failed", "limit", "wer", "cer"])
def test_gate_cannot_pass_without_a_matching_result(selection, failure):
    out, asr, stream = selection
    if failure != "missing":
        save_baseline(create_baseline_from_result(asr.run()))
    if failure == "input":
        asr.path.write_bytes(b"second selection")
    elif failure == "failed":
        asr.fail = True
    elif failure == "wer":
        asr.wer = 11.01
    elif failure == "cer":
        asr.cer = 5.26
    flags = ["--limit", "1"] if failure == "limit" else []
    assert ci.main(["--gate", "--track", "asr", *flags]) == 1
    assert not stream.calls
    assert "Gate failed" in (out / "SUMMARY.md").read_text()
    assert "private sample text" not in (out / "asr-results.json").read_text()


def test_report_regression_is_nonblocking_and_export_uses_original_run(selection):
    out, asr, _ = selection
    save_baseline(create_baseline_from_result(asr.run()))
    asr.cer = 100
    assert ci.main(["--track", "asr", "--export"]) == 0
    assert not document(out, "asr-comparison.json")["overall_passed"]
    assert "Outside tolerance" in (out / "SUMMARY.md").read_text()
    candidate = BaselineFile.from_dict(document(out, "baselines/asr/smoke.json"))
    assert candidate.source_result == document(out, "asr-results.json")
    assert asr.calls == 2


def test_invalid_selection_does_not_hide_behind_an_empty_comparison(selection):
    _, asr, _ = selection
    result = asr.run()
    baseline = create_baseline_from_result(result)
    for names in (frozenset(), frozenset(["unknown", "wer"])):
        assert not compare_with_baseline(result, baseline, metric_names=names).overall_passed


def test_broken_optional_measurement_is_reported_separately(selection):
    out, asr, stream = selection
    save_baseline(create_baseline_from_result(asr.run()))
    stream.fail = True
    assert ci.main(["--gate"]) == 0
    report = (out / "SUMMARY.md").read_text()
    assert "invalidated" in report
    assert "0 evaluated, 1 failed" in report


@pytest.mark.parametrize(
    "args", [["--limit", "0"], ["--gate", "--save"], ["--gate", "--track", "streaming"]]
)
def test_invalid_invocations_do_not_evaluate(selection, args):
    _, asr, stream = selection
    with pytest.raises(SystemExit, match="2"):
        ci.main(args)
    assert asr.calls == stream.calls == 0
