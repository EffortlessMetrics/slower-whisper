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
    return json.loads((directory / filename).read_text(encoding="utf-8"))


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
    report = (out / "SUMMARY.md").read_text(encoding="utf-8")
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
    assert "Gate failed" in (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert "private sample text" not in (out / "asr-results.json").read_text(encoding="utf-8")


def test_report_regression_is_nonblocking_and_export_uses_original_run(selection):
    out, asr, _ = selection
    save_baseline(create_baseline_from_result(asr.run()))
    asr.cer = 100
    assert ci.main(["--track", "asr", "--export"]) == 0
    assert not document(out, "asr-comparison.json")["overall_passed"]
    assert "Outside tolerance" in (out / "SUMMARY.md").read_text(encoding="utf-8")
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
    report = (out / "SUMMARY.md").read_text(encoding="utf-8")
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


@pytest.mark.parametrize("defect", ["comparison", "summary", "dataset", "gate", "missing"])
def test_read_back_report_reproduces_the_decision_without_repeating_inference(selection, defect):
    from scripts.verify_benchmark_report import verify_report

    out, asr, stream = selection
    save_baseline(create_baseline_from_result(asr.run()))
    assert ci.main(["--gate"]) == 0
    verify_report(out, "all", gate=True)
    if defect == "comparison":
        comparison = document(out, "asr-comparison.json")
        comparison["results"][0]["threshold"] = 0.99
        (out / "asr-comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
    elif defect == "summary":
        summary = out / "SUMMARY.md"
        summary.write_text(
            summary.read_text(encoding="utf-8").replace("Gate passed", "Gate failed"),
            encoding="utf-8",
        )
    elif defect == "dataset":
        raw = document(out, "streaming-results.json")
        raw["receipt"]["dataset_digest"] = "a" * 64
        (out / "streaming-results.json").write_text(json.dumps(raw), encoding="utf-8")
    elif defect == "gate":
        asr.wer = 20
        assert ci.main(["--track", "asr", "--gate"]) == 1
    else:
        (out / "streaming-results.json").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        verify_report(out, "all", gate=True)
    assert (asr.calls, stream.calls) == (3 if defect == "gate" else 2, 1)


def test_read_back_candidate_must_match_retained_run(selection):
    from scripts.verify_benchmark_report import verify_report

    out, asr, _ = selection
    assert ci.main(["--track", "asr", "--export"]) == 0
    verify_report(out, "asr", candidates=True)
    other = create_baseline_from_result(asr.run())
    (out / "baselines/asr/smoke.json").write_text(json.dumps(other.to_dict()), encoding="utf-8")
    with pytest.raises(ValueError, match="candidate did not come from this run"):
        verify_report(out, "asr", candidates=True)


def test_empty_environment_values_use_the_original_defaults(selection, monkeypatch):
    monkeypatch.setenv("RESULTS_DIR", "")
    monkeypatch.setenv("BENCHMARK_LIMIT", "")
    args = ci._arguments([])
    assert args.limit is None and args.output == Path("benchmark-results")
    monkeypatch.setenv("BENCHMARK_LIMIT", "0")
    with pytest.raises(SystemExit):
        ci._arguments([])


def test_asr_quality_gate_ignores_timing_on_an_external_dataset(selection):
    out, asr, _ = selection
    asr.dataset = "librispeech"
    save_baseline(create_baseline_from_result(asr.run(), thresholds={"wer": 0.04}))
    asr.elapsed = 1000
    assert ci.main(["--track", "asr", "--dataset", asr.dataset, "--gate"]) == 0
    metrics = document(out, "asr-comparison.json")["results"]
    assert {row["metric"]: row["threshold"] for row in metrics} == {"wer": 0.04, "cer": 0.1}


def test_second_run_forgets_previous_generated_files_and_preserves_other_files(selection):
    from scripts.verify_benchmark_report import verify_report

    out, asr, stream = selection
    saved = save_baseline(create_baseline_from_result(asr.run()))
    assert ci.main(["--export"]) == 0
    saved.unlink()
    notes = out / "notes"
    notes.write_text("keep me", encoding="utf-8")
    assert ci.main(["--track", "asr"]) == 0
    verify_report(out, "asr")
    assert not (out / "asr-comparison.json").exists()
    assert not list(out.glob("streaming-*"))
    assert not list(out.glob("baselines/*/*.json"))
    assert notes.read_text(encoding="utf-8") == "keep me"

    def failure(*args, **kwargs):
        raise ValueError("private text")

    saved = save_baseline(create_baseline_from_result(asr.run()))
    stream.run = failure
    assert ci.main(["--gate"]) == 0
    verify_report(out, "all", gate=True)
    assert "private text" not in (out / "SUMMARY.md").read_text(encoding="utf-8")
    assert not list(out.glob("streaming-*"))
    assert saved.is_file()


def test_failed_second_track_cannot_promote_a_partial_set(selection):
    out, asr, stream = selection
    saved = save_baseline(create_baseline_from_result(asr.run()))
    before = saved.read_bytes()
    asr.wer = 50
    stream.fail = True
    assert ci.main(["--save"]) == 1
    assert saved.read_bytes() == before
    assert not list(out.glob("baselines/*/*.json"))


@pytest.mark.parametrize("previous", [False, True])
def test_promotion_preserves_the_comparison_against_the_original_reference(selection, previous):
    from scripts.verify_benchmark_report import verify_report

    out, asr, stream = selection
    if previous:
        save_baseline(create_baseline_from_result(asr.run()))
    asr.wer = 20
    assert ci.main(["--save"]) == 0
    assert (out / "asr-comparison.json").exists() == previous
    if previous:
        assert not document(out, "asr-comparison.json")["overall_passed"]
    for name in ("asr", "streaming"):
        saved = document(out.parent / "refs", f"{name}/smoke.json")
        assert saved["source_result"] == document(out, f"{name}-results.json")
    verify_report(out, "all")
    assert (asr.calls, stream.calls) == (1 + previous, 1)


def test_corrupt_comparison_write_is_an_error_even_for_optional_timing(selection, monkeypatch):
    out, asr, stream = selection
    for runner in (asr, stream):
        save_baseline(create_baseline_from_result(runner.run()))
    write = ci.write_document

    def broken(path, data):
        if path.name == "streaming-comparison.json":
            raise OSError("write error")
        write(path, data)

    monkeypatch.setattr(ci, "write_document", broken)
    assert ci.main(["--gate"]) == 1
    assert not (out / "streaming-results.json").exists()


@pytest.mark.parametrize("defect", ["summary", "legacy", "reference", "candidate_limits"])
def test_readback_rejects_extra_verdicts_and_corrupt_or_legacy_evidence(selection, defect):
    from scripts.verify_benchmark_report import verify_report

    out, asr, _ = selection
    save_baseline(create_baseline_from_result(asr.run()))
    assert ci.main(["--track", "asr", "--export"]) == 0
    summary = out / "SUMMARY.md"
    candidate = out / "baselines/asr/smoke.json"
    if defect == "summary":
        with summary.open("a", encoding="utf-8") as f:
            f.write("\n### asr / smoke\nGate failed.\n")
    elif defect == "reference":
        ref = out / "asr-reference.json"
        ref.write_text('{"baseline":null}', encoding="utf-8")
    else:
        raw = document(candidate.parent, candidate.name)
        if defect == "legacy":
            raw["schema_version"] = 1
        raw["metrics"]["cer"]["threshold"] = 0.99
        candidate.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        verify_report(out, "asr", candidates=True)


def test_failed_accuracy_gate_still_has_verifiable_evidence(selection):
    from scripts.verify_benchmark_report import verify_report

    out, asr, _ = selection
    save_baseline(create_baseline_from_result(asr.run()))
    asr.wer = 20
    assert ci.main(["--gate"]) == 1
    verify_report(out, "all", gate=True, expect_failed_gate=True)
    with pytest.raises(ValueError):
        verify_report(out, "all", gate=True)
    asr.wer = 10
    assert ci.main(["--gate"]) == 0
    with pytest.raises(ValueError):
        verify_report(out, "all", gate=True, expect_failed_gate=True)


def test_late_write_failure_rolls_back_both_the_report_and_references(selection, monkeypatch):
    from scripts.verify_benchmark_report import verify_report

    out, asr, _ = selection
    assert ci.main(["--save"]) == 0
    before = {path: path.read_bytes() for path in out.parent.rglob("*") if path.is_file()}
    atomic = ci.atomic_text
    calls = []

    def fail_second(path):
        if (out.parent / "refs") in path.parents:
            calls.append(path.parent.name)
            if path.parent.name == "streaming":
                raise OSError("out of space")
        return atomic(path)

    monkeypatch.setattr(ci, "atomic_text", fail_second)
    asr.wer = 24
    assert ci.main(["--save"]) == 1
    assert calls == ["asr", "streaming", "asr"]
    assert {path: path.read_bytes() for path in out.parent.rglob("*") if path.is_file()} == before
    verify_report(out, "all", candidates=True)


def test_unrelated_or_live_baselines_cannot_be_treated_as_stale_output(selection, monkeypatch):
    out, asr, _ = selection
    monkeypatch.setenv("SLOWER_WHISPER_BASELINES", str(out / "baselines"))
    baseline = save_baseline(create_baseline_from_result(asr.run()))
    before = baseline.read_bytes()
    assert ci.main([]) == 1
    assert baseline.read_bytes() == before
    monkeypatch.setenv("SLOWER_WHISPER_BASELINES", str(out.parent / "refs"))
    assert ci.main(["--save"]) == 1
    assert baseline.read_bytes() == before


def test_ci_requires_the_checkout_reference_but_a_historical_report_is_still_readable(selection):
    from scripts.verify_benchmark_report import verify_report

    out, asr, stream = selection
    save_baseline(create_baseline_from_result(asr.run()))
    assert ci.main(["--gate"]) == 0
    verify_report(out, "all", gate=True, check_reference=True)
    save_baseline(create_baseline_from_result(stream.run()))
    with pytest.raises(ValueError, match="streaming reference"):
        verify_report(out, "all", gate=True, check_reference=True)
    asr.wer = 20
    save_baseline(create_baseline_from_result(asr.run()))
    with pytest.raises(ValueError, match="asr reference"):
        verify_report(out, "all", gate=True, check_reference=True)
    verify_report(out, "all", gate=True)
