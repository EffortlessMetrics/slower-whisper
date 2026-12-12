"""Report reader covers current, detailed, promoted and historical evidence."""

from __future__ import annotations

import json

import pytest

from benchmarks import compare_results
from transcription.benchmark.baselines import create_baseline_from_result
from transcription.benchmark.results import BenchmarkMetric, BenchmarkResult


def run_report(*, score=0.4, unit="fraction", name="wer", **changes):
    params = {
        "track": "asr",
        "dataset": "smoke",
        "split": "smoke",
        "samples_evaluated": 2,
        "samples_failed": 0,
        "metrics": [BenchmarkMetric(name, score, unit)],
        "dataset_digest": "a" * 64,
        "manifest_digest": "b" * 64,
    }
    return BenchmarkResult(**(params | changes))


def compare(tmp_path, before, after, *options):
    paths = [tmp_path / name for name in ("before.json", "after.json")]
    for path, data in zip(paths, (before, after), strict=True):
        path.write_text(json.dumps(data))
    return compare_results.main(["--before", str(paths[0]), "--after", str(paths[1]), *options])


@pytest.mark.parametrize(
    ("name", "score", "change"),
    [
        ("wer", 0.3, "better"),
        ("der", 0.5, "worse"),
        ("throughput", 0.5, "better"),
        ("f1_macro", 0.5, "better"),
        ("enriched_win_rate", 0, "worse"),
        ("closed_set_top1", 0.6, "better"),
        ("known_correct_accept_rate", 0.6, "better"),
        ("unknown_false_accept_rate", 0.6, "worse"),
        ("rtf", 0.4, "unchanged"),
    ],
)
def test_comparison_uses_real_metric_direction_and_preserves_zero(
    tmp_path, capsys, name, score, change
):
    first, second = run_report(name=name), run_report(score=score, name=name)
    assert compare(tmp_path, first.to_dict(), {"benchmark_result": second.to_dict()}) == 0
    text = capsys.readouterr().out
    assert name in text and "fraction" in text and change in text.lower()
    assert first.receipt.run_id in text and second.receipt.run_id in text
    assert "synthetic_smoke" in text


def test_differences_in_settings_are_visible_and_no_quality_verdict_is_inferred(tmp_path, capsys):
    old = run_report(config={"model": "one"})
    new = run_report(config={"model": "two"}, score=0.2)
    assert compare(tmp_path, old.to_dict(), {"current_result": new.to_dict()}) == 0
    report = capsys.readouterr().out.lower()
    assert "configuration differs" in report and "better" not in report and "worse" not in report


@pytest.mark.parametrize(
    "changes",
    [
        {"split": "development"},
        {"dataset": "ami"},
        {"track": "streaming"},
        {"dataset_digest": "c" * 64},
        {"dataset_digest": None},
        {"manifest_digest": "c" * 64},
        {"unit": "%"},
        {"score": None},
        {"samples_evaluated": 3},
        {"samples_failed": 1},
        {"config": {"runtime": {"backend": "stub"}}},
        {"config": {"evaluator": "different"}},
        {"name": "different"},
        {"metrics": [BenchmarkMetric("wer", 0.1, "fraction", measured_count=1, total_count=2)]},
    ],
)
def test_different_or_unmeasured_selections_never_pass(tmp_path, capsys, changes):
    before = run_report().to_dict()
    assert compare(tmp_path, before, run_report(**changes).to_dict()) == 1
    output = capsys.readouterr()
    assert output.err and "better" not in output.out.lower()


def test_incomplete_metric_is_visible_but_does_not_hide_complete_values(tmp_path, capsys):
    original = run_report()
    newer = run_report(
        metrics=[
            BenchmarkMetric("wer", 0, "fraction"),
            BenchmarkMetric("latency_p99", None, "ms", reason="insufficient_samples"),
        ]
    )
    assert compare(tmp_path, original.to_dict(), newer.to_dict()) == 0
    text = capsys.readouterr().out
    assert "latency_p99" in text and "insufficient_samples" in text and "wer" in text
    assert "average delta" not in text.lower()


def test_promoted_source_is_verified_before_comparison(tmp_path):
    first = run_report()
    baseline = create_baseline_from_result(first).to_dict()
    assert compare(tmp_path, baseline, first.to_dict()) == 0
    baseline["source_result"]["metrics"][0]["value"] = 0.9
    assert compare(tmp_path, baseline, first.to_dict()) == 1


def test_detailed_score_cannot_contradict_or_replace_the_retained_result(tmp_path):
    first = run_report(track="semantic", name="clarity", score=6, unit="/10")
    report = {"benchmark_result": first.to_dict(), "aggregate_scores": {"avg_clarity": 6}}
    assert compare(tmp_path, report, report) == 0
    report["aggregate_scores"]["avg_clarity"] = 8
    assert compare(tmp_path, report, report) == 1


def test_old_summaries_show_only_existing_values_and_no_synthetic_win(tmp_path, capsys):
    left = {"aggregate_scores": {"quality": 0, "coverage": 2, "clarity": None}}
    right = {"aggregate_scores": {"quality": 1, "other": 4, "clarity": None}}
    assert compare(tmp_path, left, right) == 0
    out = capsys.readouterr().out.lower()
    assert (
        "unverified" in out and "unavailable" in out and "better" not in out and "worse" not in out
    )
    assert compare(tmp_path, left, run_report().to_dict()) == 1
    assert compare(tmp_path, {}, {}) == 1


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {"benchmark_result": {}},
        {"aggregate_scores": {"a": True}},
        {"aggregate_scores": {"a": float("nan")}},
        {"aggregate_scores": {"a": None}},
        {"aggregate_scores": {"a": "0.1"}},
    ],
)
def test_unreadable_reports_have_a_nonzero_exit_without_traceback(tmp_path, capsys, bad):
    assert compare(tmp_path, bad, bad) == 1
    assert "traceback" not in capsys.readouterr().err.lower()


def test_optional_failure_analysis_uses_counts_without_printing_case_ids(tmp_path, capsys):
    first = {
        "benchmark_result": run_report().to_dict(),
        "failure_analysis": {"bad_cases": ["private-1"], "categories": {"omissions": 1}},
    }
    second = {
        "benchmark_result": run_report().to_dict(),
        "failure_analysis": {"bad_cases": [], "categories": {"omissions": 0}},
    }
    assert compare(tmp_path, first, second, "--show-failures") == 0
    out = capsys.readouterr().out
    assert "omissions" in out and "private-1" not in out


def test_enrichment_suites_pair_by_mode_and_length_and_reject_missing_repetitions(tmp_path, capsys):
    from benchmarks.benchmark_audio_enrich import BenchmarkResult as EnrichmentRow

    def suite(lengths):
        rows = []
        for length in lengths:
            result = run_report(
                track="enrichment",
                config={
                    "evaluator": "audio_enrichment",
                    "settings": {
                        "config_mode": "prosody",
                        "duration_seconds": length,
                        "requested_device": "cpu",
                    },
                },
                metrics=[
                    BenchmarkMetric(name, value, unit)
                    for name, value, unit in (
                        ("execution_time_seconds", 1, "s"),
                        ("segments_per_second", 2, "segments/s"),
                        ("time_per_segment_ms", 500, "ms"),
                        ("throughput", length, "x"),
                        ("rtf", 1 / length, "ratio"),
                    )
                ],
            )
            rows.append(EnrichmentRow.from_result(result).to_dict())
        return {"benchmark_info": {"total_runs": len(rows), "format_version": 2}, "results": rows}

    assert compare(tmp_path, suite([1, 2, 1]), suite([2, 1, 1])) == 0
    assert capsys.readouterr().out.count("segments_per_second") == 3
    assert compare(tmp_path, suite([1, 1]), suite([1])) == 1
    assert compare(tmp_path, suite([1]), suite([2])) == 1
    bad = suite([1])
    bad["results"][0]["execution_time_seconds"] = 0.1
    assert compare(tmp_path, suite([1]), bad) == 1


def test_voice_comparison_requires_evidence_and_exposes_threshold_change(tmp_path, capsys):
    def voice(threshold):
        return run_report(
            track="speaker_identity",
            dataset="synthetic_voices",
            name="closed_set_top1",
            config={"development_threshold": threshold},
        ).to_dict()

    first, second = voice(0.72), voice(0.83)
    assert compare(tmp_path, first, second) == 0
    output = capsys.readouterr().out
    assert "Development threshold 0.72 → 0.83" in output
    assert "Configuration differs" in output
    # Unlike a standalone canonical result, a detailed evaluation must replay.
    assert compare(tmp_path, first, {"benchmark_result": second, "scores": {}}) != 0


def test_detailed_speaker_reports_replay_before_comparison(tmp_path, monkeypatch, capsys):
    import test_voice_evaluation as voice

    vectors = voice.stub_model(monkeypatch)
    experiment = voice.runner(voice.manifest(tmp_path))
    experiment.run()
    first = experiment.report()
    vectors[9] = [0, 0, 1]
    experiment.run()
    second = experiment.report()
    assert compare(tmp_path, first, second) == 0
    output = capsys.readouterr().out
    assert "speaker_identity / synthetic_voices / test" in output
    assert "unknown_false_accept_rate [fraction]    1 → 0    -1    better" in output
    for report in (first, second):
        assert report["benchmark_result"]["receipt"]["run_id"] in output
