"""Verify paired conversation fixtures before any scoring or provider access."""

from __future__ import annotations

import hashlib
import json
import shutil

import pytest

from scripts import fetch_datasets, validate_gold_labels
from transcription.benchmark.inventory import selected_samples
from transcription.benchmark.results import BenchmarkResult
from transcription.benchmark_cli import get_benchmark_runner
from transcription.benchmarks import benchmark_fixtures, list_available_benchmarks
from transcription.cli import main


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    for subfolder in ("datasets/semantic", "data/speaker_analytics_samples", "gold/semantic"):
        shutil.copytree(benchmark_fixtures() / subfolder, tmp_path / subfolder)
    shutil.copy(benchmark_fixtures() / "manifest_schema.json", tmp_path)
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(tmp_path))
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARKS", str(tmp_path / "empty"))
    return tmp_path / "datasets/semantic/smoke/manifest.json"


def test_runner_scores_real_segments_and_hashes_only_selected_pairs(catalog):
    runner = get_benchmark_runner("semantic", "smoke")
    sample = runner.get_samples(limit=1)[0]
    assert sample.id == "support_call"
    assert sample.audio_path is None
    with pytest.raises(ValueError, match="audio"):
        sample.require_audio()
    assert "double charged" in sample.reference_transcript
    assert "duplicate invoice" in sample.reference_summary
    scored = runner.evaluate_sample(sample)
    assert scored["tags_reason"] is None
    assert "tags_note" not in scored
    assert scored["risk_note"] == "severity_not_measured"
    first = runner.run(limit=1)
    full = runner.run()
    assert first.receipt.dataset_digest != full.receipt.dataset_digest
    assert first.receipt.manifest_digest == full.receipt.manifest_digest
    assert first.receipt.dataset_digest == runner.run(limit=1).receipt.dataset_digest
    info = list_available_benchmarks()["semantic-smoke"]
    assert info["available"] and info["available_tasks"] == ["semantic"]


@pytest.mark.parametrize("role", ["transcript", "gold"])
def test_preview_and_run_reject_a_changed_tail_only_when_selected(catalog, role):
    rows = json.loads(catalog.read_text())["samples"]
    path = catalog.parent / rows[-1][role]
    path.write_bytes(path.read_bytes() + b"\n")
    args = ["benchmark", "--track", "semantic", "--dataset", "semantic-smoke"]
    assert main([*args, "--dry-run", "--limit", "4"]) == 0
    assert main([*args, "--dry-run"]) == 1
    assert main([*args, "--mode", "tags"]) == 1
    with pytest.raises(ValueError, match="SHA-256"):
        selected_samples("semantic", "smoke", "smoke")
    assert not list_available_benchmarks()["semantic-smoke"]["available"]


@pytest.mark.parametrize(
    "invalid", ["id", "segment", "summary", "schema", "path", "hash", "transcript"]
)
def test_reject_unpaired_or_unusable_references_even_with_a_new_digest(catalog, invalid):
    manifest = json.loads(catalog.read_text())
    row = manifest["samples"][0]
    role = "transcript" if invalid == "transcript" else "gold"
    path = catalog.parent / row[role]
    data = json.loads(path.read_text())
    if invalid == "id":
        data["meeting_id"] = "design_review"
    elif invalid == "segment":
        data["topics"][0]["segment_ids"] = [550]
    elif invalid == "summary":
        data["summary"] = " "
    elif invalid == "schema":
        data["risks"][0]["severity"] = "unknown"
    elif invalid == "transcript":
        data["segments"] = []
    path.write_text(json.dumps(data))
    row[f"{role}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if invalid == "path":
        row["transcript"] = manifest["samples"][1]["transcript"]
        row["transcript_sha256"] = manifest["samples"][1]["transcript_sha256"]
    elif invalid == "hash":
        del row["gold_sha256"]
    catalog.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        selected_samples("semantic", "smoke", "smoke", 1)


def test_dataset_tool_finds_both_halves_without_an_audio_cache(catalog):
    data = json.loads(catalog.read_text())
    args = ("semantic-smoke", "semantic", catalog.parent, data)
    assert fetch_datasets._staged(*args)
    (catalog.parent / data["samples"][-1]["gold"]).unlink()
    assert not fetch_datasets._staged(*args)


def test_predictions_do_not_reuse_existing_annotations_or_modify_the_input(catalog):
    runner = get_benchmark_runner("semantic", "smoke")
    sample = runner.get_samples(1)[0]
    expected = runner.evaluate_sample(sample)
    transcript = sample.conversation.transcript
    assert not transcript.annotations
    transcript.annotations = {"semantic": {"keywords": ["billing", "support"]}}
    assert runner.evaluate_sample(sample) == expected
    assert transcript.annotations == {"semantic": {"keywords": ["billing", "support"]}}


def test_measured_tag_expectations_are_reproducible(catalog):
    manifest = json.loads(catalog.read_text())
    values = {m.name: m.value for m in get_benchmark_runner("semantic", "smoke").run().metrics}
    for key in ("topic_f1", "risk_f1", "action_f1"):
        expected = manifest["expected_baseline"][key]
        assert values[key] == pytest.approx(expected["value"], abs=expected["tolerance"])


def test_gold_vocabulary_covers_existing_labels_and_rejects_unknowns(catalog):
    folder = benchmark_fixtures() / "gold/semantic"
    count, errors, warnings = validate_gold_labels.validate_all(
        folder, folder / "schema.json", strict=True
    )
    assert count >= 10 and errors == warnings == 0
    path = folder / "support_call.json"
    data = json.loads(path.read_text())
    data["topics"][0]["label"] = "out_of_vocabulary"
    assert any(
        "controlled vocabulary" in warning
        for warning in validate_gold_labels.sanity_checks(data, path, strict=True)
    )


@pytest.mark.parametrize(("mode", "status"), [("both", "partial"), ("summary", "unavailable")])
def test_incomplete_mode_retains_report_and_fails(catalog, mode, status, monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    path = tmp_path / "result.json"
    assert (
        main(
            [
                "benchmark",
                "run",
                "--track",
                "semantic",
                "--dataset",
                "smoke",
                "--mode",
                mode,
                "--output",
                str(path),
            ]
        )
        == 1
    )
    result = BenchmarkResult.from_dict(json.loads(path.read_text()))
    assert result.receipt.measurement == status
    metrics = {m.name: m for m in result.metrics}
    assert metrics["faithfulness"].value is None
    assert metrics["faithfulness"].reason == "missing_api_key"
    if mode == "both":
        assert metrics["topic_f1"].measured_count == 5
