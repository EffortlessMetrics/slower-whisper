"""Exercise benchmark persistence with small, explicit test inputs and no installed model."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from transcription import build_info
from transcription.benchmark.results import content_digest
from transcription.benchmark_cli import (
    BaselineFile,
    BenchmarkMetric,
    BenchmarkResult,
    BenchmarkRunner,
    EmotionBenchmarkRunner,
    SemanticBenchmarkRunner,
    compare_with_baseline,
    create_baseline_from_result,
    handle_benchmark_run,
    load_baseline,
    save_baseline,
)
from transcription.benchmarks import EvalSample
from transcription.receipt import compute_config_hash


class FixtureRunner(BenchmarkRunner):
    def __init__(self, root: Path, track="asr", dataset="smoke"):
        super().__init__(track, dataset)
        self.sample = EvalSample(
            dataset, "sample", root / "one.wav", reference_transcript="private text"
        )
        self.options["settings"] = {"path": Path("relative/model"), "sizes": (5, 3)}
        self.metric = BenchmarkMetric("accuracy", 90, "%")

    def get_samples(self, limit=None):
        return [self.sample]

    def evaluate_sample(self, sample):
        self.runtime.update(backend="fixture", device="cpu", compute_type="int8")
        return {"id": sample.id}

    def aggregate_metrics(self, sample_results):
        return [self.metric] if sample_results else []


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(tmp_path))
    monkeypatch.setenv("SLOWER_WHISPER_BASELINES", str(tmp_path / "baselines"))
    manifest = tmp_path / "datasets/asr/smoke/manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"samples":[]}')
    (tmp_path / "one.wav").write_bytes(b"fixture audio")
    return tmp_path


@pytest.mark.parametrize("track", ["asr", "diarization", "streaming", "semantic", "emotion"])
def test_canonical_result_roundtrip_outside_checkout(inputs, track, monkeypatch):
    monkeypatch.chdir(inputs)
    runner = FixtureRunner(inputs, track)
    if track == "semantic":
        runner.options["mode"] = "tags"
    first = runner.run()
    path = inputs / "reports/first.json"
    first.write(path)
    stored = json.loads(path.read_text())
    assert stored == first.to_dict() == BenchmarkResult.from_dict(stored).to_dict()
    assert stored["schema_version"] == stored["receipt"]["schema_version"] == 1
    assert stored["config"]["settings"] == {"path": "relative/model", "sizes": [5, 3]}
    assert stored["receipt"]["config_hash"] == compute_config_hash(stored["config"])
    assert stored["receipt"]["evidence"] == "synthetic_smoke"
    assert stored["receipt"]["measurement"] == "measured"
    assert stored["receipt"]["device"] == "cpu" and stored["receipt"]["compute_type"] == "int8"
    assert ("mode" in stored["receipt"]) == (track == "semantic")
    assert "private text" not in path.read_text() and "fixture audio" not in path.read_text()
    assert str(inputs) not in path.read_text()
    runner.options["settings"] = {"sizes": [5, 3], "path": "relative/model"}
    second = runner.run()
    assert first.receipt.stable_projection() == second.receipt.stable_projection()
    assert first.receipt.run_id != second.receipt.run_id
    assert first.receipt.created_at != second.receipt.created_at
    first.write(path)
    assert json.loads(path.read_text()) == stored


def test_unrelated_git_and_environment_never_supply_build_identity(inputs, monkeypatch):
    monkeypatch.chdir(inputs)
    monkeypatch.setenv("GITHUB_SHA", "e" * 40)
    monkeypatch.setattr(build_info._build_info, "SOURCE_COMMIT", None, raising=False)
    monkeypatch.setattr(build_info._build_info, "BUILD_ID", None, raising=False)
    git = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="abcdef1234"))
    monkeypatch.setattr(subprocess, "run", git)
    result = FixtureRunner(inputs).run()
    baseline = create_baseline_from_result(result)
    for document in [result.to_dict(), baseline.to_dict()]:
        assert "git_commit" not in document["receipt"]
        assert "build_id" not in document["receipt"]
    git.assert_not_called()


def test_package_identity_survives_promotion_in_another_environment(inputs, monkeypatch):
    monkeypatch.setattr(build_info._build_info, "SOURCE_COMMIT", "a" * 40, raising=False)
    monkeypatch.setattr(build_info._build_info, "BUILD_ID", "artifact-123", raising=False)
    document = FixtureRunner(inputs).run().to_dict()
    monkeypatch.setattr(build_info._build_info, "SOURCE_COMMIT", "b" * 40)
    monkeypatch.setattr(build_info._build_info, "BUILD_ID", "artifact-456")
    baseline = create_baseline_from_result(BenchmarkResult.from_dict(document))
    path = save_baseline(baseline)
    stored = json.loads(path.read_text())
    assert stored["source_sha256"] == content_digest(document)
    assert stored["source_result"] == document
    assert stored["receipt"] == document["receipt"]
    assert stored["receipt"]["git_commit"] == "a" * 40
    assert stored["receipt"]["build_id"] == "artifact-123"
    assert load_baseline("asr", "smoke").to_dict() == stored


def test_digest_covers_files_selection_labels_and_manifest(inputs):
    runner = FixtureRunner(inputs)
    original = runner.run().receipt
    (inputs / "one.wav").write_bytes(b"different")
    assert runner.run().receipt.dataset_digest != original.dataset_digest
    (inputs / "one.wav").write_bytes(b"fixture audio")
    runner.sample.reference_transcript = "other"
    assert runner.run().receipt.dataset_digest != original.dataset_digest
    runner.sample.reference_transcript = "private text"
    runner.sample.id = "another-id"
    assert runner.run().receipt.dataset_digest != original.dataset_digest
    (inputs / "datasets/asr/smoke/manifest.json").write_text('{"samples":[1]}')
    assert runner.run().receipt.manifest_digest != original.manifest_digest
    assert FixtureRunner(inputs, dataset="librispeech").run().receipt.evidence == "dataset"
    assert FixtureRunner(inputs, dataset="commonvoice_en_smoke").run().receipt.evidence == "smoke"


def test_semantic_auxiliary_inputs_count(inputs, monkeypatch):
    runner = SemanticBenchmarkRunner("semantic", "ami")
    monkeypatch.setattr(
        runner, "get_samples", lambda limit: [EvalSample("ami", "clip", inputs / "missing.wav")]
    )
    first = runner.run().receipt
    assert first.measurement == "unavailable"
    runner._gold_dir.mkdir(parents=True)
    (runner._gold_dir / "clip.json").write_text("{}")
    second = runner.run().receipt
    assert first.dataset_digest != second.dataset_digest
    runner._samples_dir.mkdir(parents=True)
    (runner._samples_dir / "clip.json").write_text('{"segments":[]}')
    assert runner.run().receipt.dataset_digest != second.dataset_digest


@pytest.mark.parametrize(
    "field",
    [
        "receipt",
        "schema_version",
        "config_hash",
        "metric",
        "measurement",
        "device",
        "run_id",
        "evidence",
        "dataset",
        "created_at",
    ],
)
def test_read_rejects_incomplete_or_inconsistent_evidence(inputs, field):
    data = FixtureRunner(inputs).run().to_dict()
    if field in ("receipt", "schema_version"):
        data.pop(field)
    elif field == "metric":
        data["metrics"][0]["value"] = float("nan")
    elif field == "config_hash":
        data["config"]["changed"] = True
    else:
        data["receipt"][field] = {
            "measurement": "invalidated",
            "device": "cuda",
            "evidence": "dataset",
        }.get(field, "broken")
    with pytest.raises(ValueError):
        BenchmarkResult.from_dict(data)


@pytest.mark.parametrize("field", ["value", "receipt", "source_result", "source_sha256", "metrics"])
def test_corrupt_baseline_is_not_eligible_for_comparison(inputs, field):
    doc = create_baseline_from_result(FixtureRunner(inputs).run()).to_dict()
    if field == "value":
        doc["metrics"]["accuracy"]["value"] = 100
    elif field == "receipt":
        doc["receipt"]["tool_version"] = "invented"
    elif field == "source_result":
        doc["source_result"]["metrics"][0]["value"] = 100
    elif field == "source_sha256":
        doc[field] = "a" * 64
    else:
        doc["metrics"].clear()
    with pytest.raises(ValueError):
        BaselineFile.from_dict(doc)


def test_invalidated_unmeasured_and_simulated_results_cannot_be_promoted(inputs, monkeypatch):
    runner = FixtureRunner(inputs)
    runner.metric = BenchmarkMetric("accuracy", None, "%", reason="missing_reference")
    unavailable = runner.run()
    assert unavailable.receipt.measurement == "unavailable"
    assert unavailable.to_dict()["metrics"][0]["value"] is None
    monkeypatch.setattr(
        runner, "evaluate_sample", Mock(side_effect=RuntimeError("private failure text"))
    )
    failed = runner.run()
    assert failed.receipt.measurement == "invalidated"
    assert "private failure" not in json.dumps(failed.to_dict())
    stub = FixtureRunner(inputs, "diarization")

    def simulate(sample):
        stub.runtime["backend"] = "stub"
        return {}

    monkeypatch.setattr(stub, "evaluate_sample", simulate)
    simulated = stub.run()
    assert simulated.receipt.measurement == "simulated"
    for run in [failed, unavailable, simulated]:
        with pytest.raises(ValueError):
            create_baseline_from_result(run)


def test_gate_rejects_empty_incompatible_or_unverifiable_runs(inputs):
    runner = FixtureRunner(inputs)
    original = runner.run()
    baseline = create_baseline_from_result(original)
    assert compare_with_baseline(runner.run(), baseline, mode="gate").overall_passed
    changed = [BenchmarkResult("asr", "smoke", "smoke", 0, 2, []), runner.run(limit=1)]
    runner.metric = BenchmarkMetric("accuracy", 90, "ratio")
    changed.append(runner.run())
    runner.metric = BenchmarkMetric("accuracy", None, reason="missing")
    changed.append(runner.run())
    runner.metric = BenchmarkMetric("other", 1)
    changed.append(runner.run())
    runner.metric = BenchmarkMetric("accuracy", 91, "%")
    runner.sample.reference_transcript = "changed"
    changed.append(runner.run())
    for run in changed:
        report = compare_with_baseline(run, baseline, mode="gate")
        assert not report.overall_passed and report.reasons
        assert report.to_dict()["current_result"] == run.to_dict()
    old = BaselineFile.from_dict(
        {
            "schema_version": 1,
            "track": "asr",
            "dataset": "smoke",
            "metrics": {"accuracy": {"value": 90, "unit": "%"}},
        }
    )
    assert not compare_with_baseline(original, old, mode="gate").overall_passed
    with pytest.raises(ValueError, match="legacy"):
        save_baseline(old)


@pytest.mark.parametrize("name", ["accuracy", "topic_f1", "f1_weighted", "throughput", "coverage"])
def test_gain_and_regression_have_correct_direction(inputs, name):
    runner = FixtureRunner(inputs)
    runner.metric = BenchmarkMetric(name, 50)
    baseline = create_baseline_from_result(runner.run())
    runner.metric = BenchmarkMetric(name, 95)
    assert compare_with_baseline(runner.run(), baseline, mode="gate").overall_passed
    runner.metric = BenchmarkMetric(name, 40)
    assert not compare_with_baseline(runner.run(), baseline, mode="gate").overall_passed


def test_failed_persistence_preserves_last_document(inputs):
    runner = FixtureRunner(inputs)
    path = inputs / "existing.json"
    run = runner.run()
    run.write(path)
    original = path.read_bytes()
    run.config["invalid"] = float("inf")
    with pytest.raises(ValueError):
        run.write(path)
    assert path.read_bytes() == original
    assert not list(inputs.glob(".slower-whisper-*"))


def test_gate_without_baseline_fails_and_output_is_inspectable(inputs, monkeypatch):
    out = inputs / "result.json"
    monkeypatch.setattr(
        "transcription.benchmark_cli.get_benchmark_runner", Mock(return_value=FixtureRunner(inputs))
    )
    assert handle_benchmark_run("asr", "smoke", "test", 1, out, False, gate=True) == 1
    assert BenchmarkResult.from_dict(json.loads(out.read_text())).receipt.measurement == "measured"


def test_missing_emotion_labels_are_never_counted_as_wrong():
    runner = EmotionBenchmarkRunner("emotion", "iemocap")
    missing = {"reason": "missing_reference"}
    assert all(m.value is None for m in runner.aggregate_metrics([missing]))
    found = {"reference": "happy", "predicted": "happy", "correct": True}
    accuracy = runner.aggregate_metrics([found, missing])[0]
    assert (accuracy.value, accuracy.measured_count, accuracy.total_count) == (100, 1, 2)
