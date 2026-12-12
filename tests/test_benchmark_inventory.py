"""Exercise every catalog selection against external fixtures with the base installation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from transcription.benchmark.results import BenchmarkResult
from transcription.benchmarks import benchmark_fixtures
from transcription.cli import main

# Installed acceptance copies this file and the catalog to a clean working directory.
FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks"
MANIFESTS = sorted(FIXTURES.glob("datasets/*/*/manifest.json"))


def test_fixture_catalog_is_staged():
    assert (FIXTURES / "manifest_schema.json").is_file()
    assert len(MANIFESTS) >= 14


@pytest.mark.parametrize(
    "manifest", MANIFESTS, ids=lambda p: f"{p.parent.parent.name}-{p.parent.name}"
)
def test_preview_resolves_manifest_id_without_model_or_download(
    manifest, monkeypatch, tmp_path, capsys
):
    corpus = tmp_path / "unstaged"
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARKS", str(corpus))
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(FIXTURES))
    monkeypatch.chdir(tmp_path)
    assert benchmark_fixtures() == FIXTURES
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert (
        main(
            [
                "benchmark",
                "--track",
                data["track"],
                "--dataset",
                data["id"],
                "--limit",
                "1",
                "--dry-run",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert str(manifest) in out
    assert f"Samples defined: {data['meta']['sample_count']}" in out
    if data.get("samples"):
        kind = "Transcripts" if data["track"] == "semantic" else "Audio files"
        assert f"{kind} staged: 1/1" in out
        assert data["samples"][0]["id"] in out
    else:
        assert "Audio files staged: 0" in out and "To stage audio" in out
    assert not corpus.exists()


def test_semantic_smoke_is_measured_offline_from_the_staged_catalog(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARK_FIXTURES", str(FIXTURES))
    monkeypatch.setenv("SLOWER_WHISPER_BENCHMARKS", str(tmp_path / "unstaged"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    manifest = FIXTURES / "datasets/semantic/smoke/manifest.json"
    output = tmp_path / "result.json"
    assert (
        main(
            [
                "benchmark",
                "run",
                "--track",
                "semantic",
                "--dataset",
                "semantic-smoke",
                "--mode",
                "tags",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    result = BenchmarkResult.from_dict(json.loads(output.read_text(encoding="utf-8")))
    assert (result.dataset, result.split) == ("smoke", "smoke")
    assert (result.samples_evaluated, result.samples_failed) == (5, 0)
    assert result.receipt.evidence == "synthetic_smoke"
    assert result.receipt.measurement == "measured"
    assert result.receipt.backend == "keyword-annotator"
    assert result.receipt.provider is None
    assert result.receipt.manifest_digest == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert result.receipt.dataset_digest
    assert {m.name for m in result.metrics} == {
        f"{group}_{score}"
        for group in ("topic", "risk", "action")
        for score in ("precision", "recall", "f1")
    }
    for metric in result.metrics:
        assert metric.measured_count == metric.total_count == 5
        assert metric.unit == "fraction" and 0 <= metric.value <= 1
    assert not (tmp_path / "unstaged").exists()
