"""Exercise every catalog selection against external fixtures with the base installation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription.benchmarks import benchmark_fixtures
from transcription.cli import main

# Installed acceptance copies this file and the catalog to a clean working directory.
FIXTURES = Path(__file__).resolve().parents[1] / "benchmarks"
MANIFESTS = sorted(FIXTURES.glob("datasets/*/*/manifest.json"))


def test_fixture_catalog_is_staged():
    assert (FIXTURES / "manifest_schema.json").is_file()
    assert len(MANIFESTS) >= 13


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
        assert "Audio files staged: 1/1" in out
        assert data["samples"][0]["id"] in out
    else:
        assert "Audio files staged: 0" in out and "To stage audio" in out
    assert not corpus.exists()
