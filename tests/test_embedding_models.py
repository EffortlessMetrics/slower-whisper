"""Exercise the pinned optional embedding check with small local files."""

from __future__ import annotations

import hashlib

import pytest

from scripts import check_embedding_models as embeddings
from scripts import prepare_benchmark_model as models


def test_minilm_manifest_covers_the_default_encoder():
    from transcription.integrations.rag_export import RAGExporterConfig

    assert embeddings.REPO_ID == "sentence-transformers/" + RAGExporterConfig().embedding_model
    revision, hashes = models.read_manifest(
        embeddings.MANIFEST, embeddings.REPO_ID, embeddings.FILES
    )
    assert len(revision) == 40
    assert {"1_Pooling/config.json", "model.safetensors", "tokenizer.json"} <= hashes.keys()
    assert len(hashes) == 10


@pytest.mark.parametrize("path", ["/name", "../name", "dir/../name", "dir//file", "a/./b", "a/"])
def test_nested_manifest_names_must_be_relative_and_complete(tmp_path, path):
    manifest = tmp_path / "model.sha256"
    manifest.write_text(f"# https://huggingface.co/model/tree/{'1' * 40}\n{'0' * 64}  {path}\n")
    with pytest.raises(ValueError, match="Invalid"):
        models.read_manifest(manifest, "model", frozenset({path}))


def test_nested_inputs_are_verified_on_reuse_and_before_the_offline_run(tmp_path, monkeypatch):
    calls = []
    inputs = {"1_Pooling/config.json": b"{}", "model.safetensors": b"fixture"}
    revision = "a" * 40
    hashes = {name: hashlib.sha256(raw).hexdigest() for name, raw in inputs.items()}

    def fetch(repo_id, rev, name, directory):
        assert (repo_id, rev) == (embeddings.REPO_ID, revision)
        calls.append(name)
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(inputs[name])
        return path

    monkeypatch.setattr(models, "_fetch", fetch)
    monkeypatch.setattr(embeddings, "read_manifest", lambda *_: (revision, hashes))
    launched = []

    def run(command, *, env, check):
        assert check and "tests/test_integrations.py::TestRAGExporterWithEmbeddings" in command
        assert env["HF_HUB_OFFLINE"] == env["SLOWER_WHISPER_TEST_EMBEDDINGS"] == "1"
        assert env["HF_HUB_CACHE"] == env["SENTENCE_TRANSFORMERS_HOME"] == str(tmp_path)
        launched.append(True)

    monkeypatch.setattr(embeddings.subprocess, "run", run)
    embeddings.check(tmp_path)
    assert calls == list(inputs)
    calls.clear()
    embeddings.check(tmp_path)
    assert calls == []
    (pooling,) = tmp_path.glob("*/snapshots/*/1_Pooling")
    config = pooling / "config.json"
    config.write_bytes(b"bad")
    embeddings.check(tmp_path)
    assert calls == ["1_Pooling/config.json"]
    assert config.read_bytes() == b"{}"
    (pooling / "extra.json").touch()
    with pytest.raises(ValueError, match="Unexpected file"):
        embeddings.check(tmp_path)
    assert len(launched) == 3
