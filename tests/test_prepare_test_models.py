"""Check public model selection, cold preparation and offline lookup."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import prepare_benchmark_model as benchmark
from scripts import prepare_test_models as models

yaml = pytest.importorskip("yaml")
GITHUB = Path(__file__).resolve().parents[1] / ".github"
ACTION = "./.github/actions/test-models"


def test_workflow_snapshots_and_manifests_agree():
    path = GITHUB / "actions" / "test-models" / "action.yml"
    action = yaml.safe_load(path.read_text(encoding="utf-8"))
    restore, verify, save = action["runs"]["steps"]
    expected = {f"whisper/models--{benchmark.REPO_ID.replace('/', '--')}/snapshots"}
    for name, directory, repo_id, files in models.MODELS:
        manifest = benchmark.MANIFEST.with_name(f"{name}-model.sha256")
        revision, hashes = benchmark.read_manifest(manifest, repo_id, files)
        assert len(revision) == 40 and hashes.keys() == files
        expected.add(f"{directory}/models--{repo_id.replace('/', '--')}/snapshots")
    assert len(expected) == 4
    assert restore["with"]["path"] == save["with"]["path"]
    assert set(restore["with"]["path"].splitlines()) == {
        f"~/.cache/slower-whisper/{item}" for item in expected
    }
    assert "hashFiles('scripts/*-model.sha256')" in restore["with"]["key"]
    assert "steps.restore.outputs.cache-primary-key" in save["with"]["key"]
    assert "inputs.populate == 'true'" in save["if"]
    assert "github.event_name == 'push'" in save["if"]
    assert "github.ref == 'refs/heads/main'" in save["if"]
    assert "steps.restore.outputs.cache-hit != 'true'" in save["if"]
    assert "if" not in verify and "continue-on-error" not in verify
    assert verify["run"].count("python -m scripts.prepare_test_models") == 2
    assert verify["run"].rindex("prepare_test_models") < verify["run"].index("HF_HUB_OFFLINE=1")


@pytest.mark.parametrize(
    ("name", "job", "test_step"),
    [
        ("ci", "test", "Run tests with coverage"),
        ("ci", "test-contracts", "Run heavy tests"),
        ("ci-nix", "nix-ci", "Run CI"),
        ("verify", "verify-quick", "Run the contributor gate"),
        ("verify", "verify-full", "Run verification (full)"),
        ("repository-tests", "test", "Verify full non-heavy repository suite"),
    ],
)
def test_preparation_precedes_tests(name, job, test_step):
    source = GITHUB / "workflows" / f"{name}.yml"
    steps = yaml.safe_load(source.read_text(encoding="utf-8"))["jobs"][job]["steps"]
    position = next(i for i, step in enumerate(steps) if step.get("name") == test_step)
    prepare = steps[position - 1]
    assert prepare["uses"] == ACTION
    assert "if" not in prepare and "continue-on-error" not in prepare
    options = prepare.get("with", {})
    assert (options.get("populate") == "true") == (job == "test-contracts")
    assert (options.get("nix") == "true") == (name in {"ci-nix", "verify"})


def test_all_references_resolve_offline_and_only_damaged_weights_are_replaced(
    tmp_path, monkeypatch
):
    calls = []
    fixtures = {}

    def manifest(path, repo_id, files):
        # Use a distinct value for each public file, including identical names.
        revision = hashlib.sha256(repo_id.encode()).hexdigest()[:40]
        hashes = {}
        for filename in files:
            data = f"{repo_id}/{filename}".encode()
            fixtures[repo_id, revision, filename] = data
            hashes[filename] = hashlib.sha256(data).hexdigest()
        return revision, hashes

    def download(*, repo_id, filename, revision, local_dir, token):
        assert token is False
        calls.append((repo_id, filename))
        target = local_dir / filename
        target.write_bytes(fixtures[repo_id, revision, filename])
        return str(target)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    revision, hashes = manifest(benchmark.MANIFEST, benchmark.REPO_ID, benchmark.ASR_FILES)
    monkeypatch.setattr(benchmark, "REVISION", revision)
    monkeypatch.setattr(benchmark, "SHA256", hashes)
    monkeypatch.setattr(models, "read_manifest", manifest)

    assert models.prepare_tests(tmp_path) == len(calls) == 14
    refs = list(tmp_path.glob("*/models--*/refs/main"))
    assert len(refs) == 4
    for ref in refs:
        ref.unlink()
    calls.clear()
    assert models.prepare_tests(tmp_path) == 0
    assert calls == []
    for repo_id, revision, filename in fixtures:
        directory = "whisper" if repo_id.startswith("Systran/") else "emotion"
        repo = tmp_path / directory / ("models--" + repo_id.replace("/", "--"))
        assert (repo / "refs/main").read_text(encoding="ascii") == revision
        assert (repo / "snapshots" / revision / filename).read_bytes() == fixtures[
            repo_id, revision, filename
        ]
    _, _, repo_id, _ = models.MODELS[-1]
    damaged = next(tmp_path.glob("emotion/models--ehcalabres*/snapshots/*/model.safetensors"))
    damaged.write_bytes(b"truncated")
    assert models.prepare_tests(tmp_path) == 1
    assert calls == [(repo_id, "model.safetensors")]
