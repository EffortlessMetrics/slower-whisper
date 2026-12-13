"""Exercise cold, offline and invalid model inputs without downloading any weights."""

from __future__ import annotations

import hashlib
import sys
from types import SimpleNamespace

import pytest

from scripts import prepare_benchmark_model as model

FILES = {"config.json": b"{}", "model.bin": b"fixture"}


@pytest.mark.parametrize("problem", ["missing", "duplicate", "invalid"])
def test_manifest_requires_exactly_one_digest_for_each_input(tmp_path, problem):
    source, *lines = model.MANIFEST.read_text(encoding="ascii").splitlines()
    assert source == f"# https://huggingface.co/{model.REPO_ID}/tree/{model.REVISION}"
    assert {line.split()[1] for line in lines} == model.SHA256.keys()
    if problem == "missing":
        lines.pop()
    elif problem == "duplicate":
        lines.append(lines[0])
    else:
        lines[0] = "invalid"
    path = tmp_path / "model.sha256"
    path.write_text("\n".join([source, *lines]), encoding="ascii")
    with pytest.raises(ValueError):
        model.read_manifest(path)


@pytest.mark.parametrize("problem", ["absent", "branch", "short", "wrong_model", "wrong_host"])
def test_manifest_requires_a_pinned_source_for_the_expected_model(tmp_path, problem):
    source, _, entries = model.MANIFEST.read_text(encoding="ascii").partition("\n")
    replacements = {
        "absent": "",
        "branch": source.replace(model.REVISION, "main"),
        "short": source[:-1],
        "wrong_model": source.replace("whisper-base", "whisper-tiny"),
        "wrong_host": model.REVISION,
    }
    path = tmp_path / "model.sha256"
    path.write_text(replacements[problem] + "\n" + entries, encoding="ascii")
    with pytest.raises(ValueError, match="pinned public benchmark model revision"):
        model.read_manifest(path)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    calls = []

    def download(*, repo_id, filename, revision, local_dir, token):
        assert repo_id == "Systran/faster-whisper-base"
        assert revision == model.REVISION and token is False
        calls.append(filename)
        path = local_dir / filename
        path.write_bytes(FILES[filename])
        return str(path)

    hub = SimpleNamespace(hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in FILES.items()}
    monkeypatch.setattr(model, "SHA256", hashes)
    repo = tmp_path / "whisper" / "models--Systran--faster-whisper-base"
    return calls, repo / "snapshots" / model.REVISION, repo / "refs" / "main"


def test_pinned_cold_download_then_offline_hit_and_reference_repair(tmp_path, inputs):
    calls, snapshot, ref = inputs
    assert model.prepare(tmp_path) == len(FILES)
    assert calls == list(FILES)
    assert {p.name: p.read_bytes() for p in snapshot.iterdir()} == FILES
    assert ref.read_bytes() == model.REVISION.encode()
    ref.write_bytes(b"previous")
    calls.clear()
    assert model.prepare(tmp_path) == 0
    assert calls == []
    assert ref.read_bytes() == model.REVISION.encode()


@pytest.mark.parametrize("damaged", [False, True])
def test_repair_only_the_missing_or_incorrect_file(tmp_path, inputs, damaged):
    calls, snapshot, _ = inputs
    model.prepare(tmp_path)
    target = snapshot / "model.bin"
    if damaged:
        target.write_bytes(b"unexpected content")
    else:
        target.unlink()
    calls.clear()
    assert model.prepare(tmp_path) == 1
    assert calls == ["model.bin"]
    assert target.read_bytes() == FILES["model.bin"]


def test_reject_unknown_snapshot_inputs_before_measurement(tmp_path, inputs):
    calls, snapshot, ref = inputs
    snapshot.mkdir(parents=True)
    (snapshot / "extra.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Unexpected file"):
        model.prepare(tmp_path)
    assert not ref.exists() and calls == []


def test_failed_verification_does_not_publish_bad_weights_or_reference(tmp_path, inputs):
    _, snapshot, ref = inputs
    model.SHA256["model.bin"] = "0" * 64
    with pytest.raises(
        ValueError, match="SHA-256 mismatch for Systran/faster-whisper-base input model.bin"
    ):
        model.prepare(tmp_path)
    assert not (snapshot / "model.bin").exists() and not ref.exists()
