"""Release qualification and recovery paths. No test contacts a registry or package index."""

from __future__ import annotations

import io
import json
import sys
import tomllib
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from test_artifact_contract import COMMIT, _build

from scripts import build_distributions, publication, release_images
from scripts.accept_containers import IMAGES
from scripts.qualify_artifacts import PROJECT, ROOT, digest, record, verify
from scripts.release_version import artifact_version, build_identity, prepare_metadata

BASE = PROJECT["version"]
TAG = f"refs/tags/v{BASE}"


def test_tag_identity_and_unique_candidate_attempts():
    release = build_identity(BASE, "release", TAG, 11, 1)
    assert artifact_version(BASE, release) == BASE
    versions = {
        artifact_version(BASE, build_identity(BASE, "candidate", "refs/heads/main", run, attempt))
        for run, attempt in [(1, 23), (12, 3), (1, 24), (1, 1)]
    }
    assert len(versions) == 4
    assert all(v.startswith(f"{BASE}rc") for v in versions)
    assert artifact_version(BASE, "qualification-23-27") == BASE


@pytest.mark.parametrize("ref", ["", "v1.0.0", "refs/heads/main", TAG + "-rc.1", TAG + "0"])
def test_mismatching_tag_cannot_build(ref):
    with pytest.raises(ValueError, match="tag"):
        build_identity(BASE, "release", ref, 5, 1)


@pytest.mark.parametrize("attempt", [0, -1, 10000])
def test_ambiguous_candidate_counter_rejected(attempt):
    with pytest.raises(ValueError):
        build_identity(BASE, "candidate", "refs/heads/main", 5, attempt)


def test_candidate_changes_only_the_version_in_the_staging_copy(tmp_path):
    project = tmp_path / "pyproject.toml"
    project.write_bytes((ROOT / "pyproject.toml").read_bytes())
    prior = tomllib.loads(project.read_text())
    version = prepare_metadata(project, BASE, "candidate-12-3")
    assert version == BASE + "rc120003"
    prior["project"]["version"] = version
    assert tomllib.loads(project.read_text()) == prior
    with pytest.raises(ValueError, match="differs"):
        prepare_metadata(project, BASE, "candidate-12-4")


def test_build_refuses_unrelated_commit_and_old_output(tmp_path, monkeypatch):
    monkeypatch.setattr(build_distributions, "checkout_commit", lambda: COMMIT)
    with pytest.raises(ValueError, match="checkout"):
        build_distributions.build(tmp_path, "incorrect", "local")
    (tmp_path / "stale.whl").touch()
    with pytest.raises(ValueError, match="empty"):
        build_distributions.build(tmp_path, COMMIT, "local")


def test_candidate_identity_alone_cannot_relabel_release_bytes(tmp_path):
    _build(tmp_path, build_id="candidate-1-1")
    with pytest.raises(ValueError, match="version"):
        record(tmp_path, COMMIT, "candidate-1-1")


@pytest.fixture
def pair(tmp_path):
    dist = tmp_path / "accepted"
    dist.mkdir()
    identity = build_identity(BASE, "release", TAG, 123, 1)
    _build(dist, build_id=identity)
    sha = record(dist, COMMIT, identity)
    return dist, sha, verify(dist, sha, COMMIT)


def public_document(document: dict, index="testpypi"):
    return {
        "info": {"name": "slower-whisper", "version": document["version"]},
        "urls": [
            {
                "filename": name,
                "digests": {"sha256": sha},
                "url": f"https://{publication.INDEXES[index][1]}/packages/{name}",
            }
            for name, sha in document["artifacts"].items()
        ],
    }


@pytest.mark.parametrize("index", ["pypi", "testpypi"])
def test_only_identical_public_bytes_allow_a_retry(pair, tmp_path, monkeypatch, index):
    dist, sha, document = pair
    upload = tmp_path / "publish"
    publication.stage(dist, upload, document)
    assert {f.name for f in upload.iterdir()} == document["artifacts"].keys()
    public = public_document(document, index)

    def server(url, *, timeout):
        if url.endswith("/json"):
            assert url == f"https://{publication.INDEXES[index][0]}/pypi/slower-whisper/{BASE}/json"
            return io.BytesIO(json.dumps(public).encode())
        return io.BytesIO((upload / Path(url).name).read_bytes())

    monkeypatch.setattr(publication.urllib.request, "urlopen", server)
    assert publication.check_available(index, document) is False
    dest = tmp_path / "downloads"
    receipt = publication.download(index, document, dist, dest, sha)
    assert receipt["manifest_sha256"] == sha
    assert verify(dest, sha, COMMIT) == document
    assert set(receipt["public_urls"]) == set(document["artifacts"])
    (upload / "example.whl").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Downloaded"):
        publication.download(index, document, dist, tmp_path / "wrong-bytes", sha)


@pytest.mark.parametrize("status", [404, 403, 429, 503])
def test_only_a_missing_public_version_permits_a_fresh_upload(pair, monkeypatch, status):
    _, _, document = pair
    error = urllib.error.HTTPError("https://pypi.org/", status, "HTTP", {}, None)
    monkeypatch.setattr(publication.urllib.request, "urlopen", Mock(side_effect=error))
    if status == 404:
        assert publication.check_available("pypi", document)
    else:
        with pytest.raises(urllib.error.HTTPError):
            publication.check_available("pypi", document)


@pytest.mark.parametrize("change", ["duplicate", "yanked", "other", "digest", "partial", "host"])
def test_conflicting_occupancy_stops_publication(pair, monkeypatch, change):
    _, _, document = pair
    public = public_document(document)
    entry = public["urls"][0]
    if change == "duplicate":
        public["urls"].append(entry)
    elif change == "yanked":
        entry["yanked"] = True
    elif change == "other":
        entry["filename"] = "extra.whl"
    elif change == "digest":
        entry["digests"]["sha256"] = "bad"
    elif change == "partial":
        public["urls"].pop()
    else:
        entry["url"] = "https://example.invalid/extra.whl"
    monkeypatch.setattr(publication, "metadata", lambda *_: public)
    with pytest.raises(ValueError):
        publication.check_available("testpypi", document)


def test_index_propagation_has_a_deadline(pair, monkeypatch, tmp_path):
    dist, sha, document = pair
    monkeypatch.setattr(publication, "metadata", lambda *_: None)
    with pytest.raises(TimeoutError):
        publication.download("pypi", document, dist, tmp_path / "downloads", sha, timeout=0)


def test_manual_candidate_cannot_enter_final_index(tmp_path, monkeypatch):
    identity = "candidate-100-4"
    version = artifact_version(BASE, identity)
    _build(tmp_path, build_id=identity, version=version)
    sha = record(tmp_path, COMMIT, identity)
    monkeypatch.setattr(publication, "metadata", lambda *_: pytest.fail("Should fail locally"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "publication",
            "stage",
            "--index",
            "pypi",
            "--version",
            version,
            "--sha256",
            sha,
            "--commit",
            COMMIT,
            "--dist",
            str(tmp_path),
            "--output",
            str(tmp_path / "upload"),
        ],
    )
    with pytest.raises(ValueError, match="PyPI"):
        publication.main()


def test_all_image_receipts_are_required_and_cross_checked(pair, tmp_path):
    dist, sha, document = pair
    images = tmp_path / "images"
    images.mkdir()
    repo = "ghcr.io/example/fixture"
    receipt = {
        "uid": 1000,
        "source_commit": COMMIT[:12],
        "commit": COMMIT,
        "build_id": document["build_id"],
        "version": BASE,
        "manifest_sha256": sha,
        "wheel_sha256": document["artifacts"]["example.whl"],
        "image_id": "sha256:" + "a" * 64,
        "registry_digest": "sha256:" + "b" * 64,
        "repository": repo,
        "batch_segments": 2,
        "rest_segments": 2,
        "ws_finalized": 1,
        "ws_last_event": 3,
        "cuda_libraries_loaded": True,
        "torch": "configured",
        "torchaudio": "configured",
    }
    with pytest.raises(FileNotFoundError):
        release_images.assemble(dist, images, document, sha, repo)
    for variant in IMAGES:
        (images / f"{variant}.json").write_text(json.dumps(dict(receipt, variant=variant)))
    release_images.assemble(dist, images, document, sha, repo)
    assert set(json.loads((dist / "images.json").read_text())) == set(IMAGES)
    rows = (dist / "SHA256SUMS").read_text().splitlines()
    assert len(rows) == 4
    for row in rows:
        checksum, name = row.split()
        assert digest(dist / name) == checksum
    for key in ("image_id", "registry_digest", "wheel_sha256", "manifest_sha256", "commit"):
        bad = dict(receipt, variant="api")
        bad[key] = "changed"
        with pytest.raises(ValueError):
            release_images.check_image("api", bad, document, sha, repository=repo)


def test_publishing_requires_the_reusable_gates_and_has_no_build_steps():
    def workflow(name):
        return yaml.safe_load((ROOT / ".github/workflows" / f"{name}.yml").read_text())

    # PyYAML's YAML 1.1 loader decodes the workflow key 'on' as true.
    release = workflow("release")
    assert release[True]["workflow_dispatch"]["inputs"]["publish_testpypi"]["default"] is False
    source = workflow("ci")
    assert "workflow_call" in source[True]
    (coverage,) = (
        step
        for step in source["jobs"]["test"]["steps"]
        if step.get("uses", "").startswith("codecov/")
    )
    assert "inputs.artifact-name == ''" in coverage["if"]
    jobs = release["jobs"]
    assert (
        jobs["publish-to-testpypi"]["if"]
        == "github.event_name == 'push' || inputs.publish_testpypi"
    )
    for job in ("publish-to-pypi", "publish-images", "github-release"):
        assert "github.event_name == 'push'" in jobs[job]["if"]
    assert set(jobs["publish-to-testpypi"]["needs"]) == {"candidate", "source"}
    assert "release-rehearsal" in jobs["publish-to-pypi"]["needs"]
    assert "publish-to-testpypi" in jobs["release-rehearsal"]["needs"]
    assert "verify-pypi" in jobs["publish-images"]["needs"]
    assert "publish-images" in jobs["github-release"]["needs"]
    assert set(jobs["publish-images"]["strategy"]["matrix"]["variant"]) == set(IMAGES)
    for job in jobs.values():
        if "uses" in job:
            assert (ROOT / job["uses"]).is_file()
        for step in job.get("steps", []):
            assert "uv build" not in step.get("run", "")
            assert "docker build " not in step.get("run", "")
            if "pypi-publish" in step.get("uses", ""):
                assert step["with"]["packages-dir"] == "publish/"
                assert "outputs.upload" in step["if"]


@pytest.mark.parametrize("field,value", [("name", "another-project"), ("version", "1.2.3+other")])
def test_index_cannot_return_a_different_release(pair, field, value, monkeypatch):
    _, _, document = pair
    public = public_document(document)
    public["info"][field] = value
    monkeypatch.setattr(
        publication.urllib.request,
        "urlopen",
        Mock(return_value=io.BytesIO(json.dumps(public).encode())),
    )
    with pytest.raises(ValueError, match="project or version"):
        publication.check_available("testpypi", document)


def test_propagation_waits_for_both_files_before_fetching(pair, tmp_path, monkeypatch):
    dist, sha, document = pair
    public = public_document(document)
    transitions = [None, dict(public, urls=public["urls"][:1]), public]
    monkeypatch.setattr(publication, "metadata", Mock(side_effect=transitions))
    delay = Mock()
    monkeypatch.setattr(publication.time, "sleep", delay)

    def fetch(url, *, timeout):
        assert delay.call_count == 2
        return io.BytesIO((dist / Path(url).name).read_bytes())

    monkeypatch.setattr(publication.urllib.request, "urlopen", fetch)
    receipt = publication.download("testpypi", document, dist, tmp_path / "complete", sha)
    assert receipt["artifacts"] == document["artifacts"]


def test_final_rehearsal_rejects_a_conflicting_destination_before_staging(
    pair, tmp_path, monkeypatch
):
    dist, sha, document = pair
    occupied = public_document(document, "pypi")
    occupied["urls"][0]["digests"]["sha256"] = "conflict"
    metadata = Mock(return_value=occupied)
    monkeypatch.setattr(publication, "metadata", metadata)
    output = tmp_path / "upload"
    flags = tmp_path / "flags"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "publication",
            "stage",
            "--index",
            "testpypi",
            "--commit",
            COMMIT,
            "--version",
            BASE,
            "--dist",
            str(dist),
            "--output",
            str(output),
            "--sha256",
            sha,
            "--github-output",
            str(flags),
        ],
    )
    with pytest.raises(ValueError, match="Public digest"):
        publication.main()
    metadata.assert_called_once_with("pypi", BASE)
    assert not output.exists() and not flags.exists()

    metadata.side_effect = [None, None, None, public_document(document)]
    publication.main()
    assert flags.read_text() == "upload=true\n"
    assert {p.name: digest(p) for p in output.iterdir()} == document["artifacts"]
    publication.main()
    assert flags.read_text().splitlines() == ["upload=true", "upload=false"]
