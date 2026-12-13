"""Check that every consumer can still read the exact artifacts the producer sends."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"


@pytest.fixture(scope="module")
def workflows():
    return {path.stem: yaml.safe_load(path.read_text()) for path in WORKFLOWS.glob("*.yml")}


def workflow_steps(workflows):
    for workflow in workflows.values():
        for job in workflow["jobs"].values():
            yield from job.get("steps", [])


def steps_using(workflows, action):
    for step in workflow_steps(workflows):
        if step.get("uses", "").startswith(action + "@"):
            yield step


@pytest.fixture(scope="module")
def revisions(workflows):
    steps = list(workflow_steps(workflows))
    for path in (WORKFLOWS.parent / "actions").glob("*/action.yml"):
        steps.extend(yaml.safe_load(path.read_text())["runs"].get("steps", []))
    # Restore and save are different entry points in the same cache repository.
    refs: dict[str, set[str]] = {}
    for step in steps:
        target, _, ref = step.get("uses", "").partition("@")
        if target and not target.startswith("./"):
            repository = "/".join(target.split("/")[:2])
            refs.setdefault(repository, set()).add(ref)
    return refs


@pytest.mark.parametrize(
    "repository",
    [
        "actions/checkout",
        "actions/upload-artifact",
        "actions/download-artifact",
        "actions/cache",
        "astral-sh/setup-uv",
        "cachix/install-nix-action",
    ],
)
def test_build_and_test_actions_use_one_revision_per_repository(revisions, repository):
    assert len(revisions[repository]) == 1
    (revision,) = revisions[repository]
    assert re.fullmatch(r"[a-f0-9]{40}", revision)


def test_nix_checks_do_not_wait_for_an_optional_cache_daemon(workflows, revisions):
    # The daemon can exit before notifying its wrapper and stall the entire job.
    assert "DeterminateSystems/magic-nix-cache-action" not in revisions
    for name in ("ci-nix", "verify"):
        for job in workflows[name]["jobs"].values():
            steps = iter(job["steps"])
            assert any(
                step.get("uses", "").startswith("cachix/install-nix-action@") for step in steps
            )
            assert any(
                step.get("run", "").startswith("nix ") and not step.get("continue-on-error")
                for step in steps
            )


def test_distribution_and_image_archives_keep_their_directory_layout(workflows):
    for step in steps_using(workflows, "actions/upload-artifact"):
        assert step["with"].get("archive", True) is True
    for step in steps_using(workflows, "actions/download-artifact"):
        assert step["with"].get("skip-decompress", False) is False
        assert step["with"].get("digest-mismatch") == "error"


def test_attestation_targets_the_registry_digest_without_creating_storage_records(workflows):
    release = workflows["release"]
    publish = release["jobs"]["publish-images"]
    assert "artifact-metadata" not in publish["permissions"]
    (attest,) = steps_using({"release": release}, "actions/attest-build-provenance")
    inputs = attest["with"]
    assert inputs["subject-name"] == "${{ steps.registry.outputs.repository }}"
    assert inputs["subject-digest"] == "${{ steps.registry.outputs.digest }}"
    assert inputs["push-to-registry"] is True
    assert inputs["create-storage-record"] is False
