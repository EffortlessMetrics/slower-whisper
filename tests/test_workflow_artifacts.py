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


def steps_using(workflows, action):
    for workflow in workflows.values():
        for job in workflow["jobs"].values():
            for step in job.get("steps", []):
                if step.get("uses", "").startswith(action + "@"):
                    yield step


@pytest.mark.parametrize(
    "action", ["actions/checkout", "actions/upload-artifact", "actions/download-artifact"]
)
def test_producers_and_consumers_use_one_revision_per_action(workflows, action):
    revisions = {step["uses"].split("@")[1] for step in steps_using(workflows, action)}
    assert len(revisions) == 1
    assert re.fullmatch(r"[a-f0-9]{40}", revisions.pop())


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
