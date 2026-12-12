"""Exercise the same Actions shell steps for completed, failed and retried reports."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="The Actions job uses Bash")


@pytest.fixture
def steps():
    workflow = Path(__file__).resolve().parents[1] / ".github/workflows/benchmark.yml"
    jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
    return {s["id"]: s for s in jobs["benchmark"]["steps"] if "id" in s}


def execute(script, tmp_path, **env):
    return subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        cwd=tmp_path,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
    )


def test_invalid_dispatch_fails_before_measurement(steps, tmp_path):
    for track, export in [("all", "true"), ("streaming", "false")]:
        result = execute(steps["options"]["run"], tmp_path, GATE="true", EXPORT=export, TRACK=track)
        assert result.returncode == 1 and "::error::" in result.stdout


def test_only_retrieval_can_be_retried_and_only_for_the_current_upload(steps):
    first, second = steps["download"], steps["retry"]
    assert first["continue-on-error"] is True
    assert not second.get("continue-on-error")
    assert (
        first["with"]["artifact-ids"]
        == second["with"]["artifact-ids"]
        == "${{ steps.upload.outputs.artifact-id }}"
    )
    assert first["with"]["path"] != second["with"]["path"]
    assert "steps.download.outcome == 'failure'" in second["if"]
    assert "steps.retry.outcome == 'success'" in steps["verify"]["if"]
    assert not steps["verify"].get("continue-on-error")


@pytest.mark.parametrize("retrieval", ["download", "retry"])
def test_verify_uses_the_selected_directory_and_fails_on_byte_differences(
    steps, tmp_path, retrieval
):
    source = tmp_path / "benchmark-results"
    source.mkdir()
    (source / "SUMMARY.md").write_text("measurement\n", encoding="utf-8")
    target = steps[retrieval]["with"]["path"]
    shutil.copytree(source, tmp_path / target)
    # Capture arguments at the uv boundary. The Python verifier has a separate round-trip suite.
    script = "uv() { printf '%s\\n' \"$@\"; }\n" + steps["verify"]["run"]
    args = {
        "REPORT": target,
        "GATE": "true",
        "EXPORT": "false",
        "TRACK": "all",
        "OUTCOME": "failure",
    }
    result = execute(script, tmp_path, **args)
    assert result.returncode == 0
    assert result.stdout.splitlines()[-6:] == [
        target,
        "--track",
        "all",
        "--check-reference",
        "--gate",
        "--expect-failed-gate",
    ]
    (tmp_path / target / "SUMMARY.md").write_text("different\n", encoding="utf-8")
    result = execute(script, tmp_path, **args)
    assert result.returncode != 0
    assert "--expect-failed-gate" not in result.stdout


@pytest.mark.parametrize(
    ("measure", "download", "verify", "outcome"),
    [
        ("success", "success", "success", "success"),
        ("success", "success after retry", "success", "success"),
        ("success", "failure", "skipped", "failure"),
        ("success", "success", "failure", "failure"),
        ("failure", "success", "success", "failure"),
    ],
)
def test_job_output_and_comment_survive_failed_steps(
    steps, tmp_path, measure, download, verify, outcome
):
    source = tmp_path / "benchmark-results"
    source.mkdir()
    report = source / "SUMMARY.md"
    report.write_text("## Benchmark Results\n\nMeasurement.\n", encoding="utf-8")
    before = report.read_bytes()
    result = execute(
        steps["report"]["run"],
        tmp_path,
        OPTIONS="success",
        MEASURE=measure,
        UPLOAD="success",
        DOWNLOAD=download,
        VERIFY=verify,
        GITHUB_RUN_ID="101",
        GITHUB_SERVER_URL="https://github.com",
        GITHUB_REPOSITORY="org/project",
        GITHUB_SHA="abc",
        GITHUB_OUTPUT="output",
        GITHUB_STEP_SUMMARY="job.md",
    )
    assert result.returncode == int(measure == "success" and verify != "success")
    assert (tmp_path / "output").read_text(encoding="utf-8").strip() == f"outcome={outcome}"
    summary = (tmp_path / "job.md").read_text(encoding="utf-8")
    assert summary == (tmp_path / "benchmark-comment.md").read_text(encoding="utf-8")
    assert f"download **{download}**, verification **{verify}**" in summary
    assert report.read_bytes() == before


def test_read_only_pull_requests_keep_results_without_attempting_comments(steps):
    # Conditions are conjoined so a same-repository Dependabot branch cannot
    # pass the eligibility check merely by matching the repository name.
    conditions = {part.strip() for part in steps["find-comment"]["if"].split("&&")}
    assert conditions == {
        "always()",
        "github.event_name == 'pull_request'",
        "github.event.pull_request.head.repo.full_name == github.repository",
        "github.event.pull_request.user.login != 'dependabot[bot]'",
        "github.actor != 'dependabot[bot]'",
    }
    update = steps["update-comment"]
    assert update["if"] == "always() && steps.find-comment.outcome == 'success'"
    assert update["with"]["body-path"] == "benchmark-comment.md"
    assert steps["report"]["if"] == "always()"
    assert "GITHUB_STEP_SUMMARY" in steps["report"]["run"]
    assert not steps["verify"].get("continue-on-error")


def test_upload_names_are_distinct_on_reruns(steps):
    name = steps["upload"]["with"]["name"]
    assert "benchmark-gate-results" in name and "benchmark-results" in name
    assert "github.run_attempt != '1'" in name
    assert "format('-attempt-{0}', github.run_attempt)" in name
    assert not steps["upload"]["with"].get("overwrite")


def test_only_main_publishes_the_verified_snapshot(steps):
    restore, prepare, save = (steps[name] for name in ("restore", "model", "save"))
    assert restore["if"] == prepare["if"] == "env.USE_BASE == 'true'"
    path = restore["with"]["path"]
    assert path == save["with"]["path"]
    assert path.endswith("/models--Systran--faster-whisper-base/snapshots")
    for source in ("scripts/prepare_benchmark_model.py", "scripts/benchmark-model.sha256"):
        assert source in restore["with"]["key"]
    assert "steps.restore.outputs.cache-primary-key" in save["with"]["key"]
    for condition in (
        "steps.model.outcome == 'success'",
        "steps.measure.outcome == 'success'",
        "steps.restore.outputs.cache-hit != 'true'",
        "github.event_name == 'push'",
        "github.ref == 'refs/heads/main'",
    ):
        assert condition in save["if"]


@pytest.mark.parametrize("use_base", ["true", "false"])
def test_measurement_uses_the_prepared_model_offline_only_when_selected(steps, tmp_path, use_base):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    capture = scripts / "ci-benchmarks.sh"
    capture.write_text(
        '#!/usr/bin/env bash\necho "$SLOWER_WHISPER_CACHE_ROOT|$HF_HUB_OFFLINE"\n',
        encoding="utf-8",
    )
    capture.chmod(0o755)
    result = execute(
        steps["measure"]["run"],
        tmp_path,
        RUNNER_TEMP=str(tmp_path / "runner temp"),
        USE_BASE=use_base,
        SLOWER_WHISPER_CACHE_ROOT="previous",
        HF_HUB_OFFLINE="",
        TRACK="all" if use_base == "true" else "emotion",
        DATASET="auto",
        GATE="false",
        EXPORT="false",
        LIMIT="",
    )
    assert result.returncode == 0, result.stderr
    expected = f"{tmp_path}/runner temp/benchmark-cache|1" if use_base == "true" else "previous|"
    assert result.stdout.strip() == expected
