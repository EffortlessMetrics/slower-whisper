"""Guard the common repository test run and the actual behavior reports."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
SUITE = "./.github/workflows/repository-tests.yml"


def workflow(name):
    # Preserve GitHub's "on" and all booleans as YAML strings.
    return yaml.load((WORKFLOWS / name).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_common_suite_runs_once_and_is_required_for_ci_success():
    jobs = workflow("ci.yml")["jobs"]
    assert jobs["repository-tests"]["uses"] == SUITE
    assert "if" not in jobs["repository-tests"]
    success = jobs["ci-success"]
    for name in ("repository-tests", "test-contracts"):
        assert name in success["needs"]
        assert f"needs.{name}.result" in success["steps"][0]["run"]

    suite = workflow("repository-tests.yml")
    assert set(suite["on"]) == {"workflow_call"}
    steps = suite["jobs"]["test"]["steps"]
    assert "uv sync --locked --python 3.12 --extra dev --extra api" in steps[-3]["run"]
    assert steps[-2]["uses"] == "./.github/actions/test-models"
    assert "not slow and not heavy and not requires_gpu" in steps[-1]["run"]
    assert "--no-cov" in steps[-1]["run"]
    for contract in ("incremental-asr", "surface-parity", "websocket-real-asr"):
        checks = workflow(f"{contract}-contract.yml")["jobs"]
        assert checks[f"{contract}-full-suite"] == {
            "if": "github.event_name == 'workflow_dispatch'",
            "uses": SUITE,
        }
        for job in (f"{contract}-contract", f"{contract}-installed"):
            assert "if" not in checks[job]


def test_all_behavior_suites_are_required_and_produce_downloadable_reports():
    steps = workflow("ci.yml")["jobs"]["test-contracts"]["steps"]
    checks = [s for s in steps if "--junitxml" in s.get("run", "")]
    assert len(checks) == 4
    assert all("continue-on-error" not in s for s in checks)
    assert sum("uv sync" in s.get("run", "") for s in steps) == 1
    assert any("--collect-only" in s.get("run", "") and "heavy" in s["run"] for s in steps)
    for selection, report in (
        ("tests/test_*integration*.py", "integration"),
        ("tests/steps/", "bdd-library"),
        ("api and smoke", "bdd-api-smoke"),
        ("api and functional", "bdd-api-functional"),
    ):
        command = next(s["run"] for s in checks if selection in s["run"])
        assert f"$RUNNER_TEMP/{report}.xml" in command

    uploads = {
        step["with"]["name"]: step["with"]
        for step in steps
        if step.get("uses", "").startswith("actions/upload-artifact@")
    }
    assert set(uploads) == {"integration-results", "bdd-library-results", "bdd-api-results"}
    for artifact in uploads.values():
        assert artifact["path"].endswith(".xml")
        assert artifact["if-no-files-found"] == "error"


def test_reported_suites_require_verified_inputs():
    steps = workflow("ci.yml")["jobs"]["test-contracts"]["steps"]
    prepare = next(s for s in steps if s.get("uses") == "./.github/actions/test-models")
    assert prepare["id"] == "models"
    for step in steps:
        if "--junitxml" in step.get("run", "") or "actions/upload-artifact@" in step.get(
            "uses", ""
        ):
            assert steps.index(prepare) < steps.index(step)
            assert "!cancelled() && steps.models.outcome == 'success'" in step["if"]


def test_optional_cpu_checks_run_independently_after_the_reports():
    steps = workflow("ci.yml")["jobs"]["test-contracts"]["steps"]
    selection = next(s for s in steps if s.get("id") == "affected")
    assert "transcription/cli.py" in selection["run"]
    assert steps.index(selection) > max(
        i for i, step in enumerate(steps) if "actions/upload-artifact@" in step.get("uses", "")
    )
    for output, command in (
        ("speakers", "scripts/check_speaker_models.sh"),
        ("embeddings", "scripts.check_embedding_models"),
    ):
        assert f"{output}=true" in selection["run"]
        (step,) = [s for s in steps if command in s.get("run", "") and s is not selection]
        assert steps.index(step) > steps.index(selection)
        assert f"!cancelled() && steps.affected.outputs.{output} == 'true'" in step["if"]
        assert "continue-on-error" not in step
        assert step["env"]["HF_HUB_OFFLINE"] == "0"
        if output == "embeddings":
            assert "--isolated" in step["run"] and "--extra semantic-local" in step["run"]
            assert "--extra dev" not in step["run"]


def test_audio_dependencies_use_the_runner_setup_after_checkout():
    helper = ".github/scripts/install-audio-tools.sh"
    users = set()
    for path in WORKFLOWS.glob("*.yml"):
        for job in workflow(path.name)["jobs"].values():
            checked_out = False
            for step in job.get("steps", []):
                if step.get("uses", "").startswith("actions/checkout@"):
                    checked_out = True
                command = step.get("run", "")
                assert "apt-get install -y ffmpeg" not in command, path
                if f"bash {helper}" in command:
                    assert checked_out and "continue-on-error" not in step, path
                    assert job["runs-on"].startswith("ubuntu-"), path
                    users.add(path.stem)

    assert (WORKFLOWS.parents[1] / helper).is_file()
    assert {
        "ci",
        "repository-tests",
        "provenance-receipt-contract",
        "artifact-installed-public-surface",
        "verify-publication",
    } <= users
