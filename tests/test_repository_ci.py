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
