"""Regression checks for repository-owned verification boundaries.

Docker subprocesses are intercepted deliberately: these tests verify command
construction and failure propagation, not a successful Docker image build.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from _pytest.mark.expression import Expression

from scripts import verify_all


def test_unit_selector_preserves_separate_bdd_acceptance(monkeypatch: pytest.MonkeyPatch) -> None:
    """Changing the unit tier must not remove the real-backend BDD gate."""
    calls: list[list[str]] = []
    monkeypatch.setattr(verify_all, "run", lambda command: calls.append(command))
    for name in (
        "check_ruff",
        "check_mypy",
        "validate_schema_samples",
        "check_diarization_stub",
        "feature_summary",
    ):
        monkeypatch.setattr(verify_all, name, lambda: None)
    assert verify_all.main(["--quick", "--skip-sync", "--skip-api"]) == 0
    unit = next(command for command in calls if "-m" in command)
    selector = Expression.compile(unit[unit.index("-m") + 1])
    assert selector.evaluate(lambda name: name == "unit")
    for tier in ("slow", "heavy", "requires_gpu", "smoke", "e2e"):
        assert not selector.evaluate(lambda name, selected=tier: name == selected), tier
    bdd = ["uv", "run", "pytest", "tests/steps/", "-v"]
    assert bdd in calls
    assert calls.index(unit) < calls.index(bdd)


def test_contract_pass_runs_schema_and_both_bdd_suites_once(monkeypatch):
    calls = []
    for name in (
        "ensure_synced_env",
        "check_ruff",
        "check_mypy",
        "run_tests_fast",
        "validate_schema_samples",
        "check_diarization_stub",
        "verify_bdd",
        "verify_api_bdd",
        "docker_smoke",
        "validate_k8s",
        "feature_summary",
    ):
        monkeypatch.setattr(verify_all, name, lambda name=name, **kw: calls.append(name))
    assert verify_all.main(["--contracts", "--skip-sync"]) == 0
    assert calls == [
        "validate_schema_samples",
        "check_diarization_stub",
        "verify_bdd",
        "verify_api_bdd",
        "feature_summary",
    ]


def test_contract_pass_propagates_a_failed_bdd_suite(monkeypatch):
    monkeypatch.setattr(verify_all, "validate_schema_samples", lambda: None)
    monkeypatch.setattr(verify_all, "check_diarization_stub", lambda: None)

    def fail():
        raise SystemExit(13)

    monkeypatch.setattr(verify_all, "verify_bdd", fail)
    with pytest.raises(SystemExit) as exc:
        verify_all.main(["--contracts", "--skip-sync"])
    assert exc.value.code == 13


def test_docker_runs_release_probe_from_repo_with_both_cpu_targets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(verify_all.shutil, "which", lambda _: "/usr/bin/docker")
    calls = []

    def fake_process(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert Path(kwargs["cwd"]) == verify_all.ROOT
        assert (verify_all.ROOT / cmd[1]).is_file()
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(verify_all.subprocess, "run", fake_process)
    verify_all.docker_smoke()
    assert calls == [
        [
            sys.executable,
            "scripts/accept_containers.py",
            "--local",
            "--image",
            "cpu-base",
            "--image",
            "api",
        ]
    ]


def test_kubernetes_render_never_depends_on_a_live_context(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(verify_all.shutil, "which", lambda _: "/bin/kubectl")
    monkeypatch.setattr(verify_all, "run", calls.append)
    verify_all.validate_k8s()
    assert calls == [["kubectl", "kustomize", "k8s"], ["kubectl", "kustomize", "k8s/batch"]]


def test_docker_unavailable_does_not_attempt_subprocess(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(verify_all.shutil, "which", lambda _: None)
    monkeypatch.setattr(verify_all, "run", lambda *a, **kw: pytest.fail("Docker is unavailable"))
    verify_all.docker_smoke()
    assert "skipping Docker smoke tests" in capsys.readouterr().out


def test_docker_build_failure_is_not_reported_as_success(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(verify_all.shutil, "which", lambda _: "/usr/bin/docker")
    calls: list[list[str]] = []

    def fail_build(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 17)

    monkeypatch.setattr(verify_all.subprocess, "run", fail_build)
    with pytest.raises(SystemExit) as exc:
        verify_all.docker_smoke()
    assert exc.value.code == 17
    assert len(calls) == 1
    assert "checks passed" not in capsys.readouterr().out


@pytest.mark.parametrize("failure", [ModuleNotFoundError("pyannote"), ValueError("no spec")])
def test_optional_diarization_missing_parent_or_spec_is_a_skip(
    failure: Exception,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unavailable(name: str) -> None:
        assert name == "pyannote.audio"
        raise failure

    monkeypatch.setattr(verify_all.importlib.util, "find_spec", unavailable)
    monkeypatch.setenv("HF_TOKEN", "test-not-a-real-token")
    monkeypatch.setattr(
        verify_all, "run", lambda *a, **kw: pytest.fail("No real backend is available")
    )
    verify_all.eval_diarization_real()
    assert "pyannote.audio not installed; skipping" in capsys.readouterr().out


def test_optional_diarization_no_backend_is_a_skip(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(verify_all.importlib.util, "find_spec", lambda _: None)
    monkeypatch.setenv("HF_TOKEN", "test-not-a-real-token")
    verify_all.eval_diarization_real()
    assert "pyannote.audio not installed; skipping" in capsys.readouterr().out


def test_optional_diarization_no_token_is_a_skip(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A spec signals discoverability, without importing or running an ML backend.
    monkeypatch.setattr(
        verify_all.importlib.util,
        "find_spec",
        lambda _: importlib.util.spec_from_loader("pyannote.audio", loader=None),
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    verify_all.eval_diarization_real()
    assert "HF_TOKEN not set; skipping" in capsys.readouterr().out


def test_help_runs_without_repo_working_directory(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, str(Path(verify_all.__file__).resolve()), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--quick" in result.stdout
    assert "--eval-diarization" in result.stdout


def test_contradictory_api_flags_are_rejected() -> None:
    with pytest.raises(SystemExit) as exc:
        verify_all.main(["--api", "--skip-api", "--skip-sync"])
    assert exc.value.code == 2


@pytest.mark.parametrize("failure", [RuntimeError("unexpected probe error"), OSError("probe I/O")])
def test_unexpected_dependency_probe_failure_is_not_hidden(
    failure: Exception, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(name: str) -> None:
        assert name == "pyannote.audio"
        raise failure

    monkeypatch.setattr(verify_all.importlib.util, "find_spec", unexpected)
    with pytest.raises(type(failure), match=str(failure)):
        verify_all.eval_diarization_real()
