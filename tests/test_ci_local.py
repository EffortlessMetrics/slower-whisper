"""Check local-gate tier routing with command recorders, not real gate results."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from _pytest.mark.expression import Expression

CI_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci-local.sh"


@pytest.fixture
def gate_runner(tmp_path: Path):
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    trace = tmp_path / "commands.jsonl"
    recorder = (
        f"#!{sys.executable}\n"
        + """\
import json
import os
from pathlib import Path
import sys

with Path(os.environ["GATE_TRACE"]).open("a") as output:
    output.write(json.dumps({"program": Path(sys.argv[0]).name,
                             "args": sys.argv[1:],
                             "real": os.environ.get("SLOWER_WHISPER_TEST_REAL"),
                             "offline": os.environ.get("HF_HUB_OFFLINE")}) + "\\n")
if os.environ.get("FAIL_UNIT") and sys.argv[1:3] == ["run", "pytest"]:
    sys.exit(17)
if os.environ.get("FAIL_EXPORTS") and "scripts.sync_requirements" in sys.argv:
    sys.exit(18)
"""
    )
    for name in ("uv", "nix", "nix-clean"):
        executable = binary_dir / name
        executable.write_text(recorder, encoding="utf-8")
        executable.chmod(0o755)
    (tmp_path / ".venv").mkdir()
    snippets = tmp_path / "docs" / "_snippets"
    snippets.mkdir(parents=True)
    for name in ("schema_example.json", "schema_full_example.json"):
        (snippets / name).write_text("{}\n", encoding="utf-8")

    def run(mode: str, *, fail_unit: bool = False):
        env = dict(os.environ)
        env.update(PATH=str(binary_dir) + os.pathsep + env["PATH"], GATE_TRACE=str(trace))
        env.pop("SLOWER_WHISPER_TEST_REAL", None)
        env.pop("HF_HUB_OFFLINE", None)
        if fail_unit:
            env["FAIL_UNIT"] = "1"
        result = subprocess.run(
            ["bash", str(CI_SCRIPT), mode],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        calls = (
            [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        )
        return result, calls

    return run


def test_local_gate_stops_before_installing_when_exports_drift(gate_runner, monkeypatch):
    monkeypatch.setenv("FAIL_EXPORTS", "1")
    result, calls = gate_runner("fast")
    assert result.returncode == 18
    assert len(calls) == 1
    assert calls[0]["args"][-2:] == ["scripts.sync_requirements", "--check"]


def test_unit_mode_runs_checks_without_downloaded_models_or_live_providers(gate_runner):
    result, calls = gate_runner("unit")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "All local CI checks passed" not in result.stdout
    assert "Unit checks passed" in result.stdout
    assert all(row["program"] == "uv" for row in calls)
    checks = [row["args"] for row in calls]
    assert any("scripts.sync_requirements" in args for args in checks)
    assert ["run", "pre-commit", "run", "--all-files"] in checks
    assert any("mypy" in args for args in checks)
    assert not any("scripts/verify_all.py" in args for args in checks)
    (unit,) = [row for row in calls if row["args"][:2] == ["run", "pytest"]]
    assert unit["offline"] == "1"
    args = unit["args"]
    selector = Expression.compile(args[args.index("-m") + 1])
    assert selector.evaluate(lambda name: name in {"integration", "bdd"})
    for tier in ("slow", "heavy", "smoke", "e2e", "requires_models", "external"):
        assert not selector.evaluate(lambda name, selected=tier: name == selected), tier
    assert "--cov=transcription" in args


def test_invalid_mode_does_not_launch_the_full_suite(gate_runner):
    result, calls = gate_runner("unt")
    assert result.returncode == 2 and not calls
    assert "Usage" in result.stderr


@pytest.mark.parametrize("mode", ["fast", "full"])
def test_gate_keeps_unit_and_real_smoke_phases_separate(gate_runner, mode: str):
    result, calls = gate_runner(mode)
    assert result.returncode == 0, result.stdout + result.stderr
    assert [row["args"] for row in calls[:3]] == [
        [
            "run",
            "--no-project",
            "--python",
            "3.12",
            "python",
            "-m",
            "scripts.sync_requirements",
            "--check",
        ],
        ["sync", "--frozen", "--inexact", "--extra", "dev"],
        ["sync", "--locked", "--check", "--inexact", "--extra", "dev"],
    ]
    tests = [row for row in calls if row["args"][:2] == ["run", "pytest"]]
    unit = tests[0]
    selector = Expression.compile(unit["args"][unit["args"].index("-m") + 1])
    assert selector.evaluate(lambda name: name == "unit")
    assert selector.evaluate(lambda name: name == "requires_models")
    for tier in ("slow", "heavy", "smoke", "e2e"):
        assert not selector.evaluate(lambda name, selected=tier: name == selected), tier
    if mode == "fast":
        assert len(tests) == 1
    else:
        assert len(tests) == 2
        smoke = tests[1]
        assert smoke["args"][smoke["args"].index("-m") + 1] == "smoke"
        assert smoke["real"] == "1"
    assert "--cov=transcription" in unit["args"]
    checks = [row["args"] for row in calls]
    assert ["run", "pre-commit", "run", "--all-files"] in checks
    assert ["run", "ruff", "check", "transcription/", "tests/"] in checks
    (types,) = [args for args in checks if "mypy" in args]
    assert {"transcription/", "slower_whisper/"}.issubset(types)
    (contracts,) = [args for args in checks if "scripts/verify_all.py" in args]
    assert contracts == ["run", "python", "scripts/verify_all.py", "--contracts", "--skip-sync"]
    assert checks.index(contracts) > checks.index(tests[-1]["args"])


@pytest.mark.parametrize("mode", ["unit", "fast", "full"])
def test_gate_stops_on_unit_failure_before_smoke_or_verification(gate_runner, mode):
    result, calls = gate_runner(mode, fail_unit=True)
    assert result.returncode != 0
    assert len([row for row in calls if row["args"][:2] == ["run", "pytest"]]) == 1
    assert not any("scripts/verify_all.py" in row["args"] for row in calls)
    assert "All local CI checks passed" not in result.stdout
    assert "Unit checks passed" not in result.stdout
