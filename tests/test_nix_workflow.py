"""The default Nix job must cover every fast check before the slow checks."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def test_nix_uses_full_mode_once_and_offers_a_manual_fast_run():
    workflow = yaml.safe_load((WORKFLOWS / "ci-nix.yml").read_text(encoding="utf-8"))
    events = workflow[True]  # YAML 1.1 parses the GitHub Actions key "on" as True.
    assert "pull_request" in events
    assert "main" in events["push"]["branches"]
    mode = events["workflow_dispatch"]["inputs"]["mode"]
    assert mode["default"] == "full"
    assert set(mode["options"]) == {"full", "fast"}

    steps = [step for job in workflow["jobs"].values() for step in job["steps"]]
    assert any(step.get("run", "").startswith("nix flake check") for step in steps)
    (suite,) = [step for step in steps if "nix run .#ci" in step.get("run", "")]
    assert suite["run"] == 'nix run .#ci -- "$MODE"'
    assert suite["env"]["MODE"] == "${{ inputs.mode || 'full' }}"


def test_fast_steps_are_a_prefix_of_the_full_ci_app():
    flake = (ROOT / "flake.nix").read_text(encoding="utf-8")
    app = flake.split('writeShellScript "slower-whisper-ci"', 1)[1]
    common, extra = app.split('if [ "$MODE" = "fast" ]', 1)
    for command in ("ruff check", "ruff format --check", "mypy", "pytest"):
        assert f"uv run --locked {command}" in common
    assert '-m "not slow and not heavy"' in common
    for suite in ("tests/test_*integration*.py", "tests/steps/", "features/"):
        assert f"pytest {suite}" in extra
    assert "scripts/verify_all.py --quick" in extra
    assert "--sample synthetic --skip-llm" in extra


def test_quick_verifier_runs_the_contributor_gate():
    workflow = yaml.safe_load((WORKFLOWS / "verify.yml").read_text(encoding="utf-8"))
    job = workflow["jobs"]["verify-quick"]
    assert "pull_request" in job["if"] and "push" in job["if"]
    commands = [step["run"] for step in job["steps"] if "run" in step]
    assert commands == ["nix develop .# --command ./scripts/ci-local.sh fast"]


def test_workflows_do_not_cache_unused_home_directory_paths():
    for name in ("ci-nix.yml", "verify.yml"):
        workflow = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
        for job in workflow["jobs"].values():
            for step in job["steps"]:
                path = step.get("with", {}).get("path")
                assert path != "~/.cache/uv"
                if name == "ci-nix.yml":
                    assert path != "~/.cache/huggingface"
