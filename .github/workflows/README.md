# GitHub Actions Workflows

This directory contains GitHub Actions workflows for continuous integration and deployment.

## Workflows

### Source and installed product

Pull requests and pushes to `main` run several workflows. Use the commit
shown on the run to find the corresponding files and results.

| Workflow | What to inspect |
| --- | --- |
| [CI](ci.yml) | Ruff, mypy, wheel smoke, Python 3.12 and 3.13 coverage, real tiny-model smoke, the shared [non-heavy suite](repository-tests.yml), contract tests, docs and benchmark results. |
| [CI (Nix)](ci-nix.yml) | Pure flake checks and one full run by default. Manual dispatch also offers fast mode. |
| [Verify (repository)](verify.yml) | The contributor gate on pull requests and pushes. Full and API checks run nightly or on manual dispatch. |
| [Artifact Integrity](artifact-integrity.yml) and [Installed Public Surface](artifact-installed-public-surface.yml) | Wheel and sdist installation, optional capabilities, entry points, claims and image checks. |
| Runtime, receipt, store, parity and streaming workflows | Follow the [release evidence map](../../docs/releases/RECOVERY.md) to the workflow or profile covering each requirement. |

The `test-contracts` job shares one installation across integration,
library and API BDD, and heavy checks. Each suite retains its report.
Pull requests check collection of the heavy tests. Pushes to `main` and
manual runs also execute them. The fast selection still loads real models
and needs cached weights or network access.

The `ci-success` job checks the required source jobs and fails if an
applicable ASR accuracy gate failed or was cancelled. The pull request
benchmark reports timing and quality. The accuracy gate compares WER
and CER with a retained reference on `main`, on the Sunday schedule
and on explicit manual requests. See [CI checks](../../docs/CI_CHECKS.md)
for selectors, model requirements and benchmark receipts.

Scheduled and manual runs also check gated model access. If `HF_TOKEN`
is missing, the diarization evaluation is skipped and no DER was measured.
When configured, the job requires real results for all samples, mean DER
at most 1.0 and speaker-count accuracy of at least 50%.

```bash
gh run list --workflow=ci.yml
gh run view RUN_ID --log-failed
```

### 🚀 `release.yml` – Qualify and publish a release

A manual run defaults to a dry rehearsal. It derives a unique RC version from the run and attempt, builds one wheel and sdist, and runs installed, container and source checks. Only an explicit `publish_testpypi=true` permits publication of the RC to TestPyPI. Neither a manual run nor a push to `main` publishes to PyPI or GHCR.

A matching final tag `vX.Y.Z` starts the final path. The tag must agree with the committed project version. The workflow verifies the same files on TestPyPI and PyPI, pushes the accepted image archives and verifies GitHub Release assets. See the [release playbook](../../docs/releases/RELEASE.md) for approvals, checks and recovery.

The upload and download steps exchange archives. Keep the default directory layout and fail downloads on a digest mismatch. Transport verification covers the GitHub archive. The manifest and image receipts separately verify the files inside it. Registry attestations use the pushed image digest. The workflow disables optional organization storage records so the job can keep its existing permissions.

### [Dependency updates](../dependabot.yml)

Dependabot checks GitHub Actions and the uv project each Monday with a 14-day cooldown. The Python updater groups related audio, development and ML dependencies. It leaves the four generated pip snapshots to the [reviewed export step](../../docs/DEV_ENV_NIX.md#review-a-dependency-proposal). Major Torch, TorchAudio and Transformers changes still require separate review.

For Dependabot and fork pull requests, read the benchmark job summary and download the verified report from the workflow run. These runs skip PR comments because their GitHub token can be read-only. The benchmark and artifact verification steps still run.

Check the proposed lock, regenerate the pip exports and review the diff before merging. Both local and hosted CI check that the pip profiles agree with the lock.

Update checkout and artifact actions across the workflows together. Use the full commit SHA and keep the release version in the adjacent comment. Run `actionlint` and `uv run --locked pytest tests/test_workflow_artifacts.py tests/test_release_transaction.py`. A manual dry rehearsal exercises artifact handoffs with the candidate wheel and sdist. It skips registry login and publishing.

## Running Tests Locally

Run the same command as the hosted quick job from the repository root.
Use [the local gate](../../scripts/ci-local.sh) for the exact type-check
targets and test selectors.

```bash
./scripts/ci-local.sh fast
```

For a targeted rerun, use the same environment.

```bash
uv sync --locked --extra dev
uv run pytest -q tests/test_integration.py
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not slow and not heavy and not smoke and not e2e" --cov=transcription --cov-report=html
```

## Merge rules

[Repository settings](../settings.yml) describe the proposed configuration.
Check the current branch rules and the pull request itself for what GitHub
enforces. Include the local gate results in the pull request before merging.

```bash
gh api repos/{owner}/{repo}/rules/branches/main
gh pr checks PR_NUMBER
```

## Secrets Required

### For CI (`ci.yml`)
- `CODECOV_TOKEN` (optional) - For coverage reporting to Codecov

### For Release (`release.yml`)
- Register trusted publishers for the `testpypi` and `pypi` environments on their respective indexes.
- The tag path also requires package write and attestation permissions for GHCR.

## Verification modes

On pull requests and pushes to `main`, **Verify (quick)** runs
`nix develop .# --command ./scripts/ci-local.sh fast`. The shell script
checks generated requirements, documentation and hooks before the code
checks. After pytest it runs the contract checks without repeating the
unit suite.

The daily run at 06:00 UTC and manual dispatch run **Verify (full)**
and **Verify (API surface)**. They invoke the standalone
[verifier](../../scripts/verify_all.py). Full mode includes Docker
and Kubernetes checks. The standalone `--quick` option remains available
for a local run without those checks.

## Troubleshooting

### Tests failing on CI but passing locally?

1. Check Python version compatibility
2. Verify system dependencies are installed
3. Check for environment-specific issues

### Heavy tests timing out?

- Increase timeout in workflow file
- Check model access and the cache in `~/.cache/slower-whisper/emotion`

### Codecov upload failing?

- Verify `CODECOV_TOKEN` is set in repository secrets
- Set `fail_ci_if_error: false` to make it non-blocking

### Release workflow not triggering?

- Check the exact `vX.Y.Z` tag, committed version and event type.
- Check the relevant environment approvals and trusted publisher configuration.
- Review the first failed qualification or publication job before rerunning.

## Monitoring

### View workflow status
```bash
# List recent runs
gh run list

# Watch a running workflow
gh run watch

# View workflow logs
gh run view --log
```

### Badges

Add to your README.md:

```markdown
[![CI](https://github.com/EffortlessMetrics/slower-whisper/actions/workflows/ci.yml/badge.svg)](https://github.com/EffortlessMetrics/slower-whisper/actions/workflows/ci.yml)
[![Verify](https://github.com/EffortlessMetrics/slower-whisper/actions/workflows/verify.yml/badge.svg)](https://github.com/EffortlessMetrics/slower-whisper/actions/workflows/verify.yml)
```

See `.github/workflows/badges.md` for more badge options.
