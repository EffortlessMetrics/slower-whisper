# CI Checks & Nix Integration

This document explains how the Nix-based CI works and how to run checks locally.

Use `nix run .#ci -- full` to reproduce the Nix CI job. The [other workflows](#test-tiers) also check installed packages, Python versions and deployment paths.

---

## Quick Start

For short feedback from a checkout with uv, Python 3.12 and FFmpeg, run
`./scripts/ci-local.sh unit`. It needs the development packages and
pre-commit tools. The [local modes](#ci-modes) below explain when you need
the downloaded model weights.

```bash
# Enter Nix dev shell
nix develop

# The CI app syncs its locked Python dependencies before running the tests.
nix run .#ci

# Run fast checks only (lint, format, typecheck, fast tests)
nix run .#ci -- fast
```

---

## Overview

The Nix + uv CI is structured in two layers:

### 1. Pure Offline Checks (Hermetic)

`nix flake check` runs lint + format checks using ruff from nixpkgs. These are:
- ✅ Pure/hermetic (no network, no writable state)
- ✅ Fast (~10 seconds)
- ✅ Safe for pre-commit hooks

```bash
nix flake check
```

### 2. Full CI Suite (Online, via Apps)

`nix run .#ci` orchestrates all checks via a shell script running inside the Nix dev environment. This includes:
- Lint + format (using uv-installed ruff)
- Type-check (mypy)
- Fast tests (pytest, no slow/heavy markers)
- Integration tests (full mode only)
- BDD scenarios (full mode only)
- Verification suite (full mode only, requires HF_TOKEN)
- Dogfood smoke (full mode only)

```bash
# Fast mode (lint, format, typecheck, fast tests)
nix run .#ci -- fast

# Full mode (all checks)
nix run .#ci -- full  # or just: nix run .#ci
```

---

## Architecture

The [flake](../flake.nix) defines the development shell, pure checks and
the `ci`, `verify` and `dogfood` apps. The [Nix workflow](../.github/workflows/ci-nix.yml)
runs two jobs on pull requests and pushes to `main`.

- `nix-pure` runs `nix flake check --print-build-logs`.
- `nix-ci` runs `nix run .#ci -- full`. It syncs the locked development
  environment, checks that the lock still matches and runs all four fast
  checks before the integration tests. A failed check fails the job.

### Public models in CI

The Python matrix, combined contract job, non-heavy suite, Nix CI and both
quick and full verification use the [same model setup](../.github/actions/test-models/action.yml).
The [preparation script](../scripts/prepare_test_models.py) checks 14 files
across the base and tiny ASR checkpoints and both emotion models. Each
`scripts/*-model.sha256` file names a public repository, revision and file
digests. Base ASR uses the same manifest as the benchmark.

On a cache miss the runner downloads only missing or invalid files from
those revisions. A checksum mismatch stops setup. Once verified, the job
sets `HF_HUB_OFFLINE=1` for the tests. Look for the per-model download
counts in **Prepare verified model inputs**. Only the combined contract job
on a push to `main` saves these snapshots. To review a changed model, check
the exact upstream revision and digests, then compare real inference results
on the same recordings. Gated models have their own evaluation.

### Optional retrieval model

Changes to the retrieval exporter, CLI routing, embedding tests, model preparation
or dependency files run the [CPU embedding checks](../scripts/check_embedding_models.py).
Manual CI runs exercise both the speaker and embedding checks in separate steps
after the regular suites. A failure in either check fails the job. The text
check uses an isolated environment because the development extra pulls in
TorchCodec 0.7, which cannot load FFmpeg 8 on current Ubuntu runners.
To run all five cases with the same locked PyTorch and Transformers, use

```bash
uv run --locked --isolated --python 3.12 --extra semantic-local \
  --with 'sentence-transformers==5.5.1' --with 'pytest==9.2.0' --with 'pytest-asyncio==1.5.0' \
  python -m scripts.check_embedding_models
```

The first run needs about 92 MB for the public [MiniLM snapshot](../scripts/minilm.sha256).
The script checks ten files under `$SLOWER_WHISPER_CACHE_ROOT/embeddings`
(default `~/.cache/slower-whisper/embeddings`) and runs inference offline.
The default encoder test fills the 256-token input window and checks that the
next segment gets its own 384-dimensional vector and citation. The other
tests use locally constructed encoders to check ordering, static embeddings
and saved input limits. These checks do not measure retrieval quality.

## CI modes

### Local checks without downloaded models

Run `./scripts/ci-local.sh unit` when the public weights are unavailable.
The script checks the requirements exports, locked environment, documentation,
formatting, hooks, lint and types. Then it runs the fast pytest selection
with two additional exclusions. Mark cases that load downloaded ASR or
emotion weights with `requires_models` and live provider calls with `external`.
Use the same tags on individual Gherkin scenarios. Tests with small local
fixtures and controlled backends still run.

The unit phase sets `HF_HUB_OFFLINE=1` and uses the in-memory API fixture.
First-time installation of Python packages and hooks can require network
access. A successful run reports **Unit checks passed**. The normal
`./scripts/ci-local.sh fast` check is still required before pushing. It
includes the real checkpoints and separate schema, diarization and BDD runs.
The hosted workflows keep their current model checks.

### Nix checks

Use `fast` locally for shorter feedback. For a hosted run, open
**Actions → CI (Nix) → Run workflow** and select `fast`. The default is
`full`. The separate API verifier uses `--api` in the verification workflow.

### Verify workflow split

- Pull requests and pushes to `main` run the [contributor gate](../scripts/ci-local.sh) in the [Verify workflow](../.github/workflows/verify.yml). To reproduce it, use `./scripts/ci-local.sh fast` or `nix develop .# --command ./scripts/ci-local.sh fast`.
- The gate checks dependencies, docs, formatting, pre-commit hooks, lint and types, then runs the unit selection with coverage once. The final `--contracts --skip-sync` step uses that same dev environment for schema, diarization and both BDD suites. Real ASR and emotion tests need cached weights or network access.
- For the standalone verifier, `nix run .#verify -- --quick` retains its own dependency, lint, type and unit checks. Use the contributor gate to include pre-commit and check generated requirements.
- The nightly and manual runs use `nix develop` with the locked full and diarization extras for `scripts/verify_all.py` and run the API verifier in a separate job. Both jobs use `--skip-sync` because `uv run --locked` prepares the environment.
- Scheduled, manual, push and pull request runs each have a separate concurrency group per ref. A new commit on a pull request cancels its previous quick check. Pushing to `main` leaves the full checks running.
- Both quick/full verify invoke `benchmarks/check_diarization_stub.py` to run a fresh stub-mode diarization eval on committed smoke fixtures (no HF_TOKEN required).
- The flake provides the same uv version to the apps and development shell.

### API Mode

```bash
nix develop --command uv sync --extra api --extra dev
nix develop --command uv run slower-whisper-verify --api
```

Use this to cover API-only surfaces (FastAPI + BDD) when you don't need Docker/K8s.

> Nix note: If `uv run slower-whisper-verify --api` reports a FastAPI import error mentioning `typing_extensions.Sentinel`, the shell is pulling an older `typing_extensions` from `/nix/store`. The project now pins `typing-extensions>=4.9`, so re-run `uv sync --extra api --extra dev`; if the error persists, upgrade nixpkgs or force the project `.venv` ahead of Nix on `PYTHONPATH`.

### Fast Mode

```bash
nix run .#ci -- fast
```

Runs:
1. **Lint** (ruff check)
2. **Format** (ruff format --check)
3. **Type-check** (mypy)
4. **Fast tests** (pytest -m "not slow and not heavy")

Fast mode ends here. Some tests also appear in the dedicated suites below.

### Full Mode

```bash
nix run .#ci  # or: nix run .#ci -- full
```

Full mode then runs the following checks.

1. Integration tests in `tests/test_*integration*.py`
2. Library scenarios in `tests/steps/` excluding slow and GPU-only cases
3. API smoke scenarios when `features/` exists
4. `scripts/verify_all.py --quick` when `HF_TOKEN` is available
5. Synthetic audio through `slower-whisper-dogfood --sample synthetic --skip-llm`

---

## Test Tiers

[CI](../.github/workflows/ci.yml) runs the following checks on pull requests
and main. A failure in any required suite fails `CI Success`. The installed
package and public contracts also have their [own workflows](INSTALLED_PRODUCT.md).

| Check | What runs | Where to look |
| --- | --- | --- |
| Source | Lint, formatting, mypy, docs, wheel import, coverage on Python 3.12 and 3.13 | Each job reports separately |
| Non-heavy suite | Python 3.12, no coverage, excluding slow, heavy and GPU-only tests | [Repository tests](../.github/workflows/repository-tests.yml) |
| Model smoke | Tiny CPU ASR and pipeline checks | Smoke tests |
| Integration and BDD | Integration tests, library scenarios, HTTP smoke and functional scenarios | Four JUnit XML files across `integration-results`, `bdd-library-results` and `bdd-api-results` |
| Heavy models | Strict collection, conditional speaker runs, emotion inference on main and manual runs | Integration, BDD and heavy model checks |

The non-heavy suite runs once per CI run. The incremental ASR, surface
parity and WebSocket workflows still run their targeted tests and independent
installs. Their full-suite jobs call the same shared suite on manual dispatch.
A skipped manual-only job on a pull request is expected. Check that the
non-heavy suite under CI itself passed.

Integration, BDD and model checks use one locked development installation.
Each test command runs in a fresh process. A failed command still allows
the other behavior checks and report uploads to run. Both HTTP groups are
required. Look at the JUnit files for per-test failures and skips.

Async fixtures use a fresh event loop per test in the checkout and in the
isolated package checks. The API check starts the installed app before it adds
either HTTP test library. Starlette's `TestClient` uses `httpx2` for REST and
WebSocket tests. Direct async requests and the HTTP scenarios use `httpx`.

### Model checks

Every PR must collect the heavy selection with strict markers and configuration.
Main and manual runs execute it. Changes to speaker identity also run the CPU
speaker model check. A successful collection says nothing about model accuracy.

Real pyannote evaluation runs on the weekly schedule or manual dispatch when
access to the gated models is configured. The workflow reports missing access
as unmeasured. No diarization result can be inferred from a skipped job.
See the [release playbook](releases/RELEASE.md) for the separate qualification
and publication steps.

### Streaming envelope smoke tests

`tests/test_smoke_streaming.py` injects a deterministic model into the Python session to check event order, envelope fields, replacement revisions and a single final per utterance. `tests/test_smoke_pcm.py` also runs the tiny CPU model. It compares file and PCM results, direct window splits and the same session audio delivered whole or in odd-sized byte packets.

---

## Benchmark CI Integration

[CI](../.github/workflows/ci.yml) calls one [benchmark workflow](../.github/workflows/benchmark.yml). Each runner measures its selection once. The summary, comparison and any candidate baseline use that same run ID.

On Actions, ASR and streaming use the same public base model revision on CPU.
The [model manifest](../scripts/benchmark-model.sha256) starts with a link to
that exact revision followed by four digests. Check a local snapshot with
`sha256sum --check /path/to/scripts/benchmark-model.sha256` from its directory.
[Model preparation](../scripts/prepare_benchmark_model.py) verifies the source
and each required file. Missing or damaged files download from the
pinned revision. A mismatch stops the run. The runner resolves the verified
snapshot offline for measurement. Only a successful measurement on a push
to `main` can populate the shared snapshot cache. The cache contains model
inputs only. No recordings, credentials, reports or predictions go into it.

For a model update, review the revision and file digests together and rerun
both tracks against the existing reference. Changing the script or manifest
selects a new cache key. Local benchmarks keep using the configured model and
cache.

| Trigger | Measurements | Effect |
| --- | --- | --- |
| Pull request | Offline ASR and incremental streaming on three committed speech recordings | Report only. The job summary and artifact show failures. Same-repository PRs also receive an updated comparison comment. |
| Push to main, weekly schedule or manual CI gate | Same two tracks | Require a comparable ASR reference. WER may increase by at most 10 percent and CER by at most 5 percent relative to it. |
| Manual Benchmark workflow | Selected track, optional custom limit and optional baseline export | Report by default. Select gate mode only for a track with comparable quality measurements. |

The smoke gate uses floating-point inference because the integer kernels selected by different CPU libraries changed the decoded words in this small sample. Changing one word moved the average WER from 3.7037% to 5.4581%. The measured reference scores and tolerances stayed the same when switching to `float32`. CPU math overrides are part of the configuration hash. Library versions and thread counts appear in the result's system information. Installed-package tests also exercise `int8`.

The ASR reference uses `base` on CPU with `float32`. Both error rates must be present. Changes to the dataset, manifest, sample count, split or normalized configuration invalidate the comparison. Processing speed and first-text latency remain informational. The streaming smoke report marks p99 unavailable because the sample count is too small. See [timing methodology](BENCHMARKS.md#interpret-performance-results).

### Reproduce a run

```bash
./scripts/ci-benchmarks.sh
./scripts/ci-benchmarks.sh --gate
./scripts/ci-benchmarks.sh --track streaming --limit 1 --output benchmark-results/one
./scripts/ci-benchmarks.sh --track asr --export --output benchmark-results/review
```

The script runs the locked development environment. First use downloads the public model. The default `all` selection measures ASR and streaming. A manual Benchmark run with `dataset=librispeech` installs and verifies the indicated [split](LIBRISPEECH_SETUP.md) and measures five samples unless you supply a limit. Use `--track semantic` on staged AMI data to run local tag evaluation. Restricted corpora require separate staging. A custom `--limit` or `BENCHMARK_LIMIT` changes the configuration and cannot match the full smoke reference. Local execution errors return a nonzero status. In report mode a measured regression alone does not.

### Inspect the evidence

Open the Actions summary or download `benchmark-results` (30 days) or `benchmark-gate-results` (90 days). A rerun appends `-attempt-N` so its upload has a unique name within the same run. The verifier selects the new upload by artifact ID and checks its digest. The directory defaults to `benchmark-results` locally. Override it with `RESULTS_DIR` or `--output`.

- `SUMMARY.md` lists measurements, coverage, tolerances and any comparison failures.
- `<track>-results.json` is the [canonical benchmark result](BENCHMARKS.md#output-format).
- `<track>-reference.json` retains the exact reference used for the comparison, or a null baseline if none was valid. An older run can be checked after promotion.
- `<track>-comparison.json` includes the same result and the reference digest when a baseline exists. A missing reference never counts as a passing gate.
- `--export` or the workflow's `save_baseline` input writes candidate references under `baselines/` in the report. The workflow cannot update the repository's references.

CI downloads the exact artifact ID returned by the upload and compares every file with the original. It retries a failed download once after ten seconds. Measurement and comparison failures are final. It checks the reference against the same checkout (`--check-reference`), reloads each receipt, checks the selected inputs and reconstructs the comparison and summary without loading a model. The job summary reports measurement, upload, download and verification outcomes separately. A reproduced regression still fails the gate.

For a downloaded gate report, check out the same commit and run `uv run --locked python -m scripts.verify_benchmark_report path/to/report --gate`. Add `--expect-failed-gate` to reproduce a failed verdict. For an informational run, omit `--gate`. Match the original `--track` and use `--candidates` to require exported baselines. Choose either gate mode or candidate export in a manual workflow.

Use a separate report directory per run to keep a history. Reusing a directory replaces the previous report, including comparisons and candidates. Review candidate measurements and repeatability before replacing a reference. The local `--save` option validates every selected candidate before writing to `SLOWER_WHISPER_BASELINES` or the repository's baseline directory. A write failure rolls back earlier replacements. See [baseline maintenance](../benchmarks/baselines/README.md).

## Environment Setup

### Nix Dev Shell

The dev shell provides:
- Python 3.12
- uv (package manager)
- ffmpeg, libsndfile, portaudio (audio processing)
- ruff, mypy (code quality)
- git, jq, curl (utilities)

Environment variables set automatically:
- `UV_PYTHON`: Points to Nix's Python
- `UV_PROJECT_ENVIRONMENT`: Uses `.venv` in project root
- `UV_CACHE_DIR`: Uses `.cache/uv` in project root
- `SLOWER_WHISPER_CACHE_ROOT`: Uses `~/.cache/slower-whisper`

Enter the shell:

```bash
nix develop
```

### Python Dependencies

Inside the dev shell:

```bash
# Development and tests, including full enrichment
uv sync --locked --extra dev

# Base install for transcription
uv sync --locked
```

---

## HF_TOKEN, pyannote mode, & HuggingFace Cache

Some checks (verify, dogfood) pull pyannote diarization models from HuggingFace.
Set `HF_TOKEN` when running the real backend; the lightweight stub backend works
without it.

### Local Setup

1. Create a HuggingFace account and token: https://huggingface.co/settings/tokens
2. Accept terms for pyannote models:
   - https://huggingface.co/pyannote/segmentation-3.0
   - https://huggingface.co/pyannote/speaker-diarization-3.1
3. Export the token:

```bash
export HF_TOKEN=hf_...
# Optional: force stub/missing diarization in local runs
export SLOWER_WHISPER_PYANNOTE_MODE=stub  # or "missing" to simulate absence
```

Then run CI:

```bash
nix run .#ci  # full mode will use HF_TOKEN
```

Without `HF_TOKEN`, the verify check is skipped (other checks still run).

### CI (GitHub Actions)

Jobs that install FFmpeg and libsndfile with APT use the
[Ubuntu audio setup](../.github/scripts/install-audio-tools.sh). It reads
the runner's `/etc/apt/sources.list.d/ubuntu.sources` for both package lists
and installation, leaving the runner's other feeds alone. If setup fails,
check the runner image and its Ubuntu mirrors. A missing source file or
a failed index download stops the job.

The Nix job reads the repository's `HF_TOKEN` when available. Its synthetic
audio check still runs without a token. Only the extra quick verification
inside the full CI app depends on the token. The independent quick verifier
runs on every pull request and push to `main`.

The Nix store cache is shared across runs. The flake sets
`UV_CACHE_DIR="$PWD/.cache/uv"` and uses `.venv` in the checkout. Both are
local to the runner. The scheduled and manual full verifier uses the four
public checkpoints above. The [benchmark workflow](#benchmark-ci-integration)
manages a separate pinned model snapshot.

---

## Known Warnings

- **torchcodec / FFmpeg compatibility** — Some runs emit a runtime warning from `torchcodec` about FFmpeg bindings. This is expected with the current environment and does not affect core transcription/enrichment paths. Keep it visible for now; once codec-backed flows matter, align the torch/FFmpeg/torchcodec versions instead of filtering it away.

---

## Workflow Comparison

### Traditional uv-only (manual)

```bash
uv sync --locked --extra dev
uv run ruff check .
uv run ruff format --check .
uv run mypy transcription/
uv run pytest -m "not slow and not heavy and not smoke and not e2e"
# ... (manually run each check)
```

### Nix + uv (automated)

```bash
nix run .#ci -- fast
```

**Advantages**:
- ✅ One command runs all checks
- ✅ Same environment as CI (reproducible)
- ✅ Structured output (✓/✗ per check)
- ✅ Failure summary at the end
- ✅ Can run offline (`nix flake check`)

---

## Local Development Workflow

### Day-to-day coding

```bash
# Enter shell once per session
nix develop

# Make changes, run specific tools
uv run pytest tests/test_models_core.py
uv run ruff check transcription/
uv run mypy transcription/api.py

# Before committing
nix run .#ci -- fast
```

### Before opening a PR

```bash
# Full suite (with HF_TOKEN if you have it)
export HF_TOKEN=hf_...
nix run .#ci
```

### Before tagging a release

```bash
# Full suite + pure checks
nix flake check
nix run .#ci
```

---

## Troubleshooting

### "Could not find Python"

The dev shell sets `UV_PYTHON` automatically. If you see this error outside `nix develop`, enter the shell first:

```bash
nix develop
nix run .#ci -- fast
```

### "No module named 'pytest'"

Run `uv sync` to install Python dependencies:

```bash
uv sync --extra dev
```

### "HF_TOKEN not set" (verify skipped)

Full mode skips the extra verification step when no token is available. To include it, set the token and rerun full mode.

1. Get a token from https://huggingface.co/settings/tokens
2. Accept pyannote model terms
3. Export the token:

```bash
export HF_TOKEN=hf_...
nix run .#ci
```

### Test failures unrelated to code changes

Some tests may fail due to missing dependencies or environment issues. Check:

1. **Missing Python packages**: Run `uv sync --extra full --extra diarization --extra dev`
2. **Missing system packages**: The Nix dev shell provides all required system deps
3. **Stale .venv**: Delete `.venv` and re-run `uv sync`

### Nix flake check fails but uv ruff passes

The pure checks use the Ruff version selected by the flake. Compare `nix flake check --print-build-logs` with `nix run .#ci -- fast`, which uses the version in `uv.lock`.

---

## FAQ

**Q: Do I need to use Nix?**
**A:** For contributors and CI-adjacent work, yes. For casual users or quick experiments, traditional `uv sync` + manual testing still works.

**Q: Can I run individual checks?**
**A:** Yes, inside `nix develop`:

```bash
uv run ruff check .
uv run pytest -m "not slow"
```

**Q: Why is CI split into fast/full modes?**
**A:** Fast mode stops after the first four checks. Full mode continues with the integration and behavior tests, conditional verification and a synthetic recording.

**Q: Does nix run .#ci download models every time?**
**A:** Local runs can reuse a compatible model in the configured cache. A fresh runner or a different model revision may need to download it.

**Q: Can I skip specific checks?**
**A:** Not currently. The CI script runs all checks in the selected mode. You can run checks manually via `uv run` if needed.

---

## Summary

| Command                       | What it does                          | Use case                 |
| ----------------------------- | ------------------------------------- | ------------------------ |
| `nix flake check`             | Pure lint + format (offline)          | Pre-commit, quick sanity |
| `nix run .#ci -- fast`        | Lint, format, typecheck, fast tests   | During development       |
| `nix run .#ci`                | Full test suite                       | Before PR, before tag    |
| `nix run .#verify`            | Run verification spine                | Dogfooding, smoke test   |
| `nix run .#dogfood`           | Run dogfood workflow                  | Testing with real audio  |
| `./scripts/ci-benchmarks.sh`  | Run benchmark regression checks       | Before PR, perf changes  |

Use `nix run .#ci -- fast` for local feedback and `nix run .#ci -- full` to match the default hosted Nix job.

For performance-related changes, also run `./scripts/ci-benchmarks.sh` to verify no regressions.
