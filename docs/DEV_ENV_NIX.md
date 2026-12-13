# Development with Nix and uv

The [flake](../flake.nix) supplies Python 3.12, FFmpeg, libsndfile, PortAudio, compilers and the Python package manager. The [Python lock](../uv.lock) selects the distributions for each environment. Both development shells, the CI app, verification and dogfooding use the same uv from the locked `nixpkgs-unstable` input.

## Enter a development shell

Install [Nix](https://nixos.org/download/) and enable `nix-command` and `flakes` in your Nix configuration. Run these commands from the repository root.

```bash
nix develop
uv --version
uv sync --locked --extra dev
./scripts/ci-local.sh fast
```

The `dev` extra includes the full audio stack and API dependencies. For a base install, enter `nix develop .#light` in a fresh checkout and run `uv sync --locked --no-dev` followed by `uv run --locked slower-whisper --help`. The two shells use the same native tools. The selected Python extras determine what gets installed.

Inside either shell, use `nix-clean` for nested Nix commands. It clears native library overrides used by Python wheels before starting Nix. To use direnv, put `use flake` in a local `.envrc` and allow it after inspecting the flake.

Outside Nix, use [uv](https://docs.astral.sh/uv/getting-started/installation/) **0.9.17 or later**, FFmpeg and Python 3.12 or 3.13. Then run the same locked sync and local checks. The project requires a resolver that understands relative release ages.

## Run the checks

The following commands assume a regular terminal outside `nix develop`.

| Command | Coverage |
| --- | --- |
| `nix flake check` | Evaluate the flake and run the pinned Ruff lint and format checks. |
| `nix run .#uv -- --version` | Show the resolver pinned by `flake.lock`. |
| `nix run .#ci -- fast` | Verify dependency policy and the locked environment, then run lint, formatting, type checks and the fast pytest selection. |
| `nix run .#ci -- full` | Add integration, library and API behavior checks and the synthetic dogfood exercise. The workflow also runs the verification script when the optional model token is present. |
| `nix run .#verify -- --quick` | Run the repository verification script directly. The equivalent Python invocation is `uv run --locked --extra dev python scripts/verify_all.py --quick`. |
| `nix run .#dogfood -- --sample synthetic --skip-llm` | Run the synthetic recording through the dogfood workflow without sending it to an LLM. |

The [Nix workflow](../.github/workflows/ci-nix.yml) runs the flake checks and the full suite on pull requests and pushes to `main`. The full suite starts with every fast check. For a shorter run, use `nix run .#ci -- fast` locally or choose `fast` under **Run workflow**. Python tests, model downloads and installed distribution acceptance use separate jobs. A pure flake check alone cannot establish that model inference works.

## Update the Python lock

The installed acceptance matrix runs on Linux with Python 3.12 and 3.13.
The metadata also permits Python 3.14. CI installs its locked base and
runs the bundled voice activity detector on one second of silence, then
checks whether uv can plan the optional installations. The dry run catches
missing binary distributions without downloading a second CUDA stack.
It does not run those optional models.

For Python 3.14 the lock selects a matching PyTorch 2.9.1, torchaudio 2.9.1
and TorchCodec 0.9.1 set. Pyannote.audio 4.0.4 permits that combination.
On 3.12 and 3.13 the existing pyannote.audio 4.0.3 pins the 2.8 stack.
Check all three interpreters when updating these packages.

ONNX Runtime 1.23.2 supplies the macOS 13 wheels for Intel and Apple
silicon on Python 3.12 and 3.13. Other targets select 1.24.4. Its Python
3.14 macOS wheel requires Apple silicon and macOS 14 or later. Python 3.14
on Intel Macs or macOS 13 is unsupported. Wheel availability for this
dependency does not qualify a macOS installation. For example, PyAV can
require a source build on macOS 13.

For the optional SpeechBrain 1.0.3 speaker workflow, use the Python 3.12
or 3.13 stack. That version calls a torchaudio function removed in 2.9.
Automatic backend selection can still use Resemblyzer if it imports.
Explicit backend requests never switch models.

The project sets `exclude-newer = "14 days"` in [pyproject.toml](../pyproject.toml). Each new resolution excludes files uploaded during the preceding 14 days. Ordinary installation uses the committed graph. [Dependabot](../.github/dependabot.yml) also delays routine uv and GitHub Actions version updates by 14 days. Its Python updater reads the project and lock together. The four pip snapshots are generated outputs.

For a targeted update, replace `PACKAGE` with one dependency. Use a deliberate, reviewed update for each package that needs to move.

```bash
nix run .#uv -- lock --upgrade-package PACKAGE
./scripts/regenerate-requirements.sh
git diff --text -- uv.lock
./scripts/ci-local.sh fast
```

For a metadata change without a version update, use `nix run .#uv -- lock`. Without Nix, use `uvx --from uv==0.9.17 uv lock` with the same arguments. Review the resulting versions, platform markers, hashes and generated requirements. Some newer uv releases write a placeholder date for relative spans. Use the pinned lock writer to retain the actual UTC cutoff as well as `P14D` and the upload times. Never replace the rolling project setting with a fixed calendar date.

### Review a dependency proposal

Inspect changes to `pyproject.toml` and `uv.lock` together. On the proposed branch, regenerate the pip files and review the difference before merging. The usual command is `./scripts/regenerate-requirements.sh`. If the writer used the year-one placeholder, run the following instead.

```bash
./scripts/regenerate-requirements.sh --refresh-lock
git diff --text -- uv.lock requirements-base.txt requirements-enrich.txt requirements.txt requirements-dev.txt
./scripts/ci-local.sh fast
```

This explicit refresh may need network access. It uses uv 0.9.17, fetching an isolated copy if necessary. It compares frozen pins, markers and hashes for all extras and groups combined and each of the four export profiles. A changed install graph stops the refresh before it writes to the working files. Resolve the individual packages with the pinned writer and review changed selections separately. Regenerate the snapshots after the lock passes the age check.

Older proposals that edit only `requirements*.txt` may select incompatible packages. Start from the current project lock and resolve their requested versions using `--upgrade-package 'PACKAGE==VERSION'`. Check versions across all extras before committing a replacement.

### Check an existing graph

Run these checks without rewriting the generated files.

```bash
./scripts/regenerate-requirements.sh --check
uv sync --frozen --extra dev
uv sync --locked --check --extra dev
```

The export check runs `uv lock --check` and [validates every locked registry file](../scripts/check_uv_lock.py) before comparing the four pip exports. The frozen sync uses the committed graph directly. The final command checks whether ordinary project resolution would change that environment.

### Time-bounded exception for a necessary fix

If a specific patched release must enter earlier, document the advisory, exact package, version and required upload timestamp in the pull request. Add only that normalized package name under `[tool.uv.exclude-newer-package]` in `pyproject.toml`. Its value must be a quoted, fixed UTC timestamp ending in `Z` just after the required upload. Keep the global 14-day setting in place.

Use `nix run .#uv -- lock --upgrade-package 'PACKAGE==VERSION'` and regenerate the exports. The checker verifies that the project and lock agree, that the exception extends only up to the time of resolution, and that it covers an actual file of the named package. All other packages keep the original cutoff. Remove the entry and refresh the lock once the normal window admits the release. A stale or unused exception fails the next resolution check.

## Troubleshooting

- If the resolver rejects the relative duration, check `uv --version` and `nix run .#uv -- --version`. The older uv in the stable Nix channel predates this option.
- If a native library cannot be loaded, enter `nix develop` and check `command -v ffmpeg`. The shell prepends the FFmpeg, zlib and C++ runtime paths for Python wheels.
- If a gated diarization model cannot load, see the [model setup instructions](TROUBLESHOOTING.md). The resolver does not grant access to model weights.
- When Nix checks differ from a local run, compare the selected extras and the actual Ruff versions. Pure checks use the flake's pinned Ruff. Python checks use the version in `uv.lock`.
