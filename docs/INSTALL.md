# Install slower-whisper

Quick paths for getting slower-whisper running locally. Use Nix for a
reproducible setup that mirrors CI; fall back to a plain Python + ffmpeg
environment if you prefer.

## Prerequisites

- The [installed distribution checks](INSTALLED_PRODUCT.md) cover Linux with Python 3.12 and 3.13. Other versions and operating systems are outside this acceptance matrix.
- System deps: `ffmpeg` and `libsndfile`
- Python package manager: `uv` (recommended)
- The [CPU quickstart](QUICKSTART.md) works without a GPU. [CUDA setup](GPU_SETUP.md) needs separate validation on your hardware.

## Option A: Nix (recommended)

```bash
# 1) Install Nix (one-time)
sh <(curl -L https://nixos.org/nix/install) --daemon

# 2) Enable flakes (required for this repo)
mkdir -p ~/.config/nix
echo "experimental-features = nix-command flakes" >> ~/.config/nix/nix.conf

# 3) Enter the dev shell (provides Python, ffmpeg, libsndfile)
nix develop

# 4) Install Python deps (full feature set for contributors)
make install  # runs uv sync --locked --extra dev (includes full + integrations)

# 5) Sanity-check the install
uv run slower-whisper --version
uv run slower-whisper transcribe --help
```

## Option B: Traditional (no Nix)

```bash
# 1) Install system deps (examples)
# Ubuntu: sudo apt-get install ffmpeg libsndfile1

# 2) Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# 3) Install Python deps for contributors
make install  # runs uv sync --locked --extra dev (includes full + integrations)
# For runtime-only installs, use: uv sync --locked --extra full

# 4) Verify CLI
uv run slower-whisper --version
uv run slower-whisper transcribe --help
```

## Feature extras

See [installed profiles](INSTALLED_PRODUCT.md) for dependency groups, tested entry points and model access. The `full` extra combines the audio analysis profiles. Add `api`, `integrations` or provider SDKs separately if needed.

## Quick test

From the project root, put one recording under `raw_audio/` and run the CLI from the environment you installed.

```bash
uv run slower-whisper transcribe --root . --device cpu --model base
uv run slower-whisper validate whisper_json/*.json
```

## Common Tasks

- Update deps: `uv sync --upgrade`
- Dev shell with tools: `nix develop` then `uv sync --locked --extra dev`
- Clean install: remove `.venv` then rerun `uv sync --locked --extra dev`

## Troubleshooting

- See `docs/TROUBLESHOOTING.md` for common errors.
- GPU issues: confirm drivers/CUDA, retry inside `nix develop`.
- Missing diarization weights: ensure `HF_TOKEN` is set before running the real pyannote backend.
