#!/usr/bin/env bash
# Use the same locked environment and script for local runs and GitHub Actions.
set -euo pipefail
cd "$(dirname "$0")/.."
export SLOWER_WHISPER_MODEL="${SLOWER_WHISPER_MODEL:-base}"
export SLOWER_WHISPER_DEVICE="${SLOWER_WHISPER_DEVICE:-cpu}"
export SLOWER_WHISPER_COMPUTE_TYPE="${SLOWER_WHISPER_COMPUTE_TYPE:-float32}"
export SLOWER_WHISPER_LANGUAGE="${SLOWER_WHISPER_LANGUAGE:-en}"
exec uv run --locked --extra dev python -m scripts.ci_benchmarks "$@"
