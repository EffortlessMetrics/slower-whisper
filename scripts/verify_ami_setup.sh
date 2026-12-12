#!/usr/bin/env bash
# Validate the entire selection with the same reader as preview and evaluation.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -n "${VIRTUAL_ENV:-}" ]] || ! command -v uv >/dev/null; then
  exec python3 "$root/scripts/setup_benchmark_datasets.py" verify ami "$@"
fi
exec uv run --locked --inexact --project "$root" python "$root/scripts/setup_benchmark_datasets.py" verify ami "$@"
