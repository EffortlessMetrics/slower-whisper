#!/usr/bin/env bash
# Keep the public command usable before the project environment exists.
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --no-project --python 3.12 python -m scripts.sync_requirements "$@"
