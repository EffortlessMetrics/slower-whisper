#!/usr/bin/env bash
# Run the same offline deployment probes as the full verifier.
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --no-project --python 3.12 python scripts/accept_containers.py --local "$@"
