#!/usr/bin/env bash
# Keep the checkout shortcut on the same implementation as the installed command.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec uv run --project "$project_root" --locked slower-whisper-dogfood "$@"
