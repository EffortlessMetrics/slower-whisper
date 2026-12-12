#!/usr/bin/env bash
# Export the reviewed lock without resolving unrelated updates.
set -euo pipefail
cd "$(dirname "$0")/.."

mode="${1:-}"
if [[ $# -gt 1 || ( -n "$mode" && "$mode" != "--check" ) ]]; then
    echo "Usage: $0 [--check]" >&2
    exit 2
fi

uv lock --check
uv run --no-project --python 3.12 python scripts/check_uv_lock.py

export_requirements() {
    local target="$1"
    shift
    if [[ "$mode" == "--check" ]]; then
        # Skip the two generated comment lines. Check pins, markers and hashes.
        if ! uv export --frozen --no-header "$@" | cmp -s - <(sed '1,2{/^#/d;}' "$target"); then
            echo "Stale $target. Run ./scripts/regenerate-requirements.sh" >&2
            exit 1
        fi
    else
        uv export --frozen "$@" -o "$target" >/dev/null
    fi
    echo "Verified $target"
}

export_requirements requirements-base.txt --no-dev
export_requirements requirements-enrich.txt --no-dev --extra enrich-basic
export_requirements requirements.txt --no-dev --extra full
export_requirements requirements-dev.txt --extra dev
