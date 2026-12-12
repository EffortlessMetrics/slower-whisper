#!/usr/bin/env bash
# Keep the original dev-clean default and the positional or named split forms.
set -euo pipefail

usage() {
  echo "Usage: $0 [--subset] [dev-clean|dev-other|test-clean|test-other] [--archive PATH] [--force]"
}

subset=dev-clean
case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --subset)
    if (( $# < 2 )); then usage >&2; exit 2; fi
    subset="$2"
    shift 2
    ;;
  --subset=*) subset="${1#--subset=}"; shift ;;
  --archive|--force|'') ;;
  *) subset="$1"; shift ;;
esac

case "$subset" in
  dev-clean|dev-other|test-clean|test-other) ;;
  *) usage >&2; exit 2 ;;
esac

directory="$(cd "$(dirname "$0")" && pwd)"
exec python3 "$directory/setup_benchmark_datasets.py" setup "librispeech-$subset" "$@"
