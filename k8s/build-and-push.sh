#!/usr/bin/env bash
# Operator helper for a private deployment. Official release images use the release workflow.
set -euo pipefail
cd "$(dirname "$0")/.."
registry=${1:?Usage: k8s/build-and-push.sh REGISTRY [TAG] [api|cpu-base]}
tag=${2:-$(git rev-parse --short=12 HEAD)}
variant=${3:-api}
case "$variant" in api|cpu-base) ;; *) echo "Choose api or cpu-base" >&2; exit 2 ;; esac
./scripts/docker_smoke_test.sh --image "$variant"
image="$registry/slower-whisper:$tag-$variant"
id=$(uv run --no-project --python 3.12 python -c 'import json,sys; print(json.load(open(sys.argv[1]))["image_id"])' "qualification/images/$variant.json")
printf 'Checked %s. Push %s? [y/N] ' "$id" "$image"
read -r answer
if [[ "$answer" == [Yy] ]]; then
  docker tag "$id" "$image"
  docker push "$image"
fi
