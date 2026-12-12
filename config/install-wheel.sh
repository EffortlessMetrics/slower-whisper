#!/bin/sh
# Run in a build step with the staging directory and uv bind-mounted read-only.
set -eu
device=$1 mode=$2 expected=$3
set -- /input/dist/*.whl
if [ "$#" -ne 1 ] || [ ! -f "$1" ] || [ -z "$expected" ]; then
    echo "Expected a single wheel and WHEEL_SHA256" >&2
    exit 1
fi
wheel=$1
printf '%s  %s\n' "$expected" "$wheel" | sha256sum --check --strict -
case "$device/$mode" in
    api/api-min) set -- "$wheel[api]" ;;
    api/api-full) set -- --torch-backend cpu "$wheel[api,full]" ;;
    cpu/base) set -- "$wheel" ;;
    cpu/full) set -- --torch-backend cpu "$wheel[full]" ;;
    # Use the exact CUDA libraries in the lock for CTranslate2, including in
    # the base variant where Torch does not supply them transitively.
    cuda/base) set -- "$wheel" nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cudnn-cu12 ;;
    cuda/full) set -- "$wheel[full]" ;;
    *) echo "Unsupported deployment profile $device/$mode" >&2; exit 1 ;;
esac
uv pip install --system --link-mode copy --constraint /input/dist/constraints.txt "$@"
uv pip check --system
