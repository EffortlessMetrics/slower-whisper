#!/usr/bin/env bash
# Offline rendering works even on hosts with no active Kubernetes context.
set -euo pipefail
cd "$(dirname "$0")/.."
for target in k8s k8s/batch; do
  kubectl kustomize "$target" >/dev/null
  echo "Rendered $target"
done
if command -v kubeconform >/dev/null; then
  { kubectl kustomize k8s; echo ---; kubectl kustomize k8s/batch; echo ---; cat k8s/cronjob.yaml; } |
    kubeconform -strict -summary -kubernetes-version 1.34.0
fi
