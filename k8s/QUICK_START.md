# Kubernetes quick start

Run the commands from the repository root. Start with validation, which needs no cluster credentials.

```bash
./scripts/validate_k8s.sh
kubectl kustomize k8s
kubectl kustomize k8s/batch
```

## Prepare images and storage

Build and check the local images with `./scripts/docker_smoke_test.sh`. Load `slower-whisper:api` and `slower-whisper:cpu-base` into your development cluster or supply verified registry digests using the `images` field in a Kustomize overlay. Applying the unmodified files assumes these tags are already available to the nodes. A private registry helper, `k8s/build-and-push.sh REGISTRY TAG api`, asks for confirmation before pushing the tested image. Repeat with `cpu-base` for a batch project.

The examples use a default storage class with ReadWriteOnce claims. Review the requested sizes and ensure volumes are writable by UID and GID 1000. Keep the model caches separate. The initial model load needs access to the public weights or a populated cache.

## Run the API

After selecting the intended cluster and image, apply the API bundle and wait for readiness.

```bash
kubectl apply -k k8s
kubectl -n slower-whisper rollout status deployment/slower-whisper-api --timeout=12m
kubectl -n slower-whisper port-forward service/slower-whisper-api 8000:8000
```

In another terminal, verify the bound endpoint.

```bash
curl --fail http://127.0.0.1:8000/health/live
curl --fail http://127.0.0.1:8000/health/ready
```

See [API requests](../docs/API_SERVICE.md) and [process lifetime](README.md#api).

## Run a batch

The batch bundle needs the namespace. It can run independently of the API. Prepare the claims before creating the Job.

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/batch/pvc.yaml
```

Populate the `slower-whisper-data` claim with recordings under `raw_audio/` through your storage provider or an existing data mover. Detach any writer before starting the Job.

```bash
kubectl apply -k k8s/batch
kubectl -n slower-whisper wait --for=condition=complete job/slower-whisper-batch --timeout=60m
kubectl -n slower-whisper logs job/slower-whisper-batch
```

Choose a timeout appropriate for the workload. If the Job stops early, inspect the pod events and logs before retrying. Output remains on the project claim. Deleting a claim or the whole namespace can permanently remove data.
