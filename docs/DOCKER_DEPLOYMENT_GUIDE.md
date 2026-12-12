# Deployment images and acceptance

[Local setup](DOCKER.md) covers the default batch and API images. The [Kubernetes examples](../k8s/README.md) keep scheduled or one-time processing separate from long-running HTTP service.

## Reproduce an accepted build

The installed-product workflow sends the wheel, sdist and `input-receipt.json` to the image workflow. It passes the manifest SHA-256 independently as a job output. To reproduce one run, check out the same source revision and download those three files to `dist/`. Set `SOURCE_COMMIT` and `MANIFEST_SHA256` from the trusted build job.

```bash
uv run --no-project --python 3.12 python scripts/accept_containers.py \
  --commit "$SOURCE_COMMIT" --sha256 "$MANIFEST_SHA256" \
  --image cpu-base --image api
```

An updated pull request can cancel an older qualification of that same PR.
Pushes to `main`, manual runs and release tags let running checks finish.

Pull request checks and pushes to `main` pass `--fast-layers`. This requests
zstd level 1 for new image layers in the hosted runner's local Docker
containerd store. Use that flag to reproduce the temporary build on a compatible
host. Local builds, manual release rehearsals and release tags use the Docker
default unless you explicitly select the flag locally. The image receipt
records the requested compression. Every mode checks the same package identity,
loads the image by ID and runs the offline probes. Only a release tag transfers
the tested images to the publishing jobs.

A local smoke test builds fresh inputs with a separate build identity. Its hashes can differ from those of CI. Never substitute those files into a publication run.

| Image suffix | Target | Profile | Acceptance |
|---|---|---|---|
| `cpu-base` | `cli` | Base | Real tiny CPU transcription and CLI validation |
| `cpu` | `cli` | Full, CPU Torch | Same batch run plus Torch and Torchaudio import |
| `api` | `api` | API | Readiness, liveness, word timestamps, final WebSocket text and graceful shutdown |
| `api-full` | `api` | API and full, CPU Torch | Same API paths plus Torch and Torchaudio import |
| `gpu-base` | `gpu` | Base plus CUDA libraries | Installed CLI, identity and dynamic library loading |
| `gpu` | `gpu` | Full, CUDA Torch | Same library checks plus Torch and Torchaudio import |

The default local targets are `cpu-base` and `api`. Pass repeated `--image` options to the smoke script to choose others. Building a GPU image on a CPU host tests packaging and library availability. Actual inference needs an NVIDIA device, a compatible host driver and NVIDIA Container Toolkit. GPU throughput and real speaker identification are outside these checks.

### Build inputs and receipts

1. Verify the manifest digest, commit, package contents, build identity and both distribution hashes.
2. Export constraints from the committed `uv.lock`. Send just the wheel, constraints and installer to BuildKit. The installer checks the wheel hash again, resolves the requested extra and checks the installed dependency set.
3. Inspect the resulting image and run it by content ID. The probe requires a non-root user, site-packages imports, matching public and installed versions and matching embedded source and build identifiers.
4. Keep `qualification/images/<variant>.json` with the accepted distribution manifest. Each receipt names the wheel hash and local image configuration digest. A registry manifest digest exists only after a push and must be recorded separately.

The deployment targets now share `config/Dockerfile`. Direct source builds through `config/Dockerfile.api`, `config/Dockerfile.gpu` and `k8s/Dockerfile` have been retired. Replace those builds with the commands above. The development target is separate from the runtime images.

## Storage and offline operation

Mount a project at `/data` for batch jobs and a writable model volume at `/cache` for each deployment. Both are owned by UID and GID 1000 in the image. A bind mount inherits the host permissions. The API uses ephemeral storage for upload processing. It keeps model weights on disk, while live sessions remain in memory.

To run offline, populate the model cache while online using the same model name and runtime. Preserve the complete `whisper/` tree including snapshot links and references. Reuse the volume with `HF_HUB_OFFLINE=1` and check readiness before sending traffic. Missing or incompatible weights keep the runtime unready. Use `/health/live` for process liveness and `/health/ready` for traffic admission. Budget for model download and loading separately from steady-state inference.

## Process lifetime

One Uvicorn worker owns the inference runtime and the registry for an API instance. A load balancer must send WebSocket reconnects and session-management requests to the same instance. The bundled Deployment runs one replica and uses `Recreate`. Drain traffic before rolling out a replacement. It allows 90 seconds for termination, including a 60-second Uvicorn graceful shutdown window. Clients must establish new sessions after replacement. No replay log is persisted across restarts.

Compose binds the API to localhost. A cluster Service is internal. Plan access controls, resource limits and storage retention for the deployment environment before offering wider access.
