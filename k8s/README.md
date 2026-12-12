# Kubernetes examples

The service and batch deployments are independent. The [quick start](QUICK_START.md) walks through rendering and storage preparation. [Image qualification](../docs/DOCKER_DEPLOYMENT_GUIDE.md) explains how to select accepted images. These examples cover CPU operation.

| Bundle | Workload | Storage | Network |
|---|---|---|---|
| `k8s` | One `slower-whisper:api` worker and replica | Model PVC at `/cache` | Internal Service on TCP 8000 |
| `k8s/batch` | One finite `slower-whisper:cpu-base` Job | Project PVC at `/data` and separate model PVC at `/cache` | No Service |

## API

The ConfigMap selects `base`, CPU, int8 and a single concurrent inference. The startup probe allows up to ten minutes to prepare models. The live endpoint tests the process. The ready endpoint also checks the shared inference runtime and audio tools. Inspect pod logs and volume permissions if a process is running but unready.

The image starts Uvicorn with one worker. The registry, replay and ASR runtime are process-owned. The Deployment uses `Recreate`. Drain connections before an update. Uvicorn allows up to 60 seconds for graceful shutdown inside the pod's 90-second grace period. A replacement process cannot resume sessions from its predecessor. Additional replicas require routing every reconnect and session-management request back to its owner.

## Batch

The Job reads `/data/raw_audio/` and writes `/data/input_audio/`, `/data/whisper_json/` and `/data/transcripts/`. It uses the image entry point and exits after the CLI finishes. It resumes from existing readable JSON. Check the Job status and logs, then collect output from the project volume. Keep previous outputs until you have verified the replacement run. For a new run, select a new Job name in a deployment overlay or recreate only the completed Job, retaining both claims.

The optional `cronjob.yaml` mirrors the Job, is suspended, and excludes overlapping runs. It is outside the two default bundles. Run either the one-off Job or the scheduled workload against a given project at a time. The GPU resource quota and token template are also outside the defaults.

## Validation scope

`scripts/validate_k8s.sh` renders each bundle with local Kustomize. With kubeconform installed it checks the two rendered bundles and optional CronJob against Kubernetes 1.34 schemas. Unit tests check the CLI arguments, storage, port, selectors and probes. These checks do not measure scheduling, volume provisioning or inference on a particular cluster.
