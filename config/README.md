# Image definitions

Run commands from the repository root. [Docker setup](../docs/DOCKER.md) covers local operation. [Image qualification](../docs/DOCKER_DEPLOYMENT_GUIDE.md) explains the inputs, evidence and GPU limits.

| File | Use |
|---|---|
| `Dockerfile` | Shared CPU CLI, GPU CLI, API and development targets |
| `install-wheel.sh` | Verify the selected wheel and install its locked dependency profile |
| `docker-compose.yml` | Finite CPU or GPU batch runs and optional enrichment |
| `docker-compose.api.yml` | Single-worker HTTP and WebSocket service |
| `docker-compose.dev.yml` | Source-mounted development commands |

```bash
./scripts/docker_smoke_test.sh
docker compose -f config/docker-compose.api.yml up -d --wait --wait-timeout 600
```

The smoke script uses the current Git commit and writes receipts under `qualification/images/`. Use `scripts/accept_containers.py` with an independent manifest hash and commit to test downloaded distribution files.
