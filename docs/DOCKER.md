# Run the candidate in Docker

Use Linux containers with BuildKit, Docker Compose v2, Git and uv. Start at the repository root. The local verifier builds the committed Python package at `HEAD` in a temporary directory. Commit package changes before using this path. Only the development profile mounts the checkout.

## Build and test

```bash
./scripts/docker_smoke_test.sh
```

This builds `slower-whisper:cpu-base` and `slower-whisper:api`. The first run downloads dependencies and the public tiny ASR model. The two acceptance containers then run without network access. The CLI processes a recorded test fixture and validates its JSON. The API starts its normal Uvicorn process and transcribes the same speech over REST and WebSocket. A working Docker daemon and access to the package and model registries are required during preparation.

The verifier copies the test model into disposable containers. Production images contain no weights. The first real request or API startup can download the selected model into `/cache`. See [offline operation](DOCKER_DEPLOYMENT_GUIDE.md#storage-and-offline-operation).

## Transcribe a directory

```bash
mkdir -p data/raw_audio
cp benchmarks/data/asr/audio/status_update_clean.wav data/raw_audio/meeting.wav
docker compose -f config/docker-compose.yml run --rm transcribe-cpu
docker run --rm -v "$PWD/data:/data" slower-whisper:cpu-base validate /data/whisper_json/meeting.json
```

The project directory must be writable by UID and GID 1000. Set `SLOWER_WHISPER_PROJECT` to an absolute directory to use another project. Put recordings in `raw_audio/`. Look for normalized audio in `input_audio/`, JSON in `whisper_json/` and readable text and subtitles in `transcripts/`. A rerun resumes from readable JSON. Explicitly request `--no-skip-existing-json` to replace existing output.

To override a command, supply the whole CLI argument list after the service name.

```bash
docker compose -f config/docker-compose.yml run --rm transcribe-cpu \
  transcribe --root /data --model tiny --device cpu --compute-type int8 --language en
```

The CPU full variant adds enrichment. Build it before running the optional Compose profile.

```bash
./scripts/docker_smoke_test.sh --image cpu
docker compose -f config/docker-compose.yml run --rm enrich
```

## Serve REST and WebSocket

```bash
docker compose -f config/docker-compose.api.yml up -d --wait --wait-timeout 600
curl --fail http://127.0.0.1:8000/health/ready
curl --fail -F audio=@data/raw_audio/meeting.wav http://127.0.0.1:8000/transcribe
docker compose -f config/docker-compose.api.yml down
```

The API listens on the host loopback address. Change `SLOWER_WHISPER_PORT` to choose another host port. The default service runs `base` on CPU with int8 compute. Set `SLOWER_WHISPER_MODEL` before starting the container to load another model. A conflicting per-request override returns 409. See [API service](API_SERVICE.md) and [the live audio contract](STREAMING_API.md).

Use one worker per instance. Resume requires the same process and its live registry. Restarting or replacing that process ends the session.

## Development

```bash
docker compose -f config/docker-compose.dev.yml run --rm dev
docker compose -f config/docker-compose.dev.yml run --rm dev-tools
```

The `dev` target includes Git and uv. It mounts the checkout at `/workspace` and keeps its Python environment in a separate home volume. Run development profiles individually. The `dev-tools` service runs lint, type checks and tests, and exits on the first failing command. An optional `jupyter` profile adds its own notebook dependencies. Use the [deployment guide](DOCKER_DEPLOYMENT_GUIDE.md) to inspect production image receipts.
