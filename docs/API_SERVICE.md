# REST API service

Use `POST /transcribe` for a complete recording, `POST /enrich` to analyze a saved transcript with its recording and [WebSocket `/stream`](STREAMING_API.md) for live PCM. The [installed product matrix](INSTALLED_PRODUCT.md) describes the Linux and Python versions covered by the release candidate.

## Quick start

Install FFmpeg, libsndfile and the API extra. From a candidate checkout, replace `slower-whisper[api]` with `.[api]`. The first startup may download the model.

```bash
python -m pip install 'slower-whisper[api]'
SLOWER_WHISPER_MODEL=tiny SLOWER_WHISPER_DEVICE=cpu SLOWER_WHISPER_COMPUTE_TYPE=int8 \
  SLOWER_WHISPER_WORD_TIMESTAMPS=true \
  python -m uvicorn transcription.service:app --host 127.0.0.1 --port 8000 --workers 1
```

In another shell, run these commands with a local `meeting.wav`.

```bash
curl --fail http://127.0.0.1:8000/health/live
curl --fail http://127.0.0.1:8000/health/ready
curl --fail-with-body -F 'audio=@meeting.wav' http://127.0.0.1:8000/transcribe -o meeting.json
slower-whisper validate meeting.json
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or [ReDoc](http://127.0.0.1:8000/redoc) for the HTTP interface. `GET /openapi.json` returns the service's OpenAPI schema. `GET /stream/config` describes the live WebSocket protocol separately.

## Runtime and health

Run `transcription.service:app` or use `transcription.service.create_app()` so the application lifespan starts and closes the shared runtime. The transcription router alone does not manage its lifecycle. On a plain FastAPI app with no runtime, `POST /transcribe` returns 503 with `runtime_not_ready`.

Each process loads one speech recognition runtime at startup. Batch transcription and live streaming share that runtime. Keep one worker per instance. For multiple instances, route a session's REST and WebSocket requests back to the process that owns it. Each instance needs its own memory for the model.

| Route | How to interpret it |
| --- | --- |
| `GET /health/live` | Process liveness. Performs no model inference. |
| `GET /health/ready` | 200 when the runtime, packaged resources and FFmpeg checks pass. 503 otherwise. Inspect `checks.runtime` for the configured and selected profiles and load attempts. |
| `GET /health` | Deprecated process check. Use the two probes above for deployment decisions. |
| `GET /metrics` | Prometheus text format 0.0.4. Restrict access to your monitoring system. |

Container and service supervisors should allow for the first model load before enforcing startup deadlines. Verify the selected model and device, especially when a fallback was needed. Missing models and inference failures are reported as errors. Silence can produce HTTP 200 with an empty `segments` array.

Set `SLOWER_WHISPER_SERVICE_MAX_CONCURRENCY` to a positive integer to bound simultaneous inference in the shared runtime. It defaults to 1. Measure throughput and peak memory on representative audio before increasing it. This setting does not limit the number of HTTP requests, enrichment jobs or legacy SSE jobs.

### Monitoring

Point the scraper at `/metrics` on each service process. Read the response as
UTF-8 text. Earlier development builds wrapped this text in a JSON object
despite declaring a plain-text response. Remove any JSON unwrapping from
clients built against those versions.

- `slower_whisper_requests_total` counts HTTP responses by route template and
  status. Unrouted requests share `unmatched`. Scrapes exclude themselves.
- `slower_whisper_request_latency_ms` measures elapsed time to response headers,
  including the wait for inference on batch requests. Finite buckets are
  cumulative. The `+Inf` bucket includes every observation, including those
  beyond 60 seconds. This histogram does not measure delivery of a streamed body.
- `slower_whisper_errors_total` includes returned HTTP errors such as
  `type="http_404"`. Errors emitted inside an already started stream have their
  own protocol events.
- `slower_whisper_active_sessions` counts attached WebSocket sessions.
  A reservation or a disconnected session waiting for a reconnect contributes zero.

Counters start over when the process restarts. The service's OpenAPI description
groups the HTTP operations under Transcription, Enrichment, Streaming and System.

## Transcribe audio

`POST /transcribe` accepts one multipart file named `audio` up to 500 MiB. The result is [schema-v2 transcript JSON](SCHEMA.md) with the source filename, language, segments and metadata. Send parameters in the query string. A form field named `model` does not select a different model.

| Query parameters | Behavior |
| --- | --- |
| `model`, `language`, `device`, `compute_type`, `task`, `word_timestamps` | Omit to use the configured profile. A valid conflicting override returns 409. Set the corresponding `SLOWER_WHISPER_` environment variables before starting the worker. |
| `enable_diarization` | Off by default. Request speaker labels for this completed file. Install `slower-whisper[api,diarization]` and obtain access to the gated weights first. Check the returned diarization status before using labels. |
| `diarization_device` | `auto`, `cpu` or `cuda`. Defaults to `auto`. |
| `min_speakers`, `max_speakers`, `overlap_threshold` | Positive speaker count hints and an overlap ratio from 0 to 1 for speaker assignment. |

A Python client can use `httpx` installed separately.

```python
from pathlib import Path
import httpx

with Path("meeting.wav").open("rb") as audio:
    response = httpx.post(
        "http://127.0.0.1:8000/transcribe",
        files={"audio": ("meeting.wav", audio, "audio/wav")},
        timeout=120.0,
    )
response.raise_for_status()
for segment in response.json()["segments"]:
    print(segment["start"], segment["end"], segment["text"])
```

## Enrich a transcript

Install the feature extras in the **server** environment and restart it. For prosody alone use `slower-whisper[api,enrich-prosody]`. The request needs the transcript as `transcript` (up to 10 MiB) and the matching 16 kHz mono WAV as `audio` (up to 500 MiB). Normalize the same recording used for transcription.

```bash
ffmpeg -v error -i meeting.wav -ac 1 -ar 16000 -c:a pcm_s16le normalized.wav
curl --fail-with-body -F 'transcript=@meeting.json' -F 'audio=@normalized.wav' \
  'http://127.0.0.1:8000/enrich?enable_prosody=true&enable_emotion=false&device=cpu' \
  -o enriched.json
slower-whisper validate enriched.json
```

`enable_prosody` and `enable_emotion` default to true. `enable_categorical_emotion` defaults to false. The default emotion device is `cpu`. Install the `emotion` extra and cache the selected checkpoints to use those estimates. Inspect individual segment results for missing features. Emotion and pitch estimates alone cannot establish a speaker's intentions or state of mind.

Give each segment a distinct nonnegative integer ID. An invalid or repeated
ID returns HTTP 400 before feature extraction.
Enrichment preserves supplied word timestamps, probabilities and speaker labels.
Each word needs text, a nonnegative start and an end at or after the start.
For a known word speaker, use `spk_` followed by ASCII digits, such as
`spk_0`. Omit `speaker` or use `null` for an unassigned word. Other labels
return HTTP 400 before audio processing.
Supply the original probability if available. For older files that omit it,
the [word reader](SCHEMA.md) defaults to 1.0. That default is not a measured
confidence. Invalid intervals or probabilities outside the range from zero
to one return HTTP 400. Enrichment cannot generate new alignments. Keep the
original transcript, since older responses could omit the word list.

HTTP 200 can include a partial result. Check each segment's
`audio_state.extraction_status` and use only features marked `success`.
If every requested measurement fails, the server returns HTTP 500. Check the
audio, enabled extras and model cache before retrying. A silent transcription
with no segments has no intervals to enrich. Skip that request.

## Streaming session management

Start one worker per instance. The session registry, replay history and model belong to that process. With multiple instances, pin REST requests and WebSocket reconnects to the original one.

| Request | Purpose |
|---|---|
| `GET /stream/config` | Discover active limits and supported messages |
| `POST /stream/sessions?max_gap_sec=0.5` | Reserve a session. Store `session_id`, `attach_token` and `websocket_url` privately. The response includes the reservation expiration in Unix seconds |
| `GET /stream/sessions` | List the session visible to the supplied credential |
| `GET /stream/sessions/{session_id}` | Inspect state, audio sequence, event cursor, attachment epoch and stats |
| `DELETE /stream/sessions/{session_id}` | Finalize and close the session |

Use `Authorization: Bearer <current attach_token>` for list, status and close. A bare session ID no longer authorizes management or attachment. An unauthorized list is empty. Unknown, expired and unauthorized individual sessions all return 404. REST creation accepts mono 16 kHz `pcm_s16le` and `max_gap_sec` from 0.1 to 10. Unsupported audio or live enrichment options return 422.

### WebSocket streaming protocol

For a fresh session send `START_SESSION` directly to `/stream`. To claim a reservation or reconnect, send `RESUME_SESSION` with `session_id`, `attach_token` and `last_event_id`. Use cursor 0 on first attachment. The socket receives any missed eligible messages before `SESSION_STARTED`. Save the rotated token and wait for this acknowledgement before sending PCM. Send `PING` with a timestamp to confirm the new attachment. After `END_SESSION`, read until `SESSION_ENDED`. Recovery of a failed final write ends there without starting another session. See [resume and retry limits](STREAMING_API.md#resume-protocol). Keep credentials out of URLs and logs.

See the [streaming reference](STREAMING_API.md) for the full envelope, replay rules, capacity limits and runnable Python and JavaScript clients. The experimental [batch SSE endpoint](STREAMING_API.md#rest-sse-api) is deprecated. Existing applications can still read completed file results from [`POST /transcribe/stream`](STREAMING_API.md#rest-sse-api).

## Handling failures

Read `error.type` and `error.message` in the JSON error response. Keep `error.request_id` when present for troubleshooting. The deprecated SSE endpoint can also report an error inside a started response.

| Status | Next action |
| --- | --- |
| 400 or 422 | Check the upload format, parameter names, types and ranges. |
| 404 | For session management, check the current credential, session ID, worker and expiry. |
| 409 | Check the active ASR profile and remove conflicting overrides. |
| 413 | Send a smaller file. Check both the service and any upstream limit. |
| 500 | Inspect the service logs and model outcome. |
| 503 | Check readiness and session capacity before retrying. |

## Deployment

The example binds to loopback. Protect remote traffic with TLS and deployment-level authentication, restrict upload sizes before multipart parsing, and set request and connection limits. An attachment credential authorizes access to its session only. The API leaves access control for new sessions and file uploads to the deployment. Keep recordings, transcript text and credentials out of access logs.

See [Docker](DOCKER.md) for container setup and [configuration](CONFIGURATION.md) for model, language and device settings.
